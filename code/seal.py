from __future__ import annotations

import argparse
import ast
import hashlib
import io
import json
import re
import tokenize
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

Record = dict[str, Any]
TARGET = "integrity_manifest.json"


def checked_path(root: Path, relative: str) -> Path:
    path = root / relative
    if path.resolve().relative_to(root.resolve()).as_posix() != relative:
        raise ValueError("Noncanonical file reference")
    if not path.is_file() or path.is_symlink():
        raise FileNotFoundError(relative)
    return path


def load(root: Path, name: str) -> Record:
    obj = json.loads(checked_path(root, name).read_bytes())
    if not isinstance(obj, dict):
        raise ValueError("Expected a JSON mapping")
    return obj


def inventory(root: Path) -> list[Path]:
    gathered = []
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root)
        if path.is_symlink():
            raise ValueError("Release cannot contain symbolic links")
        if path.is_dir():
            if path.name.endswith("_cache") or path.name in {
                "__pycache__",
                ".git",
                ".github",
                "workflows",
            }:
                raise ValueError("Unreleased directory in inventory")
            continue
        if path.suffix.lower() == ".md" and relative != Path("README.md"):
            raise ValueError("Unexpected Markdown document")
        if path.suffix.lower() in {".pyc", ".ipynb", ".joblib", ".pkl", ".pt", ".pth"}:
            raise ValueError("Disallowed release file")
        if path.suffix == ".py" and relative.parts[0] != "code":
            raise ValueError("Program outside code directory")
        if str(relative) != TARGET:
            gathered.append(relative)
    return gathered


def index_python(path: Path) -> tuple[dict[str, tuple[int, int]], Record]:
    body = path.read_text()
    stream = tokenize.generate_tokens(io.StringIO(body).readline)
    logical = 0
    active: set[int] = set()
    for token in stream:
        if token.type == tokenize.COMMENT:
            raise ValueError("Comment token in source")
        if token.type == tokenize.NEWLINE:
            logical += 1
        if token.type in (tokenize.NUMBER, tokenize.NAME, tokenize.STRING):
            active.add(token.start[0])
    module = ast.parse(body)
    signatures = {}
    for node in ast.walk(module):
        if isinstance(node, ast.Pass):
            raise ValueError("Empty statement in implementation")
        if isinstance(node, (ast.ClassDef, ast.FunctionDef)):
            if ast.get_docstring(node):
                raise ValueError("Unexpected documentation string")
        if isinstance(node, ast.If) and isinstance(node.test, ast.Constant):
            raise ValueError("Constant condition")
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
            raise ValueError("Standalone literal")
    for top in module.body:
        if isinstance(top, (ast.ClassDef, ast.FunctionDef)):
            signatures[top.name] = (top.lineno, top.end_lineno or top.lineno)
            if isinstance(top, ast.ClassDef):
                for member in top.body:
                    if isinstance(member, ast.FunctionDef):
                        name = f"{top.name}.{member.name}"
                        signatures[name] = (member.lineno, member.end_lineno or member.lineno)
    counts = {
        "code_lines": len(active),
        "logical_lines": logical,
        "statements": sum(isinstance(n, ast.stmt) for n in ast.walk(module)),
    }
    return signatures, counts


def duplicates(root: Path, python: list[Path]) -> None:
    signatures: dict[str, list[str]] = defaultdict(list)
    for rel in python:
        tree = ast.parse((root / rel).read_text())
        for node in ast.walk(tree):
            if not isinstance(node, ast.FunctionDef):
                continue
            if sum(isinstance(k, ast.stmt) for k in ast.walk(node)) < 4:
                continue
            body = ast.Module(body=node.body, type_ignores=[])
            signatures[ast.dump(body)].append(f"{rel}:{node.name}")
    repeated = [names for names in signatures.values() if len(names) > 1]
    if repeated:
        raise ValueError(f"Duplicate function bodies {repeated}")


def project_modules(root: Path, python: list[Path]) -> None:
    package = {p.stem for p in python if p.parent.parts[-1] == "cotam"}
    graph: dict[str, set[str]] = defaultdict(set)
    entries = {"__init__"}
    for path in python:
        if path.parent.parts[-1] != "cotam":
            continue
        module = ast.parse((root / path).read_text())
        for statement in ast.walk(module):
            if isinstance(statement, ast.ImportFrom) and statement.level and statement.module:
                graph[path.stem].add(statement.module.split(".")[0])
            if isinstance(statement, ast.If) and isinstance(statement.test, ast.Compare):
                test = statement.test.left
                if isinstance(test, ast.Name) and test.id == "__name__":
                    entries.add(path.stem)
    found = set()
    while entries:
        name = entries.pop()
        found.add(name)
        entries.update(graph[name] - found)
    if found != package:
        raise ValueError(f"Unreachable or unresolved package modules {sorted(found^package)}")


def claims(root: Path, index: dict[str, dict[str, tuple[int, int]]]) -> int:
    mapping = load(root, "claim_to_code.json")
    rows = mapping["claims"]
    ids = set()
    for row in rows:
        if row["id"] in ids or not row["location"] or not row["claim"]:
            raise ValueError("Missing or repeated manuscript statement")
        ids.add(row["id"])
        if not row["targets"]:
            raise ValueError("Claim lacks implementation reference")
        for target in row["targets"]:
            name = target["symbol"]
            bounds = index[target["file"]][name]
            if list(bounds) != target["lines"]:
                raise ValueError(f"Stale symbol range for {name}")
        for check in row["checks"]:
            file, name = check.split("::")
            if name not in index[file]:
                raise ValueError("Unresolved audit reference")
    return len(ids)


def source_checks(root: Path, paths: list[Path]) -> None:
    email = re.compile(r"[\w.+-]+@[\w.-]+[.][A-Za-z]{2,}")
    local = re.compile(r"(?<![A-Za-z])/(?:Users|home|private|tmp|opt|var|mnt)[/\\]")
    secret = re.compile(r"(?i)(?:bearer\s+[a-z0-9_.-]{18,}|-----BEGIN [A-Z ]*PRIVATE KEY)")
    for path in paths:
        text = (root / path).read_text()
        if any(pattern.search(text) for pattern in (email, local, secret)):
            raise ValueError(f"Sensitive text pattern in {path}")
        if path.name != "dataset_urls.txt" and re.search(r"https?://", text):
            raise ValueError("External link outside dataset inventory")


def assemble(root: Path) -> Record:
    checked_path(root, "README.md")
    paths = inventory(root)
    python = [rel for rel in paths if rel.suffix == ".py"]
    info = []
    totals: dict[str, Counter[str]] = defaultdict(Counter)
    index = {}
    for rel in paths:
        path = root / rel
        content = path.read_bytes()
        row: Record = {
            "path": rel.as_posix(),
            "sha256": hashlib.sha256(content).hexdigest(),
            "bytes": len(content),
        }
        if rel.suffix == ".py":
            symbols, metrics = index_python(path)
            index[rel.as_posix()] = symbols
            category = "checks" if "checks" in rel.parts else "analysis_and_audit"
            totals[category].update(metrics)
            row.update(metrics)
        info.append(row)
    duplicates(root, python)
    project_modules(root, python)
    source_checks(root, paths)
    count = claims(root, index)
    return {
        "algorithm": "sha256",
        "excluded_self": TARGET,
        "files": info,
        "python": dict(totals),
        "resolved_claims": count,
        "files_hashed": len(paths),
        "counting": "code_lines counts distinct rows with a name, number or string token. Logical lines count statement-ending newlines.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate local references and release integrity")
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    current = assemble(root)
    if args.write:
        (root / TARGET).write_text(json.dumps(current, indent=2, ensure_ascii=False) + "\n")
    elif load(root, TARGET) != current:
        raise ValueError("Inventory or checksum mismatch")


if __name__ == "__main__":
    main()
