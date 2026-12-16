from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import tempfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import parse_qs, urlsplit
from urllib.request import Request, urlopen
from zipfile import ZipFile

from .deposits import sequence_inventory
from .faecal import COUNTS, SUPPLEMENT
from .plasma import PLASMA_SOURCE
from .protocol import Record
from .public import load_public
from .storage import write_json

WORKBOOK_HOST = "pmc-oa-opendata.s3.amazonaws.com"
WORKBOOKS = {SUPPLEMENT: "PMC7676259.1", COUNTS: "PMC7676259.1", PLASMA_SOURCE: "PMC13598146.1"}
OFFICIAL = {
    WORKBOOK_HOST,
    "www.ncbi.nlm.nih.gov",
    "www.ebi.ac.uk",
    "ngdc.cncb.ac.cn",
    "bioconductor.org",
}


@dataclass(frozen=True)
class Resource:
    line: int
    address: str
    filename: str
    kind: str


def interpret(line: int, address: str) -> Resource:
    url = urlsplit(address)
    if url.hostname not in OFFICIAL or url.scheme != "https" or url.port is not None:
        raise ValueError("Use official secure resource addresses")
    if url.username or url.password or url.fragment:
        raise ValueError("Unexpected address components")
    parts = url.path.strip("/").split("/")
    query = parse_qs(url.query)
    leaf = parts[-1]
    if url.hostname == WORKBOOK_HOST and leaf in WORKBOOKS and parts == [WORKBOOKS[leaf], leaf]:
        return Resource(line, address, leaf, "workbook")
    if url.hostname == "www.ncbi.nlm.nih.gov":
        if parts == ["bioproject", "PRJNA562766"]:
            return Resource(line, address, "project.html", "study")
        if parts == ["sra"] and query.get("term") == ["PRJNA562766"]:
            return Resource(line, address, "archive.html", "sequence")
    if url.hostname == "www.ebi.ac.uk":
        if leaf == "filereport" and query.get("accession") == ["PRJNA562766"]:
            return Resource(line, address, "runs.tsv", "run_table")
        if parts[:4] == ["metabolights", "ws", "studies", "MTBLS9119"]:
            if leaf == "MTBLS9119":
                return Resource(line, address, "serum.json", "metadata")
            if leaf == "files":
                return Resource(line, address, "files.json", "directory")
            if leaf == "download" and len(query.get("file", [])) == 1:
                name = query["file"][0]
                if Path(name).name != name or "MTBLS9119" not in name:
                    raise ValueError("Invalid assay filename")
                kinds = {"a": "assay", "s": "phenotype", "m": "chemistry"}
                if name[0] in kinds and name.endswith((".txt", ".tsv")):
                    return Resource(line, address, name, kinds[name[0]])
    if url.hostname == "ngdc.cncb.ac.cn" and leaf == "OMIX011501":
        return Resource(line, address, "plasma.html", "plasma")
    if url.hostname == "bioconductor.org" and leaf == "curatedMetagenomicData":
        return Resource(line, address, "auxiliary.html", "reference")
    raise ValueError("Unrecognized resource in inventory")


def registry(path: Path) -> list[Resource]:
    lines = path.read_text().splitlines()
    resources = [interpret(i, x) for i, x in enumerate(lines, 1)]
    if not resources or len({entry.filename for entry in resources}) != len(lines):
        raise ValueError("Empty or repeated resource list")
    return resources


def markers(kind: str, body: str) -> None:
    requirements = {
        "study": ("PRJNA562766", "chronic obstructive pulmonary disease"),
        "sequence": ("PRJNA562766", "SRA", "SRX"),
        "plasma": ("OMIX011501", "plasma metabolom", "COPD", "OMIX011501-01"),
        "reference": ("curatedMetagenomicData", "human microbiome"),
    }
    if not all(token.casefold() in body.casefold() for token in requirements[kind]):
        raise ValueError("Resource text does not identify the expected study")


def validate_json(resource: Resource, text: str) -> None:
    data = json.loads(text)
    if resource.kind == "metadata":
        studies = data["isaInvestigation"]["studies"]
        serum = next(s for s in studies if s["identifier"] == "MTBLS9119")
        title = serum["title"].casefold()
        if not all(x in title for x in ("serum", "frequent exacerbator", "obstructive")):
            raise ValueError("Serum endpoint mismatch")
        if data["mtblsStudy"]["studyStatus"] != "Public":
            raise ValueError("Metabolomics study unavailable")
    else:
        types = Counter(item["type"] for item in data["study"] if item["status"] == "active")
        if not all(types[key] for key in ("metadata_maf", "metadata_assay", "metadata_sample")):
            raise ValueError("Incomplete public serum file listing")


def validate_tabs(resource: Resource, text: str) -> None:
    rows = csv.DictReader(io.StringIO(text), delimiter="\t")
    required = {
        "run_table": {
            "study_accession",
            "run_accession",
            "library_strategy",
            "sample_alias",
            "sample_accession",
            "instrument_model",
            "base_count",
            "read_count",
        },
        "phenotype": {"Sample Name", "Factor Value[Cohort]"},
        "assay": {"MS Assay Name", "Metabolite Assignment File"},
        "chemistry": {"metabolite_identification", "mass_to_charge", "database"},
    }
    if not required[resource.kind] <= set(rows.fieldnames or []):
        raise ValueError("Incompatible archive table columns")
    if next(rows, None) is None:
        raise ValueError("Empty public table")


def check_content(item: Resource, raw: bytes) -> Record:
    if item.kind == "workbook":
        with ZipFile(io.BytesIO(raw)) as book:
            if "xl/workbook.xml" not in book.namelist() or book.testzip() is not None:
                raise ValueError("Incomplete source workbook")
    else:
        text = raw.decode("utf-8-sig")
        if item.kind in ("study", "sequence", "reference", "plasma"):
            markers(item.kind, text)
        elif item.kind in ("metadata", "directory"):
            validate_json(item, text)
        else:
            validate_tabs(item, text)
    return {
        "line": item.line,
        "kind": item.kind,
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "status": "PASS",
    }


def download(item: Resource) -> bytes:
    request = Request(item.address, headers={"Accept": "*/*"})
    with urlopen(request, timeout=45) as response:
        if response.status != 200 or urlsplit(response.url).hostname not in OFFICIAL:
            raise ValueError("Unexpected archive response")
        content: bytes = response.read(16 * 1024 * 1024 + 1)
    if len(content) > 16 * 1024 * 1024:
        raise ValueError("Inventory endpoint exceeds metadata size limit")
    return content


def audit_archive(resources: list[Resource], source: Path) -> Record:
    details = []
    for item in resources:
        raw = (source / item.filename).read_bytes()
        details.append(check_content(item, raw))
    files = json.loads((source / "files.json").read_bytes())
    available = {entry["file"] for entry in files["study"] if entry["status"] == "active"}
    for asset in resources:
        if asset.kind in ("phenotype", "assay", "chemistry") and asset.filename not in available:
            raise ValueError("Assay missing from public archive listing")
    runs = sequence_inventory(source / "runs.tsv")
    _, evidence = load_public(source)
    return {"resources": details, "sequencing": runs, "cohorts": evidence}


def collect(resources: list[Resource], destination: Path) -> Record:
    if destination.exists():
        raise FileExistsError("Choose a new directory for the public archive")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as folder:
        workspace = Path(folder)
        for entry in resources:
            payload = download(entry)
            check_content(entry, payload)
            (workspace / entry.filename).write_bytes(payload)
        audit = audit_archive(resources, workspace)
        os.replace(workspace, destination)
    return audit


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Validate public cohort workbooks, sequencing records and serum assays"
    )
    parser.add_argument("registry", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("report", type=Path)
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument(
        "--tables",
        action="store_true",
        help="Only require measurement tables, crosswalks, endpoint evidence and assay listing",
    )
    args = parser.parse_args()
    assets = registry(args.registry)
    if args.tables:
        kinds = {"directory", "assay", "phenotype", "chemistry", "run_table", "workbook"}
        assets = [asset for asset in assets if asset.kind in kinds]
    action = collect if args.fetch else audit_archive
    report = action(assets, args.directory)
    write_json(args.report, report)


if __name__ == "__main__":
    main()
