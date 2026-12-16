from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import rarfile
from openpyxl import load_workbook

from .protocol import Record
from .storage import write_json

PLASMA_SOURCE = "41467_2026_77040_MOESM4_ESM.xlsx"


def source_window(workbook: Path) -> Record:
    book = load_workbook(workbook, read_only=True, data_only=True)
    try:
        source = book["Supplemental Figure S7c"]
        candidates = [
            v
            for row in source.iter_rows(max_row=8, values_only=True)
            for v in row
            if isinstance(v, str) and "AECOPD" in v
        ]
        if candidates != ["AECOPD in 3 year"]:
            raise ValueError(
                "Changed plasma endpoint. Review its observation window before inclusion."
            )
        return {
            "status": "BLOCKED",
            "evidence_sheet": source.title,
            "endpoint": candidates[0],
            "required": "Individual 365-day events linked to baselines and follow-up days",
            "reason": "The published outcome spans three years. No annual event inferred.",
            "sheets": len(book.sheetnames),
        }
    finally:
        book.close()


def spectra_index(archive: Path) -> Record:
    if archive.suffix.lower() == ".zip":
        with ZipFile(archive) as z:
            names = [i.filename for i in z.infolist() if not i.is_dir()]
    elif archive.suffix.lower() == ".rar":
        with rarfile.RarFile(archive) as r:
            entries = [i for i in r.infolist() if not i.isdir()]
            if r.strerror() is not None:
                raise ValueError("Truncated RAR index")
            names = [item.filename for item in entries]
    else:
        raise ValueError("Expected one OMIX ZIP or RAR archive")
    kinds = Counter(Path(n).suffix.lower() for n in names)
    if not names or not kinds.keys() & {".cdf", ".mzml"}:
        raise ValueError("Expected raw mass spectrometry files")
    return {
        "members": len(names),
        "extensions": dict(kinds),
        "directories": len({str(Path(n).parent) for n in names}),
        "non_spectral_members": sum(n for k, n in kinds.items() if k not in (".cdf", ".mzml")),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Inspect raw plasma archives without extracting participant files"
    )
    parser.add_argument("directory", type=Path)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    info = source_window(args.directory / PLASMA_SOURCE)
    for name in ("OMIX011501-01.zip", "OMIX011501-02.rar"):
        info[name] = spectra_index(args.directory / name)
    write_json(args.report, info)


if __name__ == "__main__":
    main()
