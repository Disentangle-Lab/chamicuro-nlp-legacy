"""Build the multi-layer Chamicuro linguistic database (CSV, JSONL, SQLite) with deduplication.

Deduplication is performed strictly within `(variety, doc_id, unit_type, text_norm)`
so cross-variety attestations are preserved separately while exact in-document
duplicates are removed and logged.
"""

from __future__ import annotations

import csv
import json
import sqlite3
from pathlib import Path
from typing import Any

from src.connectors.base import LicenseGate, SourceConnector
from src.connectors.parker_sil import ParkerSILConnector
from src.connectors.seed_sample import SeedSampleConnector
from src.connectors.walker_arawakan import WalkerArawakanConnector
from src.database.schema import CSV_COLUMNS, ChamicuroUnit

REPO_ROOT = Path(__file__).resolve().parents[2]
DB_DIR = REPO_ROOT / "data" / "database"
DB_CSV = DB_DIR / "chamicuro_units.csv"
DB_JSONL = DB_DIR / "chamicuro_units.jsonl"
DB_SQLITE = DB_DIR / "chamicuro_corpus.sqlite"
DEDUP_REPORT = DB_DIR / "dedup_report.json"


def deduplicate_units(units: list[ChamicuroUnit]) -> tuple[list[ChamicuroUnit], dict[str, Any]]:
    """Remove exact duplicates within (variety, doc_id, unit_type, text_norm) and report counts."""
    seen: set[tuple[str, str, str, str]] = set()
    kept: list[ChamicuroUnit] = []
    dropped_by_source: dict[str, int] = {}

    for u in units:
        key = (u.variety, u.doc_id, u.unit_type, u.text_norm)
        if key in seen:
            dropped_by_source[u.source_id] = dropped_by_source.get(u.source_id, 0) + 1
            continue
        seen.add(key)
        kept.append(u)

    report = {
        "input_units": len(units),
        "kept_units": len(kept),
        "duplicates_removed": len(units) - len(kept),
        "duplicates_removed_by_source": dropped_by_source,
    }
    return kept, report


def _write_sqlite(units: list[ChamicuroUnit], sqlite_path: Path) -> None:
    if sqlite_path.exists():
        sqlite_path.unlink()
    conn = sqlite3.connect(sqlite_path)
    try:
        cols_sql = ", ".join(
            f"{c} INTEGER" if c == "line_num" else f"{c} TEXT"
            for c in CSV_COLUMNS
        )
        conn.execute(f"CREATE TABLE units ({cols_sql}, PRIMARY KEY (id))")
        placeholders = ", ".join(["?"] * len(CSV_COLUMNS))
        rows = [tuple(getattr(u, c) for c in CSV_COLUMNS) for u in units]
        conn.executemany(
            f"INSERT INTO units ({', '.join(CSV_COLUMNS)}) VALUES ({placeholders})", rows
        )
        conn.execute("CREATE INDEX idx_units_variety ON units(variety)")
        conn.execute("CREATE INDEX idx_units_doc ON units(doc_id)")
        conn.execute("CREATE INDEX idx_units_source ON units(source_id)")
        conn.commit()
    finally:
        conn.close()


def build_database(
    connectors: list[SourceConnector] | None = None,
    out_dir: Path = DB_DIR,
) -> dict[str, Any]:
    """Run all connectors, deduplicate, audit license status, and write CSV/JSONL/SQLite."""
    out_dir.mkdir(parents=True, exist_ok=True)
    gate = LicenseGate()

    if connectors is None:
        connectors = [
            SeedSampleConnector(),
            WalkerArawakanConnector(),
            ParkerSILConnector(),
        ]

    raw_units: list[ChamicuroUnit] = []
    loaded_by_source: dict[str, int] = {}
    for conn in connectors:
        loaded = conn.load_units()
        loaded_by_source[conn.source_id] = len(loaded)
        raw_units.extend(loaded)

    deduped, dedup_report = deduplicate_units(raw_units)
    redistributable, blocked = gate.filter_redistributable(deduped)

    csv_path = out_dir / "chamicuro_units.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for u in deduped:
            writer.writerow(u.model_dump())

    jsonl_path = out_dir / "chamicuro_units.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as f:
        for u in deduped:
            f.write(u.model_dump_json() + "\n")

    _write_sqlite(deduped, out_dir / "chamicuro_corpus.sqlite")

    summary = {
        "loaded_by_source": loaded_by_source,
        "dedup": dedup_report,
        "redistributable_units": len(redistributable),
        "license_blocked_by_source": blocked,
    }
    (out_dir / "dedup_report.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary


if __name__ == "__main__":
    report = build_database()
    print(json.dumps(report, ensure_ascii=False, indent=2))
