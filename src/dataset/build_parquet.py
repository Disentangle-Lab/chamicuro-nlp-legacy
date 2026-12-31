"""License-gated Parquet & Hugging Face Dataset Card publisher for Chamicuro (`ccc`).

Exports ONLY units whose `source_id` passes `LicenseGate.is_redistributable()`
into `data/processed/parquet/`:
  - `chamicuro_units.parquet`
  - `chamicuro_units.jsonl`
  - `README.md` (Hugging Face Dataset Card)
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from src.connectors.base import LicenseGate

REPO_ROOT = Path(__file__).resolve().parents[2]
DB_CSV = REPO_ROOT / "data" / "database" / "chamicuro_units.csv"
PARQUET_DIR = REPO_ROOT / "data" / "processed" / "parquet"


def build_parquet(csv_path: Path = DB_CSV, out_dir: Path = PARQUET_DIR) -> dict[str, Any]:
    """Export license-verified Chamicuro units to Parquet and JSONL with a Dataset Card."""
    out_dir.mkdir(parents=True, exist_ok=True)
    gate = LicenseGate()

    with csv_path.open("r", encoding="utf-8", newline="") as f:
        all_rows = list(csv.DictReader(f))

    allowed = [r for r in all_rows if gate.is_redistributable(r["source_id"])]
    blocked_count = len(all_rows) - len(allowed)

    for r in allowed:
        r["line_num"] = int(r["line_num"])  # type: ignore[assignment]

    if allowed:
        table = pa.Table.from_pylist(allowed)
        pq.write_table(table, out_dir / "chamicuro_units.parquet")

    with (out_dir / "chamicuro_units.jsonl").open("w", encoding="utf-8") as f:
        for r in allowed:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    card = f"""---
language:
- ccc
- es
- en
license: cc-by-4.0
pretty_name: Chamicuro NLP Legacy (ccc / cham1318)
size_categories:
- n<1K
tags:
- chamicuro
- arawakan
- amazonian-languages
- low-resource-nlp
- morphological-segmentation
- tokenization
- cldf
configs:
- config_name: default
  data_files:
  - split: train
    path: data/chamicuro_units.parquet
- config_name: cldf_forms
  data_files:
  - split: train
    path: cldf/forms.csv
- config_name: cldf_examples
  data_files:
  - split: train
    path: cldf/examples.csv
---

# Chamicuro NLP Legacy (`ccc` / `cham1318`)

License-gated 5-layer computational linguistics corpus for **Chamicuro** (`ccc` / `cham1318`), aligned with Disentangle Lab's `ainu-nlp-legacy` and `cholon-nlp-legacy` architecture.

- **Exported redistributable units:** {len(allowed)}
- **License-blocked units excluded:** {blocked_count}
- **Code license:** Apache License 2.0
- **Data license:** CC BY 4.0 (per `config/sources_catalog.json`)
"""
    (out_dir / "README.md").write_text(card, encoding="utf-8")

    return {
        "parquet_dir": str(out_dir),
        "exported_units": len(allowed),
        "license_blocked": blocked_count,
    }


if __name__ == "__main__":
    print(json.dumps(build_parquet(), ensure_ascii=False, indent=2))
