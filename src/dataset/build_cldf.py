"""License-gated CLDF Wordlist/Corpus publisher for Chamicuro (`ccc` / `cham1318`).

Exports ONLY units whose `source_id` passes `LicenseGate.is_redistributable()`
into `data/processed/cldf/`:
  - `cldf-metadata.json`
  - `languages.csv`
  - `forms.csv`
  - `examples.csv`
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from src.connectors.base import LicenseGate

REPO_ROOT = Path(__file__).resolve().parents[2]
DB_CSV = REPO_ROOT / "data" / "database" / "chamicuro_units.csv"
CLDF_DIR = REPO_ROOT / "data" / "processed" / "cldf"


def build_cldf(csv_path: Path = DB_CSV, out_dir: Path = CLDF_DIR) -> dict[str, Any]:
    """Export license-verified Chamicuro units to a standard CLDF package."""
    out_dir.mkdir(parents=True, exist_ok=True)
    gate = LicenseGate()

    with csv_path.open("r", encoding="utf-8", newline="") as f:
        all_rows = list(csv.DictReader(f))

    allowed = [r for r in all_rows if gate.is_redistributable(r["source_id"])]
    blocked_count = len(all_rows) - len(allowed)

    # languages.csv
    with (out_dir / "languages.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=["ID", "Name", "Glottocode", "ISO639P3code", "Macroarea", "Latitude", "Longitude"],
        )
        w.writeheader()
        w.writerow(
            {
                "ID": "chamicuro",
                "Name": "Chamicuro",
                "Glottocode": "cham1318",
                "ISO639P3code": "ccc",
                "Macroarea": "South America",
                "Latitude": "-5.17",
                "Longitude": "-75.67",
            }
        )

    # forms.csv (single-word units)
    word_rows = [r for r in allowed if r["unit_type"] == "word"]
    with (out_dir / "forms.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "ID",
                "Language_ID",
                "Value",
                "Form",
                "Morph_Seg",
                "Gloss",
                "Translation_EN",
                "Translation_ES",
                "Cognateset_ID",
                "Source",
            ],
        )
        w.writeheader()
        for r in word_rows:
            w.writerow(
                {
                    "ID": r["id"],
                    "Language_ID": "chamicuro",
                    "Value": r["text_original"],
                    "Form": r["text_norm"],
                    "Morph_Seg": r["morph_seg"],
                    "Gloss": r["gloss"],
                    "Translation_EN": r["translation_en"],
                    "Translation_ES": r["translation_es"],
                    "Cognateset_ID": r["cognateset_id"],
                    "Source": r["source_id"],
                }
            )

    # examples.csv (phrase / sentence units)
    ex_rows = [r for r in allowed if r["unit_type"] in ("phrase", "sentence")]
    with (out_dir / "examples.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "ID",
                "Language_ID",
                "Primary_Text",
                "Analyzed_Word",
                "Gloss",
                "Translated_Text",
                "Translation_ES",
                "Source",
            ],
        )
        w.writeheader()
        for r in ex_rows:
            w.writerow(
                {
                    "ID": r["id"],
                    "Language_ID": "chamicuro",
                    "Primary_Text": r["text_original"],
                    "Analyzed_Word": r["morph_seg"],
                    "Gloss": r["gloss"],
                    "Translated_Text": r["translation_en"],
                    "Translation_ES": r["translation_es"],
                    "Source": r["source_id"],
                }
            )

    metadata = {
        "@context": ["http://www.w3.org/ns/csvw", {"@language": "en"}],
        "dc:conformsTo": "http://cldf.clld.org/v1.0/terms.rdf#Wordlist",
        "dc:title": "Chamicuro NLP Legacy CLDF Package (ccc / cham1318)",
        "dc:license": "https://creativecommons.org/licenses/by/4.0/",
        "tables": [
            {"url": "languages.csv", "dc:conformsTo": "http://cldf.clld.org/v1.0/terms.rdf#LanguageTable"},
            {"url": "forms.csv", "dc:conformsTo": "http://cldf.clld.org/v1.0/terms.rdf#FormTable"},
            {"url": "examples.csv", "dc:conformsTo": "http://cldf.clld.org/v1.0/terms.rdf#ExampleTable"},
        ],
    }
    (out_dir / "cldf-metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return {
        "cldf_dir": str(out_dir),
        "forms_exported": len(word_rows),
        "examples_exported": len(ex_rows),
        "license_blocked": blocked_count,
    }


if __name__ == "__main__":
    print(json.dumps(build_cldf(), ensure_ascii=False, indent=2))
