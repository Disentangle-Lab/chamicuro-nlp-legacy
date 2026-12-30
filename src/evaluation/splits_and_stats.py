"""Document-level, variety-isolated splits and corpus statistics for Chamicuro (`ccc`).

Splits strictly by `doc_id` within each `variety` so no document can appear in both
train and test splits (zero line-level leakage).
"""

from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from src.connectors.base import LicenseGate

REPO_ROOT = Path(__file__).resolve().parents[2]
DB_CSV = REPO_ROOT / "data" / "database" / "chamicuro_units.csv"
SPLITS_DIR = REPO_ROOT / "data" / "processed" / "splits"
SPLITS_JSON = SPLITS_DIR / "doc_splits_by_variety.json"
STATS_JSON = SPLITS_DIR / "corpus_stats.json"


def _stable_doc_hash(doc_id: str, seed: int = 42) -> int:
    digest = hashlib.sha256(f"{seed}:{doc_id}".encode("utf-8")).hexdigest()
    return int(digest[:8], 16)


def build_splits_and_stats(
    csv_path: Path = DB_CSV,
    out_dir: Path = SPLITS_DIR,
    *,
    test_ratio: float = 0.25,
    seed: int = 42,
    redistributable_only: bool = True,
) -> dict[str, Any]:
    """Compute leak-free document-level splits per variety and summary statistics."""
    out_dir.mkdir(parents=True, exist_ok=True)
    gate = LicenseGate()

    with csv_path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    if redistributable_only:
        rows = [r for r in rows if gate.is_redistributable(r["source_id"])]

    docs_by_variety: dict[str, set[str]] = defaultdict(set)
    poly_docs_by_variety: dict[str, set[str]] = defaultdict(set)
    for r in rows:
        docs_by_variety[r["variety"]].add(r["doc_id"])
        mseg = r.get("morph_seg", "")
        if "-" in mseg or "=" in mseg:
            poly_docs_by_variety[r["variety"]].add(r["doc_id"])

    splits_by_variety: dict[str, dict[str, list[str]]] = {}
    for variety, doc_set in sorted(docs_by_variety.items()):
        poly_docs = sorted(
            poly_docs_by_variety[variety], key=lambda d: _stable_doc_hash(d, seed=seed)
        )
        other_docs = sorted(
            doc_set - poly_docs_by_variety[variety], key=lambda d: _stable_doc_hash(d, seed=seed)
        )
        n_poly_test = max(1, round(len(poly_docs) * test_ratio)) if len(poly_docs) >= 2 else 0
        n_other_test = max(1, round(len(other_docs) * test_ratio)) if len(other_docs) >= 2 else 0
        test_docs = sorted(poly_docs[:n_poly_test] + other_docs[:n_other_test])
        train_docs = sorted(poly_docs[n_poly_test:] + other_docs[n_other_test:])
        assert not (set(train_docs) & set(test_docs)), "Document leakage detected!"
        splits_by_variety[variety] = {
            "train_doc_ids": train_docs,
            "test_doc_ids": test_docs,
        }

    stats = {
        "total_units": len(rows),
        "by_source": dict(Counter(r["source_id"] for r in rows)),
        "by_variety": dict(Counter(r["variety"] for r in rows)),
        "by_unit_type": dict(Counter(r["unit_type"] for r in rows)),
        "by_boundary_gold_level": dict(Counter(r["boundary_gold_level"] for r in rows)),
        "unique_doc_ids": sum(len(v) for v in docs_by_variety.values()),
    }

    (out_dir / "doc_splits_by_variety.json").write_text(
        json.dumps(splits_by_variety, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out_dir / "corpus_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return {"splits": splits_by_variety, "stats": stats}


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Build leak-free document-level splits for Chamicuro.")
    parser.add_argument("--include-local-research", action="store_true")
    args = parser.parse_args()
    res = build_splits_and_stats(redistributable_only=not args.include_local_research)
    print(json.dumps(res, ensure_ascii=False, indent=2))
