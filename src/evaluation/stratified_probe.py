"""Stratified Morphological Tokenization Probe for Chamicuro (`ccc` / `cham1318`).

Follows Disentangle Lab's `ainu-nlp-legacy/src/evaluation/stratified_probe.py` methodology:
  1. Stratified by morpheme count:
       - `monomorphemic` (`n_morphemes == 1`): fertility, tokens/char, over-segmentation rate
       - `polymorphemic` (`n_morphemes >= 2`): MBA-P/R/F1, **prefix recall** vs. **suffix recall**,
         random matched-k F1, delta F1 vs. chance
  2. Stratified by grammatical category (Parker 2010 paradigms):
       - `nouns` (`parker2010_nouns_stem_*`)
       - `verbs` (`parker2010_verbs_stem_*`)
  3. Paired bootstrap differences (ΔMBA-F1, 95% CI, n_boot=2000, seed=42) on polymorphemic
     words across the 5 Disentangle Lab LLM tokenizers:
       - `quberta_minus_xlmr`, `quberta_minus_mt5`, `quberta_minus_o200k`,
         `xlmr_minus_o200k`, `o200k_minus_cl100k`
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Callable

import numpy as np

from src.evaluation.tokenization_probe import (
    DB_CSV,
    _boundaries_from_pieces,
    _bootstrap_ci,
    _build_llm_tokenizers,
    audit_and_lock_words,
    evaluate_tokenizer,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_JSON = REPO_ROOT / "data" / "processed" / "stratified_probe_v01.json"

PAIRED_SPECS: list[tuple[str, str, str]] = [
    ("quberta_minus_xlmr", "Llamacha/pos_quechua", "xlm-roberta-base"),
    ("quberta_minus_mt5", "Llamacha/pos_quechua", "google/mt5-base"),
    ("quberta_minus_o200k", "Llamacha/pos_quechua", "o200k_base"),
    ("xlmr_minus_o200k", "xlm-roberta-base", "o200k_base"),
    ("o200k_minus_cl100k", "o200k_base", "cl100k_base"),
]

# Known Chamicuro prefixes & suffixes from Parker (2010) paradigms
_PREFIX_FORMS = {"u", "w", "pi", "pj", "p", "i", "j", "a"}
_SUFFIX_FORMS = {"si", "kana", "tʃi", "is"}


def _split_prefix_suffix_boundaries(item: dict[str, Any]) -> tuple[set[int], set[int]]:
    """Classify each gold affix boundary as prefix (after initial prefix) vs. suffix (before final suffix)."""
    segs: list[str] = item["segments"]
    if len(segs) < 2:
        return set(), set()

    prefix_b: set[int] = set()
    suffix_b: set[int] = set()

    # First boundary is a prefix boundary if segs[0] is a known person/possessive prefix
    if segs[0] in _PREFIX_FORMS:
        prefix_b.add(len(segs[0]))

    # Last boundary is a suffix boundary if segs[-1] is a known plural/absolutive suffix
    if segs[-1] in _SUFFIX_FORMS:
        pos = sum(len(s) for s in segs[:-1])
        suffix_b.add(pos)

    return prefix_b, suffix_b


def _evaluate_monomorphemic(
    name: str,
    items: list[dict[str, Any]],
    tokenize_fn: Callable[[str], list[str]],
    *,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    ferts: list[float] = []
    tpcs: list[float] = []
    overseg = 0
    for item in items:
        w = item["word"]
        pieces = tokenize_fn(w)
        ferts.append(float(len(pieces)))
        tpcs.append(len(pieces) / max(len(w), 1))
        if len(pieces) > 1:
            overseg += 1
    return {
        "tokenizer": name,
        "n_words": len(items),
        "fertility_mean": round(float(np.mean(ferts)), 4) if ferts else 0.0,
        "fertility_ci95": _bootstrap_ci(ferts, n_boot=n_boot, seed=seed),
        "tokens_per_char_mean": round(float(np.mean(tpcs)), 4) if tpcs else 0.0,
        "over_segmentation_rate": round(overseg / len(items), 4) if items else 0.0,
    }


def _evaluate_polymorphemic_with_position(
    name: str,
    items: list[dict[str, Any]],
    tokenize_fn: Callable[[str], list[str]],
    *,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    base = evaluate_tokenizer(name, items, tokenize_fn, n_boot=n_boot, seed=seed)
    pref_hits = pref_total = 0
    suff_hits = suff_total = 0
    for item in items:
        pred_b = _boundaries_from_pieces(tokenize_fn(item["word"]))
        pb, sb = _split_prefix_suffix_boundaries(item)
        pref_hits += len(pred_b & pb)
        pref_total += len(pb)
        suff_hits += len(pred_b & sb)
        suff_total += len(sb)
    base["prefix_recall"] = round(pref_hits / pref_total, 4) if pref_total else None
    base["suffix_recall"] = round(suff_hits / suff_total, 4) if suff_total else None
    base["prefix_boundaries_total"] = pref_total
    base["suffix_boundaries_total"] = suff_total
    return base


def _paired_bootstrap_mba_f1(
    items: list[dict[str, Any]],
    tok_a: Callable[[str], list[str]],
    tok_b: Callable[[str], list[str]],
    *,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute paired bootstrap ΔMBA-F1 (A - B) and 95% CI across words."""
    n = len(items)
    tp_a = np.zeros(n, dtype=float)
    fp_a = np.zeros(n, dtype=float)
    fn_a = np.zeros(n, dtype=float)
    tp_b = np.zeros(n, dtype=float)
    fp_b = np.zeros(n, dtype=float)
    fn_b = np.zeros(n, dtype=float)

    for i, item in enumerate(items):
        gold = item["gold_boundaries"]
        pa = _boundaries_from_pieces(tok_a(item["word"]))
        pb = _boundaries_from_pieces(tok_b(item["word"]))
        tp_a[i], fp_a[i], fn_a[i] = len(pa & gold), len(pa - gold), len(gold - pa)
        tp_b[i], fp_b[i], fn_b[i] = len(pb & gold), len(pb - gold), len(gold - pb)

    def _f1(tp: np.ndarray, fp: np.ndarray, fn: np.ndarray) -> np.ndarray:
        denom = 2.0 * tp + fp + fn
        return np.where(denom > 0, 2.0 * tp / denom, 0.0)

    obs_a = float(_f1(tp_a.sum(), fp_a.sum(), fn_a.sum()))
    obs_b = float(_f1(tp_b.sum(), fp_b.sum(), fn_b.sum()))
    obs_diff = obs_a - obs_b

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_a = _f1(tp_a[idx].sum(axis=1), fp_a[idx].sum(axis=1), fn_a[idx].sum(axis=1))
    boot_b = _f1(tp_b[idx].sum(axis=1), fp_b[idx].sum(axis=1), fn_b[idx].sum(axis=1))
    diffs = boot_a - boot_b
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    significant = bool(lo > 0 or hi < 0)

    return {
        "f1_a": round(obs_a, 4),
        "f1_b": round(obs_b, 4),
        "delta_f1": round(obs_diff, 4),
        "ci95": [round(float(lo), 4), round(float(hi), 4)],
        "significant_95": significant,
    }


def run_stratified_probe(
    csv_path: Path = DB_CSV,
    out_path: Path = OUT_JSON,
    *,
    redistributable_only: bool = False,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Run full stratified + paired-bootstrap probe for Chamicuro."""
    locked, audit = audit_and_lock_words(
        csv_path=csv_path, redistributable_only=redistributable_only
    )
    mono = [x for x in locked if x["n_morphemes"] == 1]
    poly = [x for x in locked if x["n_morphemes"] >= 2]
    nouns_poly = [x for x in poly if x["doc_id"].startswith("parker2010_nouns_")]
    verbs_poly = [x for x in poly if x["doc_id"].startswith("parker2010_verbs_")]

    tokenizers: list[tuple[str, Callable[[str], list[str]]]] = _build_llm_tokenizers()
    if not tokenizers:
        tokenizers = [("char_full", lambda w: list(w))]
    tok_map = dict(tokenizers)

    mono_results = [
        _evaluate_monomorphemic(name, mono, fn, n_boot=n_boot, seed=seed)
        for name, fn in tokenizers
    ]
    poly_results = [
        _evaluate_polymorphemic_with_position(name, poly, fn, n_boot=n_boot, seed=seed)
        for name, fn in tokenizers
    ]
    noun_results = [
        _evaluate_polymorphemic_with_position(name, nouns_poly, fn, n_boot=n_boot, seed=seed)
        for name, fn in tokenizers
    ] if nouns_poly else []
    verb_results = [
        _evaluate_polymorphemic_with_position(name, verbs_poly, fn, n_boot=n_boot, seed=seed)
        for name, fn in tokenizers
    ] if verbs_poly else []

    paired_results: dict[str, Any] = {}
    for label, name_a, name_b in PAIRED_SPECS:
        if name_a in tok_map and name_b in tok_map and poly:
            paired_results[label] = {
                "a": name_a,
                "b": name_b,
                **_paired_bootstrap_mba_f1(
                    poly, tok_map[name_a], tok_map[name_b], n_boot=n_boot, seed=seed
                ),
            }

    payload = {
        "language": "ccc",
        "glottocode": "cham1318",
        "audit": audit,
        "strata_counts": {
            "monomorphemic": len(mono),
            "polymorphemic": len(poly),
            "nouns_polymorphemic": len(nouns_poly),
            "verbs_polymorphemic": len(verbs_poly),
        },
        "monomorphemic": mono_results,
        "polymorphemic": poly_results,
        "nouns_polymorphemic": noun_results,
        "verbs_polymorphemic": verb_results,
        "paired_bootstrap_mba_f1_polymorphemic": paired_results,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Run stratified Chamicuro tokenization probe.")
    parser.add_argument("--redistributable-only", action="store_true")
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    res = run_stratified_probe(
        redistributable_only=args.redistributable_only,
        n_boot=args.n_boot,
        seed=args.seed,
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
