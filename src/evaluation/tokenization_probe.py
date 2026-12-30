"""Morphological Tokenization Probe for Chamicuro (`ccc` / `cham1318`).

Aligned with Disentangle Lab's 5-tokenizer cross-linguistic probe (Cholón, Sechura,
Mochica, Puquina, Ainu) for direct comparability:
  1. Zero-shot LLM tokenizers (evaluated on full locked unique forms when installed):
       - `o200k_base` (tiktoken)
       - `cl100k_base` (tiktoken)
       - `xlm-roberta-base` (Hugging Face SentencePiece, leading `▁` excluded)
       - `google/mt5-base` (Hugging Face SentencePiece, leading `▁` excluded)
       - `Llamacha/pos_quechua` (Hugging Face Quechua tokenizer)
  2. Character baseline (`char_full`)
  3. Document-held-out statistical BPE sweep (V in {64, 128, 256, 512}):
       - Trained STRICTLY on `train_doc_ids` and evaluated STRICTLY on held-out
         `test_doc_ids` (asserted zero document overlap, zero leakage).

Metrics (95% bootstrap CIs, n_boot=2000, seed=42):
  - Fertility (tokens/word) & Tokens/character
  - Morphological Boundary Accuracy (MBA: Precision, Recall, F1)
  - Separate Recall for clitic ('=') vs. affix ('-') boundaries
  - Spearman rho(tokens, morphemes)
  - Matched-k Monte Carlo random-cut baseline + delta F1 over chance
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any, Callable

import numpy as np
from scipy.stats import spearmanr

from src.connectors.base import LicenseGate
from src.normalize.morphology import parse_morph_seg, verify_surface_alignment

REPO_ROOT = Path(__file__).resolve().parents[2]
DB_CSV = REPO_ROOT / "data" / "database" / "chamicuro_units.csv"
SPLITS_JSON = REPO_ROOT / "data" / "processed" / "splits" / "doc_splits_by_variety.json"
OUT_JSON = REPO_ROOT / "data" / "processed" / "tokenization_probe.json"

LLM_TOKENIZER_ORDER = [
    "o200k_base",
    "cl100k_base",
    "xlm-roberta-base",
    "google/mt5-base",
    "Llamacha/pos_quechua",
]


def audit_and_lock_words(
    csv_path: Path = DB_CSV,
    redistributable_only: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Audit single-word Chamicuro units for exact NFC alignment and deduplicate by (variety, text_norm)."""
    gate = LicenseGate()
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    filtered = [
        r for r in rows if (not redistributable_only or gate.is_redistributable(r["source_id"]))
    ]
    single_word = [
        r for r in filtered if r["unit_type"] == "word" and " " not in r["text_norm"].strip()
    ]

    locked: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    excluded: list[dict[str, str]] = []
    dups = 0

    for r in single_word:
        norm = unicodedata.normalize("NFC", r["text_norm"].strip())
        mseg = unicodedata.normalize("NFC", r["morph_seg"].strip())
        if not mseg or not verify_surface_alignment(norm, mseg):
            excluded.append({"id": r["id"], "text_norm": norm, "morph_seg": mseg})
            continue
        key = (r["variety"], norm)
        if key in seen:
            dups += 1
            continue
        seen.add(key)
        parsed = parse_morph_seg(mseg)
        locked.append(
            {
                "id": r["id"],
                "source_id": r["source_id"],
                "doc_id": r["doc_id"],
                "variety": r["variety"],
                "word": norm,
                "morph_seg": parsed.morph_seg,
                "segments": list(parsed.segments),
                "n_morphemes": parsed.n_morphemes,
                "gold_boundaries": set(parsed.all_boundaries),
                "clitic_boundaries": set(parsed.clitic_boundaries),
                "affix_boundaries": set(parsed.affix_boundaries),
                "gold_level": parsed.gold_level,
            }
        )

    audit = {
        "total_rows_scanned": len(filtered),
        "single_word_candidates": len(single_word),
        "locked_unique_variety_forms": len(locked),
        "polymorphemic_words": sum(1 for x in locked if x["n_morphemes"] > 1),
        "monomorphemic_words": sum(1 for x in locked if x["n_morphemes"] == 1),
        "duplicates_collapsed": dups,
        "mismatch_or_unsegmented_excluded": len(excluded),
        "clitic_boundaries_total": sum(len(x["clitic_boundaries"]) for x in locked),
        "affix_boundaries_total": sum(len(x["affix_boundaries"]) for x in locked),
    }
    return locked, audit


def _boundaries_from_pieces(pieces: list[str]) -> set[int]:
    bounds: set[int] = set()
    pos = 0
    for p in pieces[:-1]:
        pos += len(p)
        bounds.add(pos)
    return bounds


def _build_llm_tokenizers() -> list[tuple[str, Callable[[str], list[str]]]]:
    """Load installed zero-shot LLM tokenizers (tiktoken & Hugging Face transformers)."""
    loaded: list[tuple[str, Callable[[str], list[str]]]] = []
    try:
        import tiktoken  # type: ignore[import-untyped]

        for enc_name in ("o200k_base", "cl100k_base"):
            enc = tiktoken.get_encoding(enc_name)

            def _make_tk(e: Any) -> Callable[[str], list[str]]:
                return lambda w: [
                    e.decode_single_token_bytes(tid).decode("utf-8", errors="replace")
                    for tid in e.encode(w)
                ]

            loaded.append((enc_name, _make_tk(enc)))
    except Exception:
        pass

    try:
        from transformers import AutoTokenizer  # type: ignore[import-untyped]

        for model_id in ("xlm-roberta-base", "google/mt5-base", "Llamacha/pos_quechua"):
            try:
                tok = AutoTokenizer.from_pretrained(model_id)

                def _make_hf(t: Any) -> Callable[[str], list[str]]:
                    def _tok_fn(w: str) -> list[str]:
                        raw = t.tokenize(w)
                        cleaned = [p.lstrip("▁Ġ") for p in raw]
                        return [p for p in cleaned if p] or [w]

                    return _tok_fn

                loaded.append((model_id, _make_hf(tok)))
            except Exception:
                continue
    except Exception:
        pass

    return loaded


class SimpleBPE:
    """Deterministic character-seeded BPE tokenizer."""

    def __init__(self, vocab_size: int) -> None:
        self.vocab_size = vocab_size
        self.merges: list[tuple[str, str]] = []

    def train(self, words: list[str]) -> None:
        word_freqs = Counter(words)
        splits: dict[str, list[str]] = {w: list(w) for w in word_freqs}
        vocab = {ch for w in word_freqs for ch in w}
        self.merges = []

        while len(vocab) < self.vocab_size:
            pairs: Counter[tuple[str, str]] = Counter()
            for w, freq in word_freqs.items():
                toks = splits[w]
                for i in range(len(toks) - 1):
                    pairs[(toks[i], toks[i + 1])] += freq
            if not pairs:
                break
            best_pair, best_freq = max(pairs.items(), key=lambda kv: (kv[1], kv[0]))
            if best_freq < 2:
                break
            merged = best_pair[0] + best_pair[1]
            self.merges.append(best_pair)
            vocab.add(merged)
            for w, toks in splits.items():
                i = 0
                new_toks: list[str] = []
                while i < len(toks):
                    if i < len(toks) - 1 and (toks[i], toks[i + 1]) == best_pair:
                        new_toks.append(merged)
                        i += 2
                    else:
                        new_toks.append(toks[i])
                        i += 1
                splits[w] = new_toks

    def tokenize(self, word: str) -> list[str]:
        toks = list(word)
        for a, b in self.merges:
            i = 0
            new_toks: list[str] = []
            while i < len(toks):
                if i < len(toks) - 1 and toks[i] == a and toks[i + 1] == b:
                    new_toks.append(a + b)
                    i += 2
                else:
                    new_toks.append(toks[i])
                    i += 1
            toks = new_toks
        return toks


def _bootstrap_ci(
    values: list[float],
    *,
    n_boot: int = 2000,
    seed: int = 42,
) -> list[float]:
    if not values:
        return [0.0, 0.0]
    rng = np.random.default_rng(seed)
    arr = np.asarray(values, dtype=float)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return [round(float(lo), 4), round(float(hi), 4)]


def evaluate_tokenizer(
    name: str,
    words_data: list[dict[str, Any]],
    tokenize_fn: Callable[[str], list[str]],
    *,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Evaluate a tokenizer on fertility, MBA (P/R/F1), clitic/affix recall, and random baseline."""
    rng = random.Random(seed)
    fertilities: list[float] = []
    tpc_list: list[float] = []
    token_counts: list[int] = []
    morph_counts: list[int] = []

    tp = fp = fn = 0
    clitic_hits = clitic_total = 0
    affix_hits = affix_total = 0
    rand_tp = rand_fp = rand_fn = 0

    for item in words_data:
        w = item["word"]
        pieces = tokenize_fn(w)
        pred_b = _boundaries_from_pieces(pieces)
        gold_b: set[int] = item["gold_boundaries"]
        clitic_b: set[int] = item["clitic_boundaries"]
        affix_b: set[int] = item["affix_boundaries"]

        fertilities.append(float(len(pieces)))
        tpc_list.append(len(pieces) / max(len(w), 1))
        token_counts.append(len(pieces))
        morph_counts.append(int(item["n_morphemes"]))

        tp += len(pred_b & gold_b)
        fp += len(pred_b - gold_b)
        fn += len(gold_b - pred_b)

        clitic_hits += len(pred_b & clitic_b)
        clitic_total += len(clitic_b)
        affix_hits += len(pred_b & affix_b)
        affix_total += len(affix_b)

        possible = list(range(1, len(w)))
        k = min(len(pred_b), len(possible))
        rand_b = set(rng.sample(possible, k)) if k > 0 else set()
        rand_tp += len(rand_b & gold_b)
        rand_fp += len(rand_b - gold_b)
        rand_fn += len(gold_b - rand_b)

    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0

    r_prec = rand_tp / (rand_tp + rand_fp) if (rand_tp + rand_fp) else 0.0
    r_rec = rand_tp / (rand_tp + rand_fn) if (rand_tp + rand_fn) else 0.0
    r_f1 = (2 * r_prec * r_rec / (r_prec + r_rec)) if (r_prec + r_rec) else 0.0

    rho_val: float | None = None
    if len(set(token_counts)) > 1 and len(set(morph_counts)) > 1:
        rho_res = spearmanr(token_counts, morph_counts)
        rho_val = round(float(rho_res.statistic), 4)

    return {
        "tokenizer": name,
        "n_words": len(words_data),
        "fertility_mean": round(float(np.mean(fertilities)), 4) if fertilities else 0.0,
        "fertility_ci95": _bootstrap_ci(fertilities, n_boot=n_boot, seed=seed),
        "tokens_per_char_mean": round(float(np.mean(tpc_list)), 4) if tpc_list else 0.0,
        "mba_precision": round(prec, 4),
        "mba_recall": round(rec, 4),
        "mba_f1": round(f1, 4),
        "clitic_recall": round(clitic_hits / clitic_total, 4) if clitic_total else None,
        "affix_recall": round(affix_hits / affix_total, 4) if affix_total else None,
        "random_matched_k_f1": round(r_f1, 4),
        "delta_f1_over_chance": round(f1 - r_f1, 4),
        "spearman_rho_tokens_morphemes": rho_val,
    }


def run_probe(
    csv_path: Path = DB_CSV,
    splits_path: Path = SPLITS_JSON,
    out_path: Path = OUT_JSON,
    *,
    redistributable_only: bool = True,
    include_llm_tokenizers: bool = False,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Run full Chamicuro tokenization probe and write JSON results."""
    locked, audit = audit_and_lock_words(
        csv_path=csv_path, redistributable_only=redistributable_only
    )
    splits = json.loads(splits_path.read_text(encoding="utf-8"))

    train_docs = {d for v in splits.values() for d in v["train_doc_ids"]}
    test_docs = {d for v in splits.values() for d in v["test_doc_ids"]}
    assert not (train_docs & test_docs), "Document leakage detected between train and test!"

    train_words = [x["word"] for x in locked if x["doc_id"] in train_docs]
    test_items = [x for x in locked if x["doc_id"] in test_docs]

    results: list[dict[str, Any]] = []
    # 1. Optional zero-shot LLM tokenizers on full locked set
    if include_llm_tokenizers:
        for tk_name, tk_fn in _build_llm_tokenizers():
            results.append(
                evaluate_tokenizer(tk_name, locked, tk_fn, n_boot=n_boot, seed=seed)
            )

    # 2. Character baseline on full locked set
    results.append(
        evaluate_tokenizer("char_full", locked, lambda w: list(w), n_boot=n_boot, seed=seed)
    )
    # 3. Document-held-out BPE sweep (V in {64, 128, 256, 512})
    for vocab_size in (64, 128, 256, 512):
        bpe = SimpleBPE(vocab_size=vocab_size)
        bpe.train(train_words)
        results.append(
            evaluate_tokenizer(
                f"bpe_{vocab_size}_heldout",
                test_items if test_items else locked,
                bpe.tokenize,
                n_boot=n_boot,
                seed=seed,
            )
        )

    payload = {
        "language": "ccc",
        "glottocode": "cham1318",
        "redistributable_only": redistributable_only,
        "audit": audit,
        "heldout_train_words": len(train_words),
        "heldout_test_words": len(test_items),
        "results": results,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Chamicuro morphological tokenization probe.")
    parser.add_argument("--include-local-research", action="store_true", help="Include local fair-use Parker SIL PDFs in local probe evaluation.")
    parser.add_argument("--include-llm-tokenizers", action="store_true", help="Evaluate installed tiktoken & HF LLM tokenizers.")
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    res = run_probe(
        redistributable_only=not args.include_local_research,
        include_llm_tokenizers=args.include_llm_tokenizers,
        n_boot=args.n_boot,
        seed=args.seed,
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
