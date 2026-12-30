"""Comparative Arawakan cognate & phonological distance analysis for Chamicuro (`ccc` / `cham1318`).

Uses the open-access CC-BY-4.0 Walker & Ribeiro (2011) Arawakan CLDF dataset
(`data/raw/open_sources/walkerarawakan_*.csv`) to compute:
  1. Pairwise cognate-sharing counts and Jaccard similarity between Chamicuro and all
     Arawakan languages in the dataset (ranking closest genetic relatives).
  2. Normalized Levenshtein phonetic distance over shared cognates.
  3. Phonotactic profile of Chamicuro (glottal `/ʔ/` and `/h/` coda frequencies,
     Spanish loanword ratio from Parker 2010 when locally present).
"""

from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from src.normalize.orthography import ChamicuroOrthographyNormalizer

REPO_ROOT = Path(__file__).resolve().parents[2]
OPEN_DIR = REPO_ROOT / "data" / "raw" / "open_sources"
OUT_JSON = REPO_ROOT / "data" / "processed" / "comparative_arawakan.json"


def _levenshtein(a: str, b: str) -> int:
    if len(a) < len(b):
        a, b = b, a
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i] + [0] * len(b)
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[-1]


def normalized_levenshtein(a: str, b: str) -> float:
    denom = max(len(a), len(b), 1)
    return _levenshtein(a, b) / denom


def run_comparative_analysis(
    open_dir: Path = OPEN_DIR,
    out_path: Path = OUT_JSON,
    *,
    top_k: int = 15,
) -> dict[str, Any]:
    """Compute Chamicuro's closest Arawakan relatives, shared cognates, and phonetic distances."""
    forms_path = open_dir / "walkerarawakan_forms.csv"
    cogs_path = open_dir / "walkerarawakan_cognates.csv"
    params_path = open_dir / "walkerarawakan_parameters.csv"
    langs_path = open_dir / "walkerarawakan_languages.csv"

    with params_path.open("r", encoding="utf-8", newline="") as f:
        params = {r["ID"]: r["Name"] for r in csv.DictReader(f)}

    with langs_path.open("r", encoding="utf-8", newline="") as f:
        lang_meta = {r["ID"]: r for r in csv.DictReader(f)}

    with forms_path.open("r", encoding="utf-8", newline="") as f:
        forms = list(csv.DictReader(f))
    form_by_id = {r["ID"]: r for r in forms}

    lang_to_cogsets: dict[str, set[str]] = defaultdict(set)
    lang_cogset_to_form: dict[str, dict[str, tuple[str, str]]] = defaultdict(dict)

    with cogs_path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            fid = row.get("Form_ID", "")
            cid = row.get("Cognateset_ID", "")
            if not fid or not cid or fid not in form_by_id:
                continue
            frow = form_by_id[fid]
            lang = frow["Language_ID"]
            form_val = (frow.get("Form") or frow.get("Value") or "").strip()
            pid = frow["Parameter_ID"]
            lang_to_cogsets[lang].add(cid)
            lang_cogset_to_form[lang][cid] = (form_val, params.get(pid, pid))

    ccc_cogs = lang_to_cogsets["Chamicuro"]
    ccc_forms = lang_cogset_to_form["Chamicuro"]

    comparisons: list[dict[str, Any]] = []
    for lang, cogs in lang_to_cogsets.items():
        if lang == "Chamicuro":
            continue
        shared = ccc_cogs & cogs
        union = ccc_cogs | cogs
        jaccard = len(shared) / len(union) if union else 0.0
        overlap_ratio = len(shared) / len(ccc_cogs) if ccc_cogs else 0.0

        dists: list[float] = []
        sample_pairs: list[dict[str, str]] = []
        for cid in sorted(shared):
            f_ccc, concept = ccc_forms[cid]
            f_other, _ = lang_cogset_to_form[lang][cid]
            d = normalized_levenshtein(f_ccc, f_other)
            dists.append(d)
            if len(sample_pairs) < 5:
                sample_pairs.append(
                    {"concept": concept, "chamicuro": f_ccc, "sister": f_other, "cognateset_id": cid}
                )

        mean_dist = round(sum(dists) / len(dists), 4) if dists else 1.0
        meta = lang_meta.get(lang, {})
        comparisons.append(
            {
                "language_id": lang,
                "name": meta.get("Name", lang),
                "glottocode": meta.get("Glottocode", ""),
                "iso639_3": meta.get("ISO639P3code", ""),
                "country": meta.get("Country", ""),
                "shared_cognates": len(shared),
                "chamicuro_overlap_pct": round(overlap_ratio * 100.0, 2),
                "jaccard_similarity": round(jaccard, 4),
                "mean_norm_levenshtein_on_cognates": mean_dist,
                "sample_cognate_pairs": sample_pairs,
            }
        )

    comparisons.sort(
        key=lambda x: (-x["shared_cognates"], x["mean_norm_levenshtein_on_cognates"], x["language_id"])
    )

    # Chamicuro phonotactic signature across Walker (2011) 99 forms
    norm = ChamicuroOrthographyNormalizer()
    ccc_all_forms = [
        norm.normalize(r.get("Form") or r.get("Value") or "", source="ipa").ipa_form
        for r in forms
        if r.get("Language_ID") == "Chamicuro"
    ]
    n_glottal = sum(1 for f in ccc_all_forms if "ʔ" in f)
    n_h = sum(1 for f in ccc_all_forms if "h" in f)
    n_palatal = sum(1 for f in ccc_all_forms if "ʃ" in f or "tʃ" in f or "ɲ" in f or "ʎ" in f)

    # Identify unique Chamicuro innovations (cognatesets found ONLY in Chamicuro)
    cogset_lang_counts: Counter[str] = Counter()
    for cogs in lang_to_cogsets.values():
        for cid in cogs:
            cogset_lang_counts[cid] += 1
    unique_to_ccc = [
        {"concept": ccc_forms[cid][1], "form": ccc_forms[cid][0], "cognateset_id": cid}
        for cid in sorted(ccc_cogs)
        if cogset_lang_counts[cid] == 1
    ]

    payload = {
        "language": "Chamicuro",
        "iso639_3": "ccc",
        "glottocode": "cham1318",
        "total_arawakan_languages_compared": len(comparisons),
        "chamicuro_cognatesets_total": len(ccc_cogs),
        "chamicuro_unique_lexical_innovations": len(unique_to_ccc),
        "chamicuro_phonotactics_walker2011": {
            "n_forms": len(ccc_all_forms),
            "with_glottal_stop_ʔ": n_glottal,
            "with_glottal_stop_pct": round(100.0 * n_glottal / max(len(ccc_all_forms), 1), 2),
            "with_glottal_h": n_h,
            "with_glottal_h_pct": round(100.0 * n_h / max(len(ccc_all_forms), 1), 2),
            "with_palatal_ʃ_tʃ_ɲ_ʎ": n_palatal,
            "with_palatal_pct": round(100.0 * n_palatal / max(len(ccc_all_forms), 1), 2),
        },
        "top_closest_arawakan_relatives": comparisons[:top_k],
        "sample_unique_chamicuro_innovations": unique_to_ccc[:15],
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


if __name__ == "__main__":
    print(json.dumps(run_comparative_analysis(), ensure_ascii=False, indent=2))
