"""Exact table-based connector for Steve Parker's SIL Peru Chamicuro 2010 PDFs.

Ingests native digital Unicode tables from locally downloaded SIL LCDD volumes in
`data/raw/pdfs/`:
  1. `52761_ChamicuroExhaustiveList.pdf` (LCDD 12, 2010) — 1,031 numbered lexical entries
     with phonemic, phonetic, SIL practical orthography, English & Spanish glosses.
  2. `52760_ChamicuroParadigms.pdf` (LCDD 11, 2010) — 626 nominal & verbal inflectional
     paradigm rows (~2,000+ inflected forms) with paradigm-anchored morphological
     segmentation (`u-/w-`, `pi-/pj-/p-`, `i-/j-`, `a-`, `-si`, `-kana`, `-tʃi`).

Registered in `config/sources_catalog.json` with `redistribution_allowed=false` per SIL's
Fair Use Policy (p. 2): ingested strictly for local scholarly analysis, SQLite database,
and tokenization probes, and NEVER exported into public CLDF/Parquet bundles.

Primary speaker credit (Parker 2010): Gregorio Orbe Caro (Lekoli Orwe Karo) & Alfonso Patow Chota.
"""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from pathlib import Path
from typing import Any

from src.database.schema import ChamicuroUnit
from src.normalize.morphology import parse_morph_seg, strip_boundary_markers, verify_surface_alignment
from src.normalize.orthography import ChamicuroOrthographyNormalizer

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PDF_DIR = REPO_ROOT / "data" / "raw" / "pdfs"
CACHE_FILE = DEFAULT_PDF_DIR / "_parker_2010_parsed_cache.json"

_STRESS_MARKS = {"\u0301", "\u0300", "\u0302", "\u0303", "\u0323", "\u032f", "\u0361"}
_PARKER_ITEM_RE = re.compile(
    r"^\s*(?P<num>\d{1,4})[.)]?\s+"
    r"(?P<form>[A-Za-zÀ-ÿʔʃʂčšñʎɾ'ʼ\-ː]+)\s+"
    r"(?P<gloss>.+?)\s*$"
)

# Header signatures in 52760_ChamicuroParadigms.pdf
_HEADER_TO_MODE: dict[str, str] = {
    "my___": "nouns_sg",
    "our___": "nouns_pl",
    "I___": "verbs_sg",
    "we___": "verbs_pl",
}
_SKIP_HEADERS = {
    "my___", "mi___", "our___", "nuestro___", "I___", "yo___", "we___", "nosotros___",
    "English gloss", "glosa en inglés",
}


def normalize_parker_phonetic(raw: str) -> str:
    """Normalize Parker (2010) phonetic/phonemic transcriptions to clean NFC phonemic IPA."""
    s = raw.strip().strip("/[]").strip()
    # Remove parenthetical notes like '(S)' or '(v. 28)'
    s = re.sub(r"\s*\([^)]*\)", "", s).strip()
    s = unicodedata.normalize("NFD", s)
    # Handle caron letters before stripping stress marks
    s = s.replace("c\u030c", "tʃ").replace("C\u030c", "tʃ")
    s = s.replace("s\u030c", "ʃ").replace("S\u030c", "ʃ")
    s = s.replace("r\u030c", "ɾ").replace("R\u030c", "ɾ")
    s = s.replace("n\u0303", "ɲ").replace("N\u0303", "ɲ")
    # Strip stress/diacritic combining marks
    s = "".join(ch for ch in s if ch not in _STRESS_MARKS)
    s = unicodedata.normalize("NFC", s).casefold()

    # Map Parker phonetic allophones -> phonemic IPA
    replacements = (
        ("dl", "l"),
        ("ƚ", "l"),
        ("ɬ", "l"),
        ("ɛ", "e"),
        ("ʊ", "u"),
        ("ŋ", "n"),
        ("y", "j"),
        ("r", "ɾ"),
        (":", "ː"),
        ("ʼ", "ʔ"),
        ("’", "ʔ"),
        ("'", "ʔ"),
    )
    for src, dst in replacements:
        s = s.replace(src, dst)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _segment_paradigm_row(
    mode: str,
    forms_norm: list[str],
    gloss_en: str,
) -> list[tuple[str, str, str]]:
    """Deterministically segment inflected paradigm forms by comparing across the paradigm row.

    Returns list of (role, morph_seg, gloss) for each column in `forms_norm`.
    Only emits a segmented `morph_seg` when the stem/affix decomposition is verified
    across the paradigm AND `strip(morph_seg) == form_norm`.
    """
    base_gloss = re.sub(r"[^a-zA-Z0-9]+", "_", gloss_en.split(",")[0].strip()).strip("_").upper() or "STEM"

    def _safe_seg(form: str, seg: str, gl: str) -> tuple[str, str]:
        if form and seg and verify_surface_alignment(form, seg):
            return seg, gl
        return (form, base_gloss) if form else ("", "")

    if mode == "nouns_sg" and len(forms_norm) == 4:
        f1, f2, f3, f_unp = forms_norm
        out: list[tuple[str, str, str]] = []
        # Detect common stem from 1SG (u-/w-) and 3SG (i-/j-)
        if f1.startswith("u") and f3.startswith("i") and f1[1:] == f3[1:] and len(f1) > 2:
            stem = f1[1:]
            out.append(("1SG", *_safe_seg(f1, f"u-{stem}", f"1SG-{base_gloss}")))
            if f2 == f"pi{stem}":
                out.append(("2SG", *_safe_seg(f2, f"pi-{stem}", f"2SG-{base_gloss}")))
            elif f2 == f"p{stem}":
                out.append(("2SG", *_safe_seg(f2, f"p-{stem}", f"2SG-{base_gloss}")))
            else:
                out.append(("2SG", *_safe_seg(f2, f2, f"2SG.{base_gloss}")))
            out.append(("3SG", *_safe_seg(f3, f"i-{stem}", f"3SG-{base_gloss}")))
        elif f1.startswith("w") and f3.startswith("j") and f1[1:] == f3[1:] and len(f1) > 2:
            stem = f1[1:]
            out.append(("1SG", *_safe_seg(f1, f"w-{stem}", f"1SG-{base_gloss}")))
            if f2 == f"pj{stem}":
                out.append(("2SG", *_safe_seg(f2, f"pj-{stem}", f"2SG-{base_gloss}")))
            else:
                out.append(("2SG", *_safe_seg(f2, f2, f"2SG.{base_gloss}")))
            out.append(("3SG", *_safe_seg(f3, f"j-{stem}", f"3SG-{base_gloss}")))
        else:
            out.extend([("1SG", f1, f"1SG.{base_gloss}"), ("2SG", f2, f"2SG.{base_gloss}"), ("3SG", f3, f"3SG.{base_gloss}")])
        out.append(("UNP", f_unp, base_gloss))
        return out

    if mode == "nouns_pl" and len(forms_norm) == 4:
        f1p, f2p, f3p, fabs = forms_norm
        out = []
        # 1PL: a-<stem>, 2PL: (pi-/p-)<stem>-si, 3PL: (i-/j-)<stem>-kana, ABS: <stem>-tʃi
        stem_1p = f1p[1:] if f1p.startswith("a") and len(f1p) > 2 else ""
        if stem_1p and (f3p.endswith("kana") and (f3p.startswith("i") or f3p.startswith("j"))):
            out.append(("1PL", *_safe_seg(f1p, f"a-{stem_1p}", f"1PL-{base_gloss}")))
        else:
            out.append(("1PL", f1p, f"1PL.{base_gloss}"))

        if f2p.endswith("si") and len(f2p) > 3:
            body = f2p[:-2]
            if stem_1p and body == f"pi{stem_1p}":
                out.append(("2PL", *_safe_seg(f2p, f"pi-{stem_1p}-si", f"2-{base_gloss}-2PL")))
            elif stem_1p and body == f"p{stem_1p}":
                out.append(("2PL", *_safe_seg(f2p, f"p-{stem_1p}-si", f"2-{base_gloss}-2PL")))
            elif stem_1p and body == stem_1p:
                out.append(("2PL", *_safe_seg(f2p, f"{stem_1p}-si", f"{base_gloss}-2PL")))
            else:
                out.append(("2PL", *_safe_seg(f2p, f"{body}-si", f"{base_gloss}-2PL")))
        else:
            out.append(("2PL", f2p, f"2PL.{base_gloss}"))

        if f3p.endswith("kana") and len(f3p) > 5:
            body = f3p[:-4]
            if body.startswith("i") and len(body) > 2:
                out.append(("3PL", *_safe_seg(f3p, f"i-{body[1:]}-kana", f"3-{base_gloss}-3PL")))
            elif body.startswith("j") and len(body) > 2:
                out.append(("3PL", *_safe_seg(f3p, f"j-{body[1:]}-kana", f"3-{base_gloss}-3PL")))
            else:
                out.append(("3PL", *_safe_seg(f3p, f"{body}-kana", f"{base_gloss}-3PL")))
        else:
            out.append(("3PL", f3p, f"3PL.{base_gloss}"))

        if fabs.endswith("tʃi") and len(fabs) > 4:
            out.append(("ABS", *_safe_seg(fabs, f"{fabs[:-3]}-tʃi", f"{base_gloss}-ABS")))
        else:
            out.append(("ABS", fabs, f"{base_gloss}.ABS"))
        return out

    if mode == "verbs_sg" and len(forms_norm) == 3:
        f1, f2, f3 = forms_norm
        if f1.startswith("u") and f3.startswith("i") and f1[1:] == f3[1:] and len(f1) > 2:
            stem = f1[1:]
            seg2 = f"pi-{stem}" if f2 == f"pi{stem}" else (f"p-{stem}" if f2 == f"p{stem}" else f2)
            gl2 = f"2SG-{base_gloss}" if "-" in seg2 else f"2SG.{base_gloss}"
            return [
                ("1SG", *_safe_seg(f1, f"u-{stem}", f"1SG-{base_gloss}")),
                ("2SG", *_safe_seg(f2, seg2, gl2)),
                ("3SG", *_safe_seg(f3, f"i-{stem}", f"3SG-{base_gloss}")),
            ]
        if f1.startswith("w") and f3.startswith("j") and f1[1:] == f3[1:] and len(f1) > 2:
            stem = f1[1:]
            seg2 = f"pj-{stem}" if f2 == f"pj{stem}" else f2
            gl2 = f"2SG-{base_gloss}" if "-" in seg2 else f"2SG.{base_gloss}"
            return [
                ("1SG", *_safe_seg(f1, f"w-{stem}", f"1SG-{base_gloss}")),
                ("2SG", *_safe_seg(f2, seg2, gl2)),
                ("3SG", *_safe_seg(f3, f"j-{stem}", f"3SG-{base_gloss}")),
            ]
        return [("1SG", f1, f"1SG.{base_gloss}"), ("2SG", f2, f"2SG.{base_gloss}"), ("3SG", f3, f"3SG.{base_gloss}")]

    if mode == "verbs_pl" and len(forms_norm) == 3:
        f1p, f2p, f3p = forms_norm
        out = []
        stem_1p = f1p[1:] if f1p.startswith("a") and len(f1p) > 2 else ""
        if stem_1p and f3p.endswith("kana"):
            out.append(("1PL", *_safe_seg(f1p, f"a-{stem_1p}", f"1PL-{base_gloss}")))
        else:
            out.append(("1PL", f1p, f"1PL.{base_gloss}"))

        if f2p.endswith("si") and len(f2p) > 3:
            body = f2p[:-2]
            if stem_1p and body == f"pi{stem_1p}":
                out.append(("2PL", *_safe_seg(f2p, f"pi-{stem_1p}-si", f"2-{base_gloss}-2PL")))
            elif stem_1p and body == f"p{stem_1p}":
                out.append(("2PL", *_safe_seg(f2p, f"p-{stem_1p}-si", f"2-{base_gloss}-2PL")))
            else:
                out.append(("2PL", *_safe_seg(f2p, f"{body}-si", f"{base_gloss}-2PL")))
        else:
            out.append(("2PL", f2p, f"2PL.{base_gloss}"))

        if f3p.endswith("kana") and len(f3p) > 5:
            body = f3p[:-4]
            if body.startswith("i") and len(body) > 2:
                out.append(("3PL", *_safe_seg(f3p, f"i-{body[1:]}-kana", f"3-{base_gloss}-3PL")))
            elif body.startswith("j") and len(body) > 2:
                out.append(("3PL", *_safe_seg(f3p, f"j-{body[1:]}-kana", f"3-{base_gloss}-3PL")))
            else:
                out.append(("3PL", *_safe_seg(f3p, f"{body}-kana", f"{base_gloss}-3PL")))
        else:
            out.append(("3PL", f3p, f"3PL.{base_gloss}"))
        return out

    return []


def parse_numbered_lexicon_lines(
    lines: list[str],
    *,
    doc_id: str,
    source_id: str = "parker_sil_local_pdfs",
) -> list[ChamicuroUnit]:
    """Fallback text-line parser for numbered lexicon entries (used in unit tests)."""
    normalizer = ChamicuroOrthographyNormalizer()
    units: list[ChamicuroUnit] = []
    for idx, line in enumerate(lines, start=1):
        match = _PARKER_ITEM_RE.match(line)
        if not match:
            continue
        raw_form = match.group("form").strip()
        gloss_raw = match.group("gloss").strip()
        if len(raw_form) < 2 or len(gloss_raw) < 2:
            continue
        norm = normalizer.normalize(raw_form, source="sil_practical")
        text_norm = strip_boundary_markers(norm.ipa_form)
        units.append(
            ChamicuroUnit(
                id=f"CCC-PARKER-{doc_id.upper()}-{match.group('num').zfill(4)}",
                source_id=source_id,
                doc_id=doc_id,
                line_num=idx,
                variety="pampa_hermosa",
                period="1987-2010",
                script_original="sil_practical",
                text_original=raw_form,
                text_translit=norm.ipa_form,
                text_norm=text_norm,
                morph_seg="",
                gloss=gloss_raw,
                gloss_status="unverified",
                boundary_gold_level="unsegmented",
                translation_es=gloss_raw,
                translation_en="",
                unit_type="word" if " " not in text_norm else "phrase",
                confidence="medium",
                rules_version="1.0.0",
            )
        )
    return units


def _extract_exhaustive_list_pdf(pdf_path: Path, source_id: str) -> list[dict[str, Any]]:
    import pymupdf

    doc = pymupdf.open(pdf_path)
    records: list[dict[str, Any]] = []
    for pg in range(len(doc)):
        for tab in doc[pg].find_tables().tables:
            for row in tab.extract():
                if not row or len(row) < 6:
                    continue
                num_s = (row[0] or "").strip().rstrip(".")
                if not num_s.isdigit():
                    continue
                num = int(num_s)
                phonemic = (row[1] or "").replace("\n", " ").strip()
                ortho = (row[3] or "").replace("\n", " ").strip()
                en_gloss = (row[4] or "").replace("\n", " ").strip()
                es_gloss = (row[5] or "").replace("\n", " ").strip()
                if not phonemic:
                    continue

                ipa = normalize_parker_phonetic(phonemic)
                text_norm = strip_boundary_markers(ipa)
                if not text_norm:
                    continue

                # Partition into 3 balanced alphabetical doc_ids for leak-free splits
                first = text_norm[0]
                if first <= "f":
                    doc_id = "parker2010_exhaustive_a_f"
                elif first <= "n":
                    doc_id = "parker2010_exhaustive_g_n"
                else:
                    doc_id = "parker2010_exhaustive_o_z"

                records.append(
                    {
                        "id": f"CCC-PARKER2010-EXH-{num:04d}",
                        "source_id": source_id,
                        "doc_id": doc_id,
                        "line_num": num,
                        "variety": "pampa_hermosa",
                        "period": "2010",
                        "script_original": "ipa",
                        "text_original": ortho or phonemic,
                        "text_translit": ipa,
                        "text_norm": text_norm,
                        "morph_seg": "",
                        "gloss": en_gloss or es_gloss,
                        "gloss_status": "attested",
                        "boundary_gold_level": "unsegmented",
                        "translation_es": es_gloss,
                        "translation_en": en_gloss,
                        "cognateset_id": "",
                        "unit_type": "word" if " " not in text_norm else "phrase",
                        "confidence": "high",
                        "rules_version": "1.0.0",
                    }
                )
    return records


def _extract_paradigms_pdf(pdf_path: Path, source_id: str) -> list[dict[str, Any]]:
    import pymupdf

    doc = pymupdf.open(pdf_path)
    records: list[dict[str, Any]] = []
    current_mode: str | None = None
    row_counter = 0

    for pg in range(len(doc)):
        for tab in doc[pg].find_tables().tables:
            for row in tab.extract():
                if not row:
                    continue
                c0 = (row[0] or "").replace("\n", " ").strip()
                if c0 in _HEADER_TO_MODE:
                    current_mode = _HEADER_TO_MODE[c0]
                    continue
                if not c0 or c0 in _SKIP_HEADERS or current_mode is None:
                    continue

                expected_cols = 6 if current_mode in ("nouns_sg", "nouns_pl") else 5
                if len(row) != expected_cols:
                    continue

                n_forms = 4 if expected_cols == 6 else 3
                raw_forms = [(row[i] or "").replace("\n", " ").strip() for i in range(n_forms)]
                en_gloss = (row[n_forms] or "").replace("\n", " ").strip()
                es_gloss = (row[n_forms + 1] or "").replace("\n", " ").strip()
                if not en_gloss and not es_gloss:
                    continue

                norm_forms = [normalize_parker_phonetic(f) if f else "" for f in raw_forms]
                segmented = _segment_paradigm_row(current_mode, norm_forms, en_gloss or es_gloss)
                row_counter += 1

                for col_idx, ((role, mseg, gl), raw_f, norm_f) in enumerate(
                    zip(segmented, raw_forms, norm_forms, strict=True), start=1
                ):
                    if not raw_f or not norm_f or " " in norm_f:
                        continue
                    text_norm = strip_boundary_markers(norm_f)
                    if not text_norm:
                        continue
                    has_valid_seg = bool(mseg) and verify_surface_alignment(text_norm, mseg)
                    parsed = parse_morph_seg(mseg) if has_valid_seg else None

                    records.append(
                        {
                            "id": f"CCC-PARKER2010-PAR-{row_counter:04d}-{role}",
                            "source_id": source_id,
                            "doc_id": _paradigm_stem_doc_id(current_mode, en_gloss or es_gloss),
                            "line_num": row_counter * 10 + col_idx,
                            "variety": "pampa_hermosa",
                            "period": "2010",
                            "script_original": "ipa",
                            "text_original": raw_f,
                            "text_translit": norm_f,
                            "text_norm": text_norm,
                            "morph_seg": mseg if has_valid_seg else "",
                            "gloss": gl,
                            "gloss_status": "analysis" if has_valid_seg and "-" in mseg else "attested",
                            "boundary_gold_level": parsed.gold_level if parsed else "unsegmented",
                            "translation_es": f"[{role}] {es_gloss}",
                            "translation_en": f"[{role}] {en_gloss}",
                            "cognateset_id": "",
                            "unit_type": "word",
                            "confidence": "high",
                            "rules_version": "1.0.0",
                        }
                    )
    return records


def _paradigm_stem_doc_id(mode: str, gloss: str) -> str:
    """Assign a stem-grouped doc_id so all inflections of a lemma stay in one split."""
    family = "nouns" if "nouns" in mode else "verbs"
    # Strip leading role tag like '[1SG] ' and take the primary lexical gloss
    clean = re.sub(r"^\[[^\]]+\]\s*", "", gloss).split(",")[0].strip().casefold()
    bucket = int(hashlib.sha256(f"{family}:{clean}".encode("utf-8")).hexdigest()[:8], 16) % 4
    return f"parker2010_{family}_stem_b{bucket}"


class ParkerSILConnector:
    """Connector ingesting locally downloaded Parker (2010) SIL PDFs with JSON caching."""

    source_id: str = "parker_sil_local_pdfs"

    def __init__(self, pdf_dir: Path = DEFAULT_PDF_DIR, *, use_cache: bool = True) -> None:
        self.pdf_dir = pdf_dir
        self.use_cache = use_cache

    def load_units(self) -> list[ChamicuroUnit]:
        if not self.pdf_dir.exists():
            return []

        exh_pdf = self.pdf_dir / "52761_ChamicuroExhaustiveList.pdf"
        par_pdf = self.pdf_dir / "52760_ChamicuroParadigms.pdf"
        if not exh_pdf.exists() and not par_pdf.exists():
            return []

        cache_path = self.pdf_dir / "_parker_2010_parsed_cache.json"
        if self.use_cache and cache_path.exists():
            raw_records = json.loads(cache_path.read_text(encoding="utf-8"))
            for r in raw_records:
                if r.get("doc_id", "").startswith(("parker2010_nouns_", "parker2010_verbs_")) and "_stem_b" not in r["doc_id"]:
                    r["doc_id"] = _paradigm_stem_doc_id(
                        r["doc_id"], r.get("translation_en") or r.get("translation_es") or r["id"]
                    )
            return [ChamicuroUnit.model_validate(r) for r in raw_records]

        all_records: list[dict[str, Any]] = []
        if par_pdf.exists():
            all_records.extend(_extract_paradigms_pdf(par_pdf, self.source_id))
        if exh_pdf.exists():
            all_records.extend(_extract_exhaustive_list_pdf(exh_pdf, self.source_id))

        if self.use_cache and all_records:
            cache_path.write_text(
                json.dumps(all_records, ensure_ascii=False, indent=2), encoding="utf-8"
            )

        return [ChamicuroUnit.model_validate(r) for r in all_records]
