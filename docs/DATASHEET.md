# Datasheet: Chamicuro NLP Legacy (`ccc` / `cham1318`)

## 1. Motivation
**Chamicuro** (`ccc` / `cham1318`) is a dormant Southern Maipuran (Arawakan) language historically spoken in Pampa Hermosa (Lagunas, Alto Amazonas, Loreto, Peru). This dataset provides a reproducible, license-gated, 5-layer computational linguistics database, CLDF + Parquet exports, and a morphological tokenization probe aligned with Disentangle Lab's cross-linguistic pipeline (`cholon-nlp-legacy`, `ainu-nlp-legacy`).

## 2. Composition & Five Immutable Linguistic Layers
Every unit in `data/database/chamicuro_units.csv` (and SQLite `chamicuro_corpus.sqlite`) preserves five immutable layers:
1. `text_original`: Untouched attested form from the primary source.
2. `text_translit`: Deterministic phonemic IPA transliteration (Unicode NFC).
3. `text_norm`: Versioned normalized surface form (Unicode NFC, `=` and `-` stripped).
4. `morph_seg`: Typed morphological segmentation preserving `=` (clitic boundaries, e.g. tense-marked definite articles `=na`/`=ka`) and `-` (affix boundaries, e.g. `u-`, `p-`, `-is`).
5. `gloss`: Leipzig-style interlinear gloss.

## 3. Licensing & Redistribution Gate
- **Code & pipeline:** Apache License 2.0 (`LICENSE`).
- **Primary sources:** Tracked individually in `config/sources_catalog.json` with separate `text_license` and `annotation_license` fields.
- **LicenseGate:** Public CLDF and Parquet builders export ONLY sources with `license_verified=true` and `redistribution_allowed=true`. Local SIL PDFs (`parker_sil_local_pdfs`) remain gated (`redistribution_allowed=false`) by default.

## 4. Splits & Leakage Prevention
- Deduplication runs strictly within `(variety, doc_id, unit_type, text_norm)`.
- Train/test splits are computed strictly at the `doc_id` level per `variety` (`data/processed/splits/doc_splits_by_variety.json`), guaranteeing zero document overlap in statistical BPE training/evaluation.
