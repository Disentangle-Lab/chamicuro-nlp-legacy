# Chamicuro NLP Legacy (`ccc` / `cham1318`) — v0.1.0

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)

Reproducible computational linguistics pipeline for **Chamicuro / Chamekolo** (ISO 639-3: `ccc`, Glottocode: `cham1318`), a dormant Southern Maipuran (Arawakan) language historically spoken in Pampa Hermosa (Loreto, Peru), following Disentangle Lab's `ainu-nlp-legacy` and `cholon-nlp-legacy` architecture.

## Core Design Principles

1. **Five Immutable Linguistic Layers:** `text_original` → `text_translit` (IPA) → `text_norm` → `morph_seg` → `gloss`. `text_original` is never overwritten.
2. **Versioned NFC Orthography Rules:** Multi-source normalizer ([`src/normalize/orthography.py`](src/normalize/orthography.py)) mapping SIL practical orthography (Parker 1987/1994), phonemic IPA (Parker 1991/2010; Walker & Ribeiro 2011), and Tessmann (1930) via [`config/orthography_rules.v1.json`](config/orthography_rules.v1.json).
3. **Typed Clitic & Affix Boundary Preservation ([`src/normalize/morphology.py`](src/normalize/morphology.py)):** Preserves both `=` (clitic boundaries, notably Chamicuro's tense-marked definite articles `=na` non-past and `=ka` past; Parker 1999) and `-` (affixes: pan-Arawakan person prefixes `u-/w-`, `pi-/pj-/p-`, `i-/j-`, `a-`, plural suffixes `-si`/`-kana`, absolutive `-tʃi`).
4. **Stem- & Document-Isolated Splits:** Deduplicates within `(variety, doc_id, unit_type, text_norm)` and groups all inflections of each lexical stem into the same `doc_id` — zero line-level or stem-level leakage.
5. **License-Gated CLDF + Parquet Publication:** Separates `text_license` from `annotation_license` in [`config/sources_catalog.json`](config/sources_catalog.json) and [`docs/DATASHEET.md`](docs/DATASHEET.md). Unverified or fair-use-only local corpora (Parker 2010 SIL LCDD PDFs) are blocked by `LicenseGate` from public CLDF/Parquet exports (`111` CC-BY-4.0 units exported; `2,322` local research units gated).
6. **Morphological Tokenization Probe ([`src/evaluation/tokenization_probe.py`](src/evaluation/tokenization_probe.py)):** Fertility, tokens/character, MBA (overall + separate `=` clitic and `-` affix recall), matched-$k$ random-cut baseline, Spearman $\rho$, stem-held-out BPE sweep ($V \in \{64, 128, 256, 512\}$), and 95% bootstrap CIs (`n_boot = 2000`, `seed = 42`).

---

## Tokenization Probe Results (`v0.1.0`)

Evaluated on **`1,372` audited unique NFC Chamicuro words** (`903` polymorphemic, `469` monomorphemic, `1,076` gold affix boundaries + `2` clitic boundaries) from the local scholarly corpus (`seed_verified_grammar` + `walker_arawakan_2011` + `parker_sil_local_pdfs`). Statistical BPE models are trained strictly on `974` train words and evaluated on **`398` held-out unseen-stem words** (`0` stem/doc overlap).

### Zero-Shot LLM Tokenizers (`n = 1,372` locked words)

| Tokenizer | Fertility (95% Boot CI) | Tok/Char | MBA-P | MBA-R | **MBA-F1** | Affix Recall | Random-$k$ F1 | **$\Delta$ F1 vs. Chance** | Spearman $\rho$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `o200k_base` | `5.84` `[5.70, 5.98]` | `0.575` | `0.043` | `0.264` | **`0.0739`** | `0.264` | `0.1349` | **`-0.0610`** | `0.0421` |
| `cl100k_base` | `6.21` `[6.07, 6.36]` | `0.610` | `0.045` | `0.295` | **`0.0773`** | `0.294` | `0.1476` | **`-0.0703`** | `0.0689` |
| `xlm-roberta-base` | `4.57` `[4.48, 4.66]` | `0.457` | `0.086` | `0.392` | **`0.1411`** | `0.391` | `0.1398` | **`+0.0013`** | `0.1069` |
| `google/mt5-base` | `4.39` `[4.30, 4.48]` | `0.440` | `0.037` | `0.159` | **`0.0597`** | `0.158` | `0.1392` | **`-0.0796`** | `0.1310` |
| `Llamacha/pos_quechua` | `5.74` `[5.62, 5.87]` | `0.570` | `0.051` | `0.305` | **`0.0867`** | `0.306` | `0.1392` | **`-0.0525`** | `0.0881` |
| `char_full` *(ref)* | `10.15` `[9.97, 10.33]` | `1.000` | `0.086` | `1.000` | **`0.1582`** | `1.000` | `0.1582` | `0.0000` | `0.0976` |

### Stem-Held-Out In-Language BPE Sweep (`train = 974`, `test = 398` unseen stems)

| Tokenizer | Fertility (95% Boot CI) | Tok/Char | MBA-P | MBA-R | **MBA-F1** | Affix Recall | Random-$k$ F1 | **$\Delta$ F1 vs. Chance** | Spearman $\rho$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `bpe_64_heldout` | `5.25` `[5.13, 5.38]` | `0.569` | `0.180` | `0.871` | **`0.2989`** | `0.871` | `0.1774` | **`+0.1215`** | `0.2164` |
| `bpe_128_heldout` | `4.56` `[4.45, 4.67]` | `0.497` | `0.191` | `0.774` | **`0.3069`** | `0.774` | `0.1971` | **`+0.1099`** | `0.2355` |
| `bpe_256_heldout` | `4.15` `[4.05, 4.25]` | `0.457` | `0.198` | `0.709` | **`0.3096`** | `0.709` | `0.1810` | **`+0.1286`** | `0.2789` |
| `bpe_512_heldout` | `3.92` `[3.81, 4.03]` | `0.433` | `0.192` | `0.637` | **`0.2950`** | `0.637` | `0.1561` | **`+0.1389`** | `0.2505` |

### Stratified Prefix vs. Suffix Asymmetry (`n = 903` polymorphemic words: `773` prefix vs. `301` suffix boundaries)

| Tokenizer | MBA-F1 (Poly) | **Prefix Recall** | **Suffix Recall** | Verbs (`n=645`): Pref. / Suf. |
|---|---:|---:|---:|---:|
| `o200k_base` | `0.1032` | **`17.98%`** | `47.51%` | `19.8%` / `61.0%` |
| `cl100k_base` | `0.1086` | **`20.96%`** | `50.50%` | `23.5%` / `62.0%` |
| `xlm-roberta-base` | `0.1915` | **`29.88%`** | `63.12%` | `29.4%` / `76.5%` |
| `google/mt5-base` | `0.0806` | **`11.25%`** | `27.57%` | **`8.7%`** / `40.1%` |
| `Llamacha/pos_quechua` | `0.1197` | **`19.30%`** *(verbs)* | `63.10%` *(verbs)* | `19.3%` / `63.1%` |

- **Monomorphemic over-segmentation (`n = 469`):** `98.5%–99.6%` of indivisible Chamicuro roots are split into `4.17–6.06` subwords.
- **Paired bootstrap significance (`n_boot = 2000`, 95% CI):** `xlm-roberta-base` significantly outperforms `Llamacha/pos_quechua` ($\Delta F1 = +0.0718$, `[+0.0573, +0.0872]`) and `o200k_base` ($\Delta F1 = +0.0883$, `[+0.0738, +0.1034]`).

### Comparative Arawakan Cognate Analysis (`59` languages, Walker & Ribeiro 2011)

| Rank | Arawakan Relative (`Glottocode`) | Shared Cognates (`/68`) | Overlap | Jaccard | Mean Norm. Levenshtein |
|---:|---|---:|---:|---:|---:|
| **1** | **Yanesha' / Amuesha** (`yane1238`, `ame`) | **`47`** | **`69.12%`** | **`0.5222`** | `0.8455` |
| 2 | Avane (`bani1254`, `bvv`) | `36` | `52.94%` | `0.3564` | `0.8444` |
| 3 | Warekena Velha (`ware1255`) | `34` | `50.00%` | `0.3301` | `0.8074` |
| 4 | Yavitero (`yavi1244`, `yvt`) | `34` | `50.00%` | `0.3333` | `0.8157` |
| — | Baure (`baur1253`) / Yine (`yine1238`) | `29` | `42.65%` | `0.271` / `0.269` | `0.818` / `0.827` |

- Quantitatively reproduces Payne (1991): **Yanesha'** is Chamicuro's closest Arawakan relative (`+11` cognates ahead of #2).
- Core phonotactic signature (`n = 99`): **`26.26%`** glottal stop `/ʔ/`, **`30.30%`** glottal fricative `/h/`, **`28.28%`** palatals `/ʃ, tʃ, ɲ, ʎ/`.

---

## Quickstart

```bash
python -m src.database.build_db
python -m src.evaluation.splits_and_stats
python -m src.dataset.build_cldf
python -m src.dataset.build_parquet
python -m src.evaluation.tokenization_probe --include-llm-tokenizers
pytest
```

For local scholarly evaluation including locally downloaded Parker (2010) SIL PDFs in `data/raw/pdfs/`:

```bash
python -m src.evaluation.splits_and_stats --include-local-research
python -m src.evaluation.tokenization_probe --include-local-research --include-llm-tokenizers
```

## Primary Sources & Speaker Attribution

- **Chamicuro Speakers:** Gregorio Orbe Caro (*Lekoli Orwe Karo*) & Alfonso Patow Chota (Pampa Hermosa, Loreto, Peru).
- **Parker, Steve (2010):** *Chamicuro data: morphophonemic paradigms* (SIL LCDD 11) & *Chamicuro data: exhaustive list* (SIL LCDD 12).
- **Parker, Steve (1999):** *On the behavior of definite articles in Chamicuro*, *Language* 75(3): 552–562.
- **Walker, Robert S. & Lincoln A. Ribeiro (2011):** *Bayesian phylogeography of the Arawak expansion in lowland South America*, *Proc. R. Soc. B* (`lexibank/walkerarawakan`, CC BY 4.0).

## License

- **Code, pipeline, normalizer, and Disentangle Lab annotations:** **Apache License 2.0** ([`LICENSE`](LICENSE)).
- **Primary corpus texts & external annotations:** Tracked per-source in [`config/sources_catalog.json`](config/sources_catalog.json) and [`docs/DATASHEET.md`](docs/DATASHEET.md).
