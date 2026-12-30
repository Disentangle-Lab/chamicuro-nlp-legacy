# Primary Sources for Chamicuro (`ccc` / `cham1318`)

## 1. Open-Access CLDF Datasets (Downloaded Automatically)

The pipeline ingests verified open-access Cross-Linguistic Data Format (CLDF) datasets into `data/raw/open_sources/`:

- **Walker & Ribeiro (2011) Arawakan Comparative Dataset (`lexibank/walkerarawakan`, CC BY 4.0):**
  - 99 core vocabulary concepts for Chamicuro (`cham1318`) with cognate set IDs and comparative forms across Arawakan sister languages (including Purus-Chamicuro relatives Yine/Piro, Apurinã, and Iñapari).
- **Grambank (`grambank/grambank`, CC BY 4.0):**
  - Morphosyntactic typological profile for Chamicuro (`cham1318`), sourced directly from Parker (1987, 1991, 1994).
- **SAILS (`cldf-datasets/sails`, CC BY 4.0):**
  - South American Indigenous Language Structures morphosyntactic features for Chamicuro (`ccc`).

## 2. SIL International / Steve Parker Primary PDFs (Optional Local Ingestion)

SIL International hosts Stephen G. Parker's foundational Chamicuro documentation behind a browser-verification gate (Cloudflare). Download any of these open-access PDFs in your browser and place them in `data/raw/pdfs/` to expand the lexicon to 1,000+ entries and extract full morphophonemic paradigms and narrative texts:

| Target Local Filename | Title | Author & Year | SIL Archive URL |
|---|---|---|---|
| `parker_2010_exhaustive_list.pdf` | *Chamicuro data: exhaustive list (Datos del chamicuro: lista exhaustiva)* (LCDD 12) | Steve Parker (2010) | https://www.sil.org/resources/archives/9292 |
| `parker_2010_morphophonemic_paradigms.pdf` | *Chamicuro data: morphophonemic paradigms (Datos del chamicuro: paradigmas morfofonémicos)* (LCDD 11) | Steve Parker (2010) | https://www.sil.org/resources/archives/9294 |
| `parker_1991_fonologia_slp30.pdf` | *Estudios sobre la fonología del chamicuro* (Serie Lingüística Peruana 30) | Stephen G. Parker (1991) | https://www.sil.org/resources/archives/35442 |
| `parker_1987_vocabulario_textos_ccp21.pdf` | *Kana acha'taka ijnachale kana chamekolo (Vocabulario y textos chamicuro)* (CCP 21) | S. Parker, G. Orbe & A. Patow (1987) | https://www.sil.org/resources/archives/30281 |

Once placed in `data/raw/pdfs/`, run:

```bash
python -m src.extract.parse_parker_sil --pdf-dir data/raw/pdfs --output-dir data/interim
python -m src.dataset.assemble_chamicuro_corpus build
```
