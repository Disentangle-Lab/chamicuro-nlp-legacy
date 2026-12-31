---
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

- **Exported redistributable units:** 111
- **License-blocked units excluded:** 2322
- **Code license:** Apache License 2.0
- **Data license:** CC BY 4.0 (per `config/sources_catalog.json`)
