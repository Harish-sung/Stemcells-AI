# Non-SenMayo 20-Gene MSC Senescence-Stress Signature

Reproducible Python pipeline for **A Leakage-Free 20-Gene Non-SenMayo Transcriptomic Signature Captures Senescence-Associated Inflammatory and Extracellular Matrix Stress Across Single-Cell and Bulk Human Mesenchymal Stem Cells**.

- **Author:** Harish M ([ORCID: 0009-0007-8088-8052](https://orcid.org/0009-0007-8088-8052))
- **Contact:** harish20thc@gmail.com

## Overview
All 124 human `SAUL_SEN_MAYO` (MSigDB M45803) genes are excluded prior to feature selection to guarantee zero target leakage. A frozen 20-gene non-SenMayo panel derived on human UC-MSCs (`GSE201444`, 32,487 cells) via 4-fold Leave-One-Sample-Out CV and TreeSHAP is validated zero-shot across:
- **External scRNA-seq (Human BM-MSCs):** `GSE115149` (3,681 cells; AUROC 0.9037) and `GSE162692` (13,869 cells; AUROC 0.9583 raw / Macro-F1 0.9362 with unsupervised cohort Z-scaling).
- **External Bulk RNA-seq (55 samples):** `GSE146247` (SIRT7-KO vs WT; AUROC 1.0000), `GSE139073` (P4 STIM vs REST; AUROC 1.0000, Cohen's d = 5.156, p = 5.36e-08), and `GSE178514` (paired donor passaging P4/P6/P12).


## Quickstart (CPU Only — No GPU Required)
```bash
pip install -r requirements.txt
python scripts/01_discovery_qc_senmayo.py
python scripts/02_loso_cv_models_shap.py
python scripts/03a_external_scrna_validation.py
python scripts/03b_external_bulk_validation.py
python scripts/04_enrichment_and_stats.py
```
All raw datasets are fetched automatically from public NCBI GEO FTP servers; no large raw data files are stored in this repository.
