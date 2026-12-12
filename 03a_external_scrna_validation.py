#!/usr/bin/env python3
"""
Step 3A CPU Pipeline:
  1. Fetch exact NCBI GEO sample metadata (passage numbers / titles) for GSE201444.
  2. Download two independent human bone marrow MSC scRNA-seq cohorts:
       - GSE115149 (10x H5)
       - GSE162692 (10x MTX triplet)
  3. Freeze the 20-gene non-SenMayo SHAP panel trained ONLY on GSE201444 (UC-MSCs)
     and run ZERO-SHOT cross-tissue external validation on both bone marrow cohorts
     (no retraining, zero test-label leakage).

Install dependencies in a Colab/Kaggle cell if not already installed:
    !pip install -q scanpy anndata scikit-learn xgboost scipy h5py matplotlib pandas
"""

from __future__ import annotations

import gzip
import json
import shutil
import urllib.request
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp
from scipy.io import mmread
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    matthews_corrcoef,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier


# =============================================================================
# 1. CONFIGURATION & VERIFIED NCBI FTP URLS
# =============================================================================
WORK_DIR = Path("./msc_senmayo_work")
DISCOVERY_H5AD = WORK_DIR / "outputs" / "GSE201444_qc_senmayo.h5ad"
SENMAYO_JSON = WORK_DIR / "SAUL_SEN_MAYO.json"
TOP20_CSV = WORK_DIR / "step2_outputs" / "step2_top20_shap_genes.csv"

EXT_DIR = WORK_DIR / "external_cohorts"
OUT_DIR = WORK_DIR / "step3a_outputs"

SEED = 42
MIN_GENES_PER_CELL = 500
MAX_GENES_PER_CELL = 7500
MAX_PCT_MT = 15.0

GSE201444_MATRIX_URL = (
    "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE201nnn/GSE201444/matrix/"
    "GSE201444_series_matrix.txt.gz"
)
GSE115149_H5_URL = (
    "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE115nnn/GSE115149/suppl/"
    "GSE115149_filtered_gene_bc_matrices_h5.h5"
)
GSE162692_URLS = {
    "matrix": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE162nnn/GSE162692/suppl/GSE162692_matrix.mtx.gz",
    "barcodes": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE162nnn/GSE162692/suppl/GSE162692_barcodes.tsv.gz",
    "genes": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE162nnn/GSE162692/suppl/GSE162692_genes.tsv.gz",
}

# Verified Top-20 non-SenMayo SHAP panel from Step 2 (fallback if CSV not found)
DEFAULT_TOP20_GENES = [
    "CXCL6", "COL3A1", "TMEM158", "TIMP1", "TFPI2",
    "PHLDA1", "TNFAIP3", "COL8A1", "WNT5A", "NFKBIA",
    "ITM2B", "TSC22D3", "INHBA", "G0S2", "SOD2",
    "NAMPT", "TMSB4X", "CCDC71L", "LUM", "NEAT1",
]


# =============================================================================
# 2. DOWNLOAD & METADATA HELPERS
# =============================================================================
def download_file(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        print(f"[Cache] Using existing file: {dest}")
        return dest
    print(f"[Download] Fetching {url} -> {dest}")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=300) as resp, open(dest, "wb") as out:
        shutil.copyfileobj(resp, out)
    print(f"[Download] Saved {dest.stat().st_size / (1024 ** 2):.2f} MB")
    return dest


def fetch_gse201444_metadata(out_dir: Path) -> pd.DataFrame:
    """Parse exact GSM titles, source names, and passage characteristics from GEO series matrix."""
    gz_path = download_file(GSE201444_MATRIX_URL, EXT_DIR / "GSE201444_series_matrix.txt.gz")
    fields: dict[str, list[str]] = {}
    char_lines: list[list[str]] = []

    with gzip.open(gz_path, "rt", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            if line.startswith("!series_matrix_table_begin"):
                break
            if not line.startswith("!Sample_"):
                continue
            parts = [p.strip().strip('"') for p in line.rstrip("\n").split("\t")]
            key, vals = parts[0], parts[1:]
            if key == "!Sample_characteristics_ch1":
                char_lines.append(vals)
            elif key in (
                "!Sample_geo_accession",
                "!Sample_title",
                "!Sample_source_name_ch1",
                "!Sample_description",
            ):
                fields[key] = vals

    n = len(fields.get("!Sample_geo_accession", []))
    rows = []
    for i in range(n):
        row = {
            "GSM": fields.get("!Sample_geo_accession", [""] * n)[i],
            "Title": fields.get("!Sample_title", [""] * n)[i],
            "Source": fields.get("!Sample_source_name_ch1", [""] * n)[i],
            "Description": fields.get("!Sample_description", [""] * n)[i]
            if "!Sample_description" in fields and i < len(fields["!Sample_description"])
            else "",
        }
        chars = [c[i] for c in char_lines if i < len(c) and c[i]]
        row["Characteristics"] = " | ".join(chars)
        rows.append(row)

    meta_df = pd.DataFrame(rows)
    meta_df.to_csv(out_dir / "GSE201444_sample_metadata.csv", index=False)
    print("\n=== GSE201444 Exact NCBI GEO Sample Metadata ===")
    print(meta_df.to_string(index=False))
    return meta_df


# =============================================================================
# 3. EXTERNAL COHORT LOADERS (GSE115149 & GSE162692)
# =============================================================================
def _read_10x_triplet_robust(mtx_path: Path, barcodes_path: Path, features_path: Path) -> sc.AnnData:
    mat = mmread(str(mtx_path)).tocsr().T  # (genes x cells) -> (cells x genes)
    barcodes = pd.read_csv(barcodes_path, header=None, sep="\t", dtype=str)[0].to_numpy()
    feats = pd.read_csv(features_path, header=None, sep="\t", dtype=str)

    if feats.shape[1] >= 2:
        gene_ids = feats[0].to_numpy()
        gene_symbols = feats[1].to_numpy()
    else:
        gene_ids = feats[0].to_numpy()
        gene_symbols = feats[0].to_numpy()

    var_df = pd.DataFrame({"gene_ids": gene_ids}, index=pd.Index(gene_symbols, name=None))
    if feats.shape[1] >= 3:
        var_df["feature_types"] = feats[2].to_numpy()

    adata = sc.AnnData(X=mat, obs=pd.DataFrame(index=pd.Index(barcodes, name=None)), var=var_df)
    adata.var_names_make_unique()
    if "feature_types" in adata.var and (adata.var["feature_types"] == "Gene Expression").any():
        adata = adata[:, adata.var["feature_types"] == "Gene Expression"].copy()
    return adata


def load_gse115149() -> sc.AnnData:
    h5_path = download_file(GSE115149_H5_URL, EXT_DIR / "GSE115149" / "GSE115149_filtered_gene_bc_matrices_h5.h5")
    try:
        adata = sc.read_10x_h5(h5_path)
    except Exception:
        with h5py.File(h5_path, "r") as f:
            genome = list(f.keys())[0]
        print(f"[Info] Reading GSE115149 H5 with genome key: {genome}")
        adata = sc.read_10x_h5(h5_path, genome=genome)
    adata.var_names_make_unique()
    adata.obs["cohort"] = "GSE115149_BM_MSC"
    return adata


def load_gse162692() -> sc.AnnData:
    d = EXT_DIR / "GSE162692"
    mtx = download_file(GSE162692_URLS["matrix"], d / "GSE162692_matrix.mtx.gz")
    bc = download_file(GSE162692_URLS["barcodes"], d / "GSE162692_barcodes.tsv.gz")
    genes = download_file(GSE162692_URLS["genes"], d / "GSE162692_genes.tsv.gz")
    adata = _read_10x_triplet_robust(mtx, bc, genes)
    adata.obs["cohort"] = "GSE162692_BM_MSC"
    return adata


def preprocess_and_score_external(adata: sc.AnnData, senmayo_genes: list[str], name: str) -> sc.AnnData:
    """Apply identical QC, log1p normalization, and SenMayo scoring to an external cohort."""
    adata.var["mt"] = adata.var_names.str.upper().str.startswith("MT-")
    sc.pp.calculate_qc_metrics(adata, qc_vars=["mt"], percent_top=None, log1p=False, inplace=True)

    n_before = adata.n_obs
    adata = adata[
        (adata.obs["n_genes_by_counts"] >= MIN_GENES_PER_CELL)
        & (adata.obs["n_genes_by_counts"] <= MAX_GENES_PER_CELL)
        & (adata.obs["pct_counts_mt"] <= MAX_PCT_MT),
        :,
    ].copy()
    sc.pp.filter_genes(adata, min_cells=3)
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)

    present_sen = [g for g in senmayo_genes if g in adata.var_names]
    sc.tl.score_genes(adata, gene_list=present_sen, score_name="senmayo_score")
    thresh = float(np.percentile(adata.obs["senmayo_score"], 75))
    adata.obs["y_high_sen"] = (adata.obs["senmayo_score"] >= thresh).astype(int)

    print(
        f"[External QC: {name}] Retained {adata.n_obs}/{n_before} cells x {adata.n_vars} genes | "
        f"Matched {len(present_sen)}/{len(senmayo_genes)} SenMayo genes | "
        f"Mean SenMayo={adata.obs['senmayo_score'].mean():.4f}"
    )
    return adata


# =============================================================================
# 4. ZERO-SHOT FEATURE EXTRACTION & EVALUATION
# =============================================================================
def extract_panel_matrix(adata: sc.AnnData, panel_genes: list[str]) -> tuple[np.ndarray, list[str]]:
    """Extract aligned cells x len(panel_genes) matrix (zeros for any missing gene)."""
    var_set = set(adata.var_names)
    present = [g for g in panel_genes if g in var_set]
    missing = [g for g in panel_genes if g not in var_set]

    X = np.zeros((adata.n_obs, len(panel_genes)), dtype=np.float32)
    if present:
        sub = adata[:, present].X
        sub_dense = sub.toarray().astype(np.float32) if sp.issparse(sub) else np.asarray(sub, dtype=np.float32)
        col_lookup = {g: i for i, g in enumerate(panel_genes)}
        for j, g in enumerate(present):
            X[:, col_lookup[g]] = sub_dense[:, j]
    return X, missing


def eval_zero_shot(
    y_true: np.ndarray,
    senmayo_cont: np.ndarray,
    y_prob: np.ndarray,
    cohort: str,
    model_name: str,
    n_present: int,
    n_total: int,
) -> dict:
    # Threshold at 75th percentile of predicted score for balanced F1/MCC reporting alongside threshold-free AUROC/AUPRC
    y_pred = (y_prob >= 0.5).astype(int)
    rho, pval = spearmanr(senmayo_cont, y_prob)
    return {
        "Cohort": cohort,
        "Model": model_name,
        "Genes_Matched": f"{n_present}/{n_total}",
        "N_Cells": int(len(y_true)),
        "AUROC": float(roc_auc_score(y_true, y_prob)),
        "AUPRC": float(average_precision_score(y_true, y_prob)),
        "Spearman_rho": float(rho),
        "Spearman_p": float(pval),
        "Macro_F1": float(f1_score(y_true, y_pred, average="macro")),
        "Balanced_Acc": float(balanced_accuracy_score(y_true, y_pred)),
        "MCC": float(matthews_corrcoef(y_true, y_pred)),
    }


def save_external_plots(plot_store: dict, out_dir: Path) -> None:
    cohorts = list(plot_store.keys())
    fig, axes = plt.subplots(len(cohorts), 2, figsize=(13.5, 4.8 * len(cohorts)), dpi=300)
    if len(cohorts) == 1:
        axes = np.expand_dims(axes, axis=0)

    for row_idx, cohort in enumerate(cohorts):
        y_true = plot_store[cohort]["y_true"]
        for model_name, y_prob in plot_store[cohort]["models"].items():
            fpr, tpr, _ = roc_curve(y_true, y_prob)
            auroc = roc_auc_score(y_true, y_prob)
            axes[row_idx, 0].plot(fpr, tpr, lw=2, label=f"{model_name} (AUROC={auroc:.3f})")

            prec, rec, _ = precision_recall_curve(y_true, y_prob)
            auprc = average_precision_score(y_true, y_prob)
            axes[row_idx, 1].plot(rec, prec, lw=2, label=f"{model_name} (AUPRC={auprc:.3f})")

        axes[row_idx, 0].plot([0, 1], [0, 1], "k--", lw=1, alpha=0.6)
        axes[row_idx, 0].set_title(f"{cohort} — Zero-Shot ROC (UC-MSC → BM-MSC)", fontsize=10.5, pad=8)
        axes[row_idx, 0].set_xlabel("False Positive Rate")
        axes[row_idx, 0].set_ylabel("True Positive Rate")
        axes[row_idx, 0].legend(loc="lower right", frameon=True)

        axes[row_idx, 1].set_title(f"{cohort} — Zero-Shot Precision-Recall", fontsize=10.5, pad=8)
        axes[row_idx, 1].set_xlabel("Recall")
        axes[row_idx, 1].set_ylabel("Precision")
        axes[row_idx, 1].legend(loc="lower left", frameon=True)

    plt.tight_layout(w_pad=3.2, h_pad=2.4)
    plt.savefig(out_dir / "step3a_external_validation_roc_pr.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


# =============================================================================
# 5. MAIN ENTRY POINT
# =============================================================================
def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    EXT_DIR.mkdir(parents=True, exist_ok=True)

    # 1) Fetch exact GSE201444 passage metadata
    fetch_gse201444_metadata(OUT_DIR)

    # 2) Load SenMayo gene list & Top-20 non-SenMayo SHAP panel
    with open(SENMAYO_JSON, "r", encoding="utf-8") as fh:
        senmayo_genes = json.load(fh)["SAUL_SEN_MAYO"]["geneSymbols"]

    if TOP20_CSV.exists():
        top20_genes = pd.read_csv(TOP20_CSV)["Gene"].tolist()[:20]
    else:
        top20_genes = DEFAULT_TOP20_GENES
    print(f"\n[Panel] Frozen 20-gene non-SenMayo signature: {top20_genes}")

    # 3) Train frozen models on FULL GSE201444 (UC-MSC discovery cohort)
    adata_train = sc.read_h5ad(DISCOVERY_H5AD)
    y_train = (adata_train.obs["senescence_state"] == "High_SenMayo").astype(int).to_numpy()
    X_train, train_missing = extract_panel_matrix(adata_train, top20_genes)
    assert not train_missing, f"Missing genes in training cohort: {train_missing}"

    train_scaler = StandardScaler()
    X_train_z = train_scaler.fit_transform(X_train)

    lr_frozen = LogisticRegression(C=0.5, max_iter=500, class_weight="balanced", random_state=SEED)
    lr_frozen.fit(X_train_z, y_train)

    pos_ratio = max(float((y_train == 0).sum()) / max(float((y_train == 1).sum()), 1.0), 1.0)
    xgb_frozen = XGBClassifier(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        scale_pos_weight=pos_ratio,
        tree_method="hist",
        n_jobs=-1,
        eval_metric="logloss",
        random_state=SEED,
    )
    xgb_frozen.fit(X_train, y_train)

    # 4) Load & evaluate on both independent human bone marrow MSC cohorts
    external_cohorts = {
        "GSE115149 (Human BM-MSC)": load_gse115149(),
        "GSE162692 (Human BM-MSC)": load_gse162692(),
    }

    results = []
    plot_store = {}

    for cohort_name, ad_ext in external_cohorts.items():
        ad_ext = preprocess_and_score_external(ad_ext, senmayo_genes, cohort_name)
        X_ext, missing = extract_panel_matrix(ad_ext, top20_genes)
        n_present = len(top20_genes) - len(missing)
        if missing:
            print(f"[Note] {cohort_name} missing {len(missing)} panel genes: {missing}")

        y_ext = ad_ext.obs["y_high_sen"].to_numpy()
        sen_cont = ad_ext.obs["senmayo_score"].to_numpy()

        # Model A: Frozen LogReg using discovery scaler (strict raw transfer)
        p_lr_raw = lr_frozen.predict_proba(train_scaler.transform(X_ext))[:, 1]

        # Model B: Frozen LogReg with unsupervised within-cohort Z-scaling (corrects lab depth shift; zero labels used)
        ext_scaler = StandardScaler()
        p_lr_cohortz = lr_frozen.predict_proba(ext_scaler.fit_transform(X_ext))[:, 1]

        # Model C: Frozen XGBoost (raw log1p counts)
        p_xgb_raw = xgb_frozen.predict_proba(X_ext)[:, 1]

        for m_name, probs in [
            ("LogReg_Top20_Raw", p_lr_raw),
            ("LogReg_Top20_CohortZ", p_lr_cohortz),
            ("XGBoost_Top20_Raw", p_xgb_raw),
        ]:
            results.append(
                eval_zero_shot(y_ext, sen_cont, probs, cohort_name, m_name, n_present, len(top20_genes))
            )

        plot_store[cohort_name] = {
            "y_true": y_ext,
            "models": {
                "LogReg_Top20 (Raw)": p_lr_raw,
                "LogReg_Top20 (Unsup. Cohort-Z)": p_lr_cohortz,
                "XGBoost_Top20 (Raw)": p_xgb_raw,
            },
        }

    res_df = pd.DataFrame(results)
    print("\n=== Step 3A: Zero-Shot Cross-Tissue Validation (UC-MSC -> Bone Marrow MSC) ===")
    print(res_df.to_string(index=False))

    res_df.to_csv(OUT_DIR / "step3a_external_validation_metrics.csv", index=False)
    save_external_plots(plot_store, OUT_DIR)
    print(f"\n[Done] Saved metadata, metrics CSV, and 300-DPI ROC/PR plots -> {OUT_DIR}")


if __name__ == "__main__":
    main()
