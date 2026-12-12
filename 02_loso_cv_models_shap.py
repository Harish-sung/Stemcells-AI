#!/usr/bin/env python3
"""
Step 2 CPU-Optimized Modeling & SHAP Gene Discovery Pipeline (GSE201444)
Loads `GSE201444_qc_senmayo.h5ad` from Step 1, prevents circularity by
excluding SAUL_SEN_MAYO genes from input features, runs Leave-One-Sample-Out
(LOSO) cross-validation on CPU for:
  1. L2 Logistic Regression (linear baseline)
  2. XGBoost (gradient-boosted trees, n_jobs=-1)
  3. Compact PyTorch MLP (2 hidden layers, BatchNorm + Dropout, CPU)
Then extracts the Top 20 non-SenMayo SHAP genes and benchmarks a 20-gene
compact qPCR-ready panel under the exact same LOSO split.

Install dependencies in a Colab/Kaggle cell before running:
    !pip install -q scanpy anndata scikit-learn xgboost shap torch matplotlib pandas
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp
import shap
import torch
import torch.nn as nn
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
from sklearn.model_selection import LeaveOneGroupOut, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset
from xgboost import XGBClassifier


# =============================================================================
# 1. CONFIGURATION
# =============================================================================
WORK_DIR = Path("./msc_senmayo_work")
INPUT_H5AD = WORK_DIR / "outputs" / "GSE201444_qc_senmayo.h5ad"
SENMAYO_JSON = WORK_DIR / "SAUL_SEN_MAYO.json"
OUT_DIR = WORK_DIR / "step2_outputs"

SEED = 42
TOP_N_HVGS = 2000
TOP_K_SHAP_GENES = 20
EXCLUDE_SENMAYO_FROM_FEATURES = True  # Critical: prevents label circularity

# PyTorch CPU settings
MLP_EPOCHS = 25
MLP_BATCH_SIZE = 256
MLP_LR = 1e-3
MLP_WEIGHT_DECAY = 1e-4

# Fallback core SenMayo genes if SAUL_SEN_MAYO.json is absent
FALLBACK_SENMAYO_CORE = [
    "CDKN1A", "CDKN2A", "TP53", "IL6", "IL1B", "CXCL8", "CCL2", "MMP1",
    "MMP3", "SERPINE1", "IGFBP3", "IGFBP4", "IGFBP5", "IGFBP7", "GDF15",
    "SPP1", "ICAM1", "TNFRSF1A", "TGFB1", "VEGFA", "TIMP1", "TIMP2",
    "CTSB", "CTSD", "CSF1", "CXCL1", "CXCL2", "IL1A", "EDN1", "PLAUR",
]


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(4)


# =============================================================================
# 2. FEATURE & TARGET PREPARATION (ZERO CIRCULARITY)
# =============================================================================
def load_senmayo_exclusion_set() -> set[str]:
    if SENMAYO_JSON.exists():
        with open(SENMAYO_JSON, "r", encoding="utf-8") as fh:
            payload = json.load(fh)
        genes = set(payload["SAUL_SEN_MAYO"]["geneSymbols"])
        print(f"[Leakage Guard] Loaded {len(genes)} SAUL_SEN_MAYO genes to exclude from X.")
        return genes
    print("[Leakage Guard] SAUL_SEN_MAYO.json not found; using fallback core exclusion list.")
    return set(FALLBACK_SENMAYO_CORE)


def prepare_dataset(adata: sc.AnnData) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """
    Build dense float32 feature matrix X (top HVGs excluding SenMayo genes),
    binary target y (1 = High_SenMayo, 0 = Low_SenMayo), and sample group IDs.
    """
    if "senescence_state" not in adata.obs or "sample" not in adata.obs:
        raise ValueError("Input .h5ad must contain 'senescence_state' and 'sample' in .obs.")

    y = (adata.obs["senescence_state"] == "High_SenMayo").astype(int).to_numpy()
    groups = adata.obs["sample"].astype(str).to_numpy()

    senmayo_exclude = load_senmayo_exclusion_set() if EXCLUDE_SENMAYO_FROM_FEATURES else set()

    # Select top highly variable genes excluding SenMayo genes
    if "highly_variable" in adata.var and "dispersions_norm" in adata.var:
        var_df = adata.var.copy()
        var_df = var_df[~var_df.index.isin(senmayo_exclude)]
        var_df = var_df.sort_values("dispersions_norm", ascending=False)
        selected_genes = var_df.index[:TOP_N_HVGS].tolist()
    else:
        candidate_genes = [g for g in adata.var_names if g not in senmayo_exclude]
        selected_genes = candidate_genes[:TOP_N_HVGS]

    X_sub = adata[:, selected_genes].X
    X = X_sub.toarray().astype(np.float32) if sp.issparse(X_sub) else np.asarray(X_sub, dtype=np.float32)

    print(
        f"[Data] X shape: {X.shape} | Positive (High_SenMayo): {y.sum()}/{len(y)} "
        f"({100.0 * y.mean():.1f}%) | Samples: {np.unique(groups).tolist()}"
    )
    return X, y, groups, selected_genes


def build_cv_splits(
    X: np.ndarray, y: np.ndarray, groups: np.ndarray
) -> tuple[str, list[tuple[str, np.ndarray, np.ndarray]]]:
    """
    Use Leave-One-Sample-Out (LOSO) whenever >= 2 samples exist and each test
    sample contains both classes; otherwise fall back to 5-fold StratifiedKFold.
    """
    unique_samples = np.unique(groups)
    if len(unique_samples) >= 2:
        logo = LeaveOneGroupOut()
        loso_splits = []
        valid_loso = True
        for tr_idx, te_idx in logo.split(X, y, groups):
            if len(np.unique(y[te_idx])) < 2 or len(np.unique(y[tr_idx])) < 2:
                valid_loso = False
                break
            held_out = str(groups[te_idx[0]])
            loso_splits.append((held_out, tr_idx, te_idx))
        if valid_loso:
            print(f"[CV] Using Leave-One-Sample-Out ({len(loso_splits)} folds).")
            return "LOSO", loso_splits
        print("[Warn] At least one sample has only a single class; falling back to 5-fold StratifiedKFold.")

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    splits = [(f"Fold_{i + 1}", tr, te) for i, (tr, te) in enumerate(skf.split(X, y))]
    print("[CV] Using 5-fold StratifiedKFold.")
    return "Stratified5Fold", splits


# =============================================================================
# 3. MODELS (CPU-OPTIMIZED)
# =============================================================================
class CompactMLP(nn.Module):
    def __init__(self, in_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 256),
            nn.BatchNorm1d(256),
            nn.SiLU(),
            nn.Dropout(0.30),
            nn.Linear(256, 64),
            nn.BatchNorm1d(64),
            nn.SiLU(),
            nn.Dropout(0.20),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def train_predict_mlp_cpu(
    X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray
) -> np.ndarray:
    set_seed(SEED)
    device = torch.device("cpu")

    pos = max(float(y_train.sum()), 1.0)
    neg = max(float(len(y_train) - pos), 1.0)
    pos_weight = torch.tensor([neg / pos], dtype=torch.float32, device=device)

    ds = TensorDataset(
        torch.from_numpy(X_train.astype(np.float32)),
        torch.from_numpy(y_train.astype(np.float32)),
    )
    loader = DataLoader(ds, batch_size=MLP_BATCH_SIZE, shuffle=True, drop_last=False)

    model = CompactMLP(X_train.shape[1]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=MLP_LR, weight_decay=MLP_WEIGHT_DECAY)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    model.train()
    for _ in range(MLP_EPOCHS):
        for xb, yb in loader:
            if xb.shape[0] < 2:
                continue  # BatchNorm1d requires batch size >= 2
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()

    model.eval()
    with torch.no_grad():
        logits = model(torch.from_numpy(X_test.astype(np.float32)))
        probs = torch.sigmoid(logits).numpy()
    return probs


def evaluate_predictions(y_true: np.ndarray, y_prob: np.ndarray, thresh: float = 0.5) -> dict[str, float]:
    y_pred = (y_prob >= thresh).astype(int)
    return {
        "AUROC": float(roc_auc_score(y_true, y_prob)),
        "AUPRC": float(average_precision_score(y_true, y_prob)),
        "Macro_F1": float(f1_score(y_true, y_pred, average="macro")),
        "Balanced_Acc": float(balanced_accuracy_score(y_true, y_pred)),
        "MCC": float(matthews_corrcoef(y_true, y_pred)),
    }


# =============================================================================
# 4. BENCHMARK RUNNER + SHAP TOP-20 EXTRACTION
# =============================================================================
def run_benchmark(
    X: np.ndarray,
    y: np.ndarray,
    splits: list[tuple[str, np.ndarray, np.ndarray]],
    gene_names: list[str],
) -> tuple[pd.DataFrame, dict[str, np.ndarray], pd.DataFrame]:
    """Run LogReg, XGBoost, and PyTorch MLP across all folds and compute OOF SHAP."""
    records: list[dict] = []
    oof_probs: dict[str, np.ndarray] = {
        "LogisticRegression": np.zeros(len(y), dtype=np.float64),
        "XGBoost": np.zeros(len(y), dtype=np.float64),
        "PyTorch_MLP": np.zeros(len(y), dtype=np.float64),
    }
    oof_shap_abs = np.zeros(X.shape[1], dtype=np.float64)
    shap_cell_count = 0

    for fold_name, tr_idx, te_idx in splits:
        print(f"\n--- Fold: {fold_name} (train={len(tr_idx)}, test={len(te_idx)}) ---")
        X_tr, y_tr = X[tr_idx], y[tr_idx]
        X_te, y_te = X[te_idx], y[te_idx]

        # Fit scaler strictly inside training fold (zero test leakage)
        scaler = StandardScaler()
        X_tr_scaled = scaler.fit_transform(X_tr)
        X_te_scaled = scaler.transform(X_te)

        # 1) Logistic Regression
        lr = LogisticRegression(
            C=0.5, max_iter=500, class_weight="balanced", random_state=SEED, n_jobs=-1
        )
        lr.fit(X_tr_scaled, y_tr)
        p_lr = lr.predict_proba(X_te_scaled)[:, 1]
        oof_probs["LogisticRegression"][te_idx] = p_lr
        records.append({"Model": "LogisticRegression", "Fold": fold_name, **evaluate_predictions(y_te, p_lr)})

        # 2) XGBoost (CPU histogram mode, fast & exact TreeSHAP compatible)
        pos_ratio = max(float((y_tr == 0).sum()) / max(float((y_tr == 1).sum()), 1.0), 1.0)
        xgb = XGBClassifier(
            n_estimators=250,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.5,
            scale_pos_weight=pos_ratio,
            tree_method="hist",
            n_jobs=-1,
            eval_metric="logloss",
            random_state=SEED,
        )
        xgb.fit(X_tr, y_tr)
        p_xgb = xgb.predict_proba(X_te)[:, 1]
        oof_probs["XGBoost"][te_idx] = p_xgb
        records.append({"Model": "XGBoost", "Fold": fold_name, **evaluate_predictions(y_te, p_xgb)})

        # Exact TreeSHAP on held-out test fold (subsample max 1500 cells/fold for CPU speed)
        rng = np.random.default_rng(SEED)
        shap_idx = (
            rng.choice(len(X_te), size=1500, replace=False) if len(X_te) > 1500 else np.arange(len(X_te))
        )
        explainer = shap.TreeExplainer(xgb)
        shap_vals = explainer.shap_values(X_te[shap_idx])
        if isinstance(shap_vals, list):
            shap_vals = shap_vals[1]
        oof_shap_abs += np.abs(shap_vals).sum(axis=0)
        shap_cell_count += len(shap_idx)

        # 3) PyTorch MLP (CPU)
        p_mlp = train_predict_mlp_cpu(X_tr_scaled, y_tr, X_te_scaled)
        oof_probs["PyTorch_MLP"][te_idx] = p_mlp
        records.append({"Model": "PyTorch_MLP", "Fold": fold_name, **evaluate_predictions(y_te, p_mlp)})

    metrics_df = pd.DataFrame(records)

    # Aggregate OOF SHAP importance across all held-out folds
    mean_abs_shap = oof_shap_abs / max(shap_cell_count, 1)
    shap_df = (
        pd.DataFrame({"Gene": gene_names, "Mean_Abs_SHAP": mean_abs_shap})
        .sort_values("Mean_Abs_SHAP", ascending=False)
        .reset_index(drop=True)
    )
    return metrics_df, oof_probs, shap_df


def evaluate_compact_panel(
    X: np.ndarray,
    y: np.ndarray,
    splits: list[tuple[str, np.ndarray, np.ndarray]],
    gene_names: list[str],
    top_genes: list[str],
) -> pd.DataFrame:
    """Re-evaluate XGBoost and Logistic Regression using ONLY the compact Top-K gene panel."""
    idx_map = {g: i for i, g in enumerate(gene_names)}
    col_idx = [idx_map[g] for g in top_genes]
    X_compact = X[:, col_idx]

    rows: list[dict] = []
    for fold_name, tr_idx, te_idx in splits:
        X_tr, y_tr = X_compact[tr_idx], y[tr_idx]
        X_te, y_te = X_compact[te_idx], y[te_idx]

        scaler = StandardScaler()
        lr = LogisticRegression(C=0.5, max_iter=500, class_weight="balanced", random_state=SEED)
        lr.fit(scaler.fit_transform(X_tr), y_tr)
        p_lr = lr.predict_proba(scaler.transform(X_te))[:, 1]
        rows.append(
            {"Model": f"LogReg_Top{len(top_genes)}", "Fold": fold_name, **evaluate_predictions(y_te, p_lr)}
        )

        pos_ratio = max(float((y_tr == 0).sum()) / max(float((y_tr == 1).sum()), 1.0), 1.0)
        xgb = XGBClassifier(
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
        xgb.fit(X_tr, y_tr)
        p_xgb = xgb.predict_proba(X_te)[:, 1]
        rows.append(
            {"Model": f"XGBoost_Top{len(top_genes)}", "Fold": fold_name, **evaluate_predictions(y_te, p_xgb)}
        )

    return pd.DataFrame(rows)


# =============================================================================
# 5. PUBLICATION-READY PLOTS
# =============================================================================
def save_plots(
    y: np.ndarray,
    oof_probs: dict[str, np.ndarray],
    top_shap_df: pd.DataFrame,
    out_dir: Path,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    # Figure A: Combined ROC & Precision-Recall Curves
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), dpi=300)
    for name, probs in oof_probs.items():
        fpr, tpr, _ = roc_curve(y, probs)
        auroc = roc_auc_score(y, probs)
        axes[0].plot(fpr, tpr, lw=2, label=f"{name} (AUROC = {auroc:.3f})")

        prec, rec, _ = precision_recall_curve(y, probs)
        auprc = average_precision_score(y, probs)
        axes[1].plot(rec, prec, lw=2, label=f"{name} (AUPRC = {auprc:.3f})")

    axes[0].plot([0, 1], [0, 1], "k--", lw=1, alpha=0.6)
    axes[0].set_title("Out-of-Fold ROC Curve (Non-SenMayo Features)")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend(loc="lower right", frameon=True)

    axes[1].set_title("Out-of-Fold Precision-Recall Curve")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend(loc="lower left", frameon=True)

    plt.tight_layout()
    plt.savefig(out_dir / "step2_roc_pr_curves.png", dpi=300)
    plt.close(fig)

    # Figure B: Top 20 Non-SenMayo SHAP Genes Bar Chart
    plot_df = top_shap_df.head(TOP_K_SHAP_GENES).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7.5, 6.0), dpi=300)
    ax.barh(plot_df["Gene"], plot_df["Mean_Abs_SHAP"], color="#2563EB")
    ax.set_xlabel("Mean |SHAP value| (Out-of-Fold XGBoost)")
    ax.set_title(f"Top {TOP_K_SHAP_GENES} Non-SenMayo Predictive Genes for MSC Senescence Drift")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    plt.savefig(out_dir / "step2_top20_shap_genes.png", dpi=300)
    plt.close(fig)


# =============================================================================
# 6. MAIN ENTRY POINT
# =============================================================================
def main() -> None:
    set_seed(SEED)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    if not INPUT_H5AD.exists():
        raise FileNotFoundError(
            f"Missing {INPUT_H5AD}. Run Step 1 (msc_senmayo_scanpy_starter.py) first."
        )

    adata = sc.read_h5ad(INPUT_H5AD)
    X, y, groups, gene_names = prepare_dataset(adata)
    cv_name, splits = build_cv_splits(X, y, groups)

    # Run full-feature benchmark (2,000 non-SenMayo HVGs)
    full_metrics_df, oof_probs, shap_df = run_benchmark(X, y, splits, gene_names)
    top20_df = shap_df.head(TOP_K_SHAP_GENES).copy()
    top20_genes = top20_df["Gene"].tolist()

    # Evaluate compact 20-gene panel under the exact same CV split
    compact_metrics_df = evaluate_compact_panel(X, y, splits, gene_names, top20_genes)
    all_metrics_df = pd.concat([full_metrics_df, compact_metrics_df], ignore_index=True)

    # Print and save summary tables
    summary = (
        all_metrics_df.groupby("Model")[["AUROC", "AUPRC", "Macro_F1", "Balanced_Acc", "MCC"]]
        .agg(["mean", "std"])
        .round(4)
    )
    print(f"\n=== {cv_name} Benchmark Summary ===")
    print(summary)
    print(f"\n=== Top {TOP_K_SHAP_GENES} Non-SenMayo SHAP Genes ===")
    print(top20_df.to_string(index=False))

    all_metrics_df.to_csv(OUT_DIR / "step2_fold_metrics.csv", index=False)
    summary.to_csv(OUT_DIR / "step2_summary_metrics.csv")
    top20_df.to_csv(OUT_DIR / "step2_top20_shap_genes.csv", index=False)
    save_plots(y, oof_probs, top20_df, OUT_DIR)

    print(f"\n[Done] All metrics, Top-20 gene list, and 300-DPI figures saved to: {OUT_DIR}")


if __name__ == "__main__":
    main()