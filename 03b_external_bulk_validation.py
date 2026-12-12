#!/usr/bin/env python3
"""
Step 3B CPU Pipeline: Cross-Platform Wet-Lab Bulk RNA-seq Validation
Applies the FROZEN 20-gene non-SenMayo Logistic Regression weights learned on
single-cell UC-MSCs (GSE201444) ZERO-SHOT to independent human MSC bulk RNA-seq
studies with physical wet-lab senescence/passage ground truth:
  1. GSE178514 — Paired human MSC serial passaging (P4 vs P6 vs P12, 3 donors)
  2. GSE146247 — Human MSC premature senescence (WT vs SIRT7-KO, 6 samples)
  3. GSE139073 — Human MSC passaging/aging (VST-normalized bulk RNA-seq)

Uses MyGene.info to map HGNC symbols <-> Entrez Gene IDs and Ensembl IDs
automatically. No retraining, zero test-label leakage. Runs on CPU in < 1 min.
"""

from __future__ import annotations

import json
import re
import shutil
import urllib.parse
import urllib.request
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp
from scipy.stats import mannwhitneyu, spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler


# =============================================================================
# 1. CONFIGURATION & VERIFIED NCBI FTP URLS
# =============================================================================
WORK_DIR = Path("./msc_senmayo_work")
DISCOVERY_H5AD = WORK_DIR / "outputs" / "GSE201444_qc_senmayo.h5ad"
TOP20_CSV = WORK_DIR / "step2_outputs" / "step2_top20_shap_genes.csv"
BULK_DIR = WORK_DIR / "bulk_cohorts"
OUT_DIR = WORK_DIR / "step3b_outputs"

SEED = 42

DEFAULT_TOP20_GENES = [
    "CXCL6", "COL3A1", "TMEM158", "TIMP1", "TFPI2",
    "PHLDA1", "TNFAIP3", "COL8A1", "WNT5A", "NFKBIA",
    "ITM2B", "TSC22D3", "INHBA", "G0S2", "SOD2",
    "NAMPT", "TMSB4X", "CCDC71L", "LUM", "NEAT1",
]

URLS = {
    "GSE178514_mRNA": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE178nnn/GSE178514/suppl/GSE178514_AllGeneFPKM_mRNA.txt.gz",
    "GSE139073_vst": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE139nnn/GSE139073/suppl/GSE139073_vst_data.txt.gz",
    "GSE146247_WT_1": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE146nnn/GSE146247/suppl/GSE146247_RNA-WT-1.count.txt.gz",
    "GSE146247_WT_2": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE146nnn/GSE146247/suppl/GSE146247_RNA-WT-2.count.txt.gz",
    "GSE146247_WT_3": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE146nnn/GSE146247/suppl/GSE146247_RNA-WT-3.count.txt.gz",
    "GSE146247_KO_1": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE146nnn/GSE146247/suppl/GSE146247_RNA-SIRT7_KO-1.count.txt.gz",
    "GSE146247_KO_2": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE146nnn/GSE146247/suppl/GSE146247_RNA-SIRT7_KO-2.count.txt.gz",
    "GSE146247_KO_3": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE146nnn/GSE146247/suppl/GSE146247_RNA-SIRT7_KO-3.count.txt.gz",
}


# =============================================================================
# 2. DOWNLOAD, ID MAPPING (MYGENE.INFO) & FROZEN SINGLE-CELL MODEL
# =============================================================================
def download_file(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    print(f"[Download] {url}")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=180) as resp, open(dest, "wb") as out:
        shutil.copyfileobj(resp, out)
    return dest


def fetch_id_maps_from_mygene(genes: list[str]) -> dict[str, str]:
    """Query MyGene.info to map exact Entrez IDs & Ensembl IDs -> HGNC symbols."""
    data = urllib.parse.urlencode(
        {
            "q": ",".join(genes),
            "scopes": "symbol",
            "species": "human",
            "fields": "symbol,entrezgene,ensembl.gene",
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        "https://mygene.info/v3/query",
        data=data,
        headers={"User-Agent": "Mozilla/5.0", "Content-Type": "application/x-www-form-urlencoded"},
    )
    id_map: dict[str, str] = {}
    with urllib.request.urlopen(req, timeout=60) as resp:
        hits = json.loads(resp.read().decode("utf-8"))

    for h in hits:
        sym = h.get("symbol") or h.get("query")
        if not sym or sym not in genes:
            continue
        id_map[sym] = sym
        if "entrezgene" in h and h["entrezgene"] is not None:
            id_map[str(h["entrezgene"])] = sym
        ens = h.get("ensembl")
        if isinstance(ens, dict) and "gene" in ens:
            id_map[str(ens["gene"])] = sym
        elif isinstance(ens, list):
            for item in ens:
                if isinstance(item, dict) and "gene" in item:
                    id_map[str(item["gene"])] = sym

    print(f"[MyGene] Built {len(id_map)} exact ID->Symbol mappings for {len(genes)} panel genes.")
    return id_map


def fit_frozen_sc_model(top20_genes: list[str]) -> tuple[LogisticRegression, np.ndarray]:
    """Fit the frozen 20-gene LogReg on GSE201444 single-cell UC-MSCs."""
    adata = sc.read_h5ad(DISCOVERY_H5AD)
    y = (adata.obs["senescence_state"] == "High_SenMayo").astype(int).to_numpy()
    sub = adata[:, top20_genes].X
    X = sub.toarray().astype(np.float32) if sp.issparse(sub) else np.asarray(sub, dtype=np.float32)

    X_z = StandardScaler().fit_transform(X)
    lr = LogisticRegression(C=0.5, max_iter=500, class_weight="balanced", random_state=SEED)
    lr.fit(X_z, y)
    return lr, lr.coef_.ravel()


def normalize_gene_index(idx: pd.Index, id_map: dict[str, str]) -> pd.Index:
    """Map Entrez IDs, Ensembl IDs (stripped of .version), or HGNC symbols -> HGNC symbols."""
    cleaned = []
    for raw in idx.astype(str):
        s = raw.strip().strip('"')
        # Handle float-formatted Entrez IDs like '6372.0' or Ensembl 'ENSG...123.5'
        base = s[:-2] if s.endswith(".0") else s.split(".")[0]
        if s in id_map:
            cleaned.append(id_map[s])
        elif base in id_map:
            cleaned.append(id_map[base])
        else:
            cleaned.append(s)
    return pd.Index(cleaned)


def score_bulk_samples(
    expr_genes_by_samples: pd.DataFrame,
    top20_genes: list[str],
    lr_frozen: LogisticRegression,
    id_map: dict[str, str],
    cohort_label: str,
) -> tuple[pd.DataFrame, int]:
    """
    Align bulk expression matrix (genes x samples) to top20_genes, apply
    unsupervised within-cohort gene Z-scoring (zero labels used), and score
    each sample with the frozen single-cell Logistic Regression model.
    """
    df = expr_genes_by_samples.copy()
    df.index = normalize_gene_index(df.index, id_map)
    df = df.groupby(level=0).mean()

    matched = [g for g in top20_genes if g in df.index]
    missing = [g for g in top20_genes if g not in df.index]
    print(f"[{cohort_label}] Matched {len(matched)}/{len(top20_genes)} panel genes. Missing: {missing}")

    X_mat = np.zeros((df.shape[1], len(top20_genes)), dtype=np.float64)
    for j, g in enumerate(top20_genes):
        if g in df.index:
            X_mat[:, j] = df.loc[g].to_numpy(dtype=np.float64)

    X_z = StandardScaler().fit_transform(X_mat)
    for j, g in enumerate(top20_genes):
        if g not in df.index:
            X_z[:, j] = 0.0

    logits = lr_frozen.decision_function(X_z)
    probs = lr_frozen.predict_proba(X_z)[:, 1]
    out = pd.DataFrame(
        {
            "Sample": df.columns.astype(str),
            "Senescence_Score_Logit": logits,
            "Senescence_Prob": probs,
        }
    )
    return out, len(matched)


# =============================================================================
# 3. COHORT-SPECIFIC LOADERS & EVALUATORS
# =============================================================================
def run_gse178514(
    top20_genes: list[str], lr_frozen: LogisticRegression, id_map: dict[str, str]
) -> tuple[dict, pd.DataFrame]:
    """GSE178514: Paired Human MSC P4 vs P6 vs P12 (3 donors: 393, 411, 413)."""
    f_mrna = download_file(URLS["GSE178514_mRNA"], BULK_DIR / "GSE178514" / "mRNA.txt.gz")
    raw = pd.read_csv(f_mrna, sep="\t")
    sample_cols = [c for c in raw.columns if c.endswith("-FPKM")]
    df = raw.set_index("GeneID")[sample_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0)
    df_log = np.log2(df + 1.0)

    scored, n_matched = score_bulk_samples(
        df_log, top20_genes, lr_frozen, id_map, "GSE178514 (P4/P6/P12)"
    )

    def _parse_passage_donor(name: str) -> tuple[int, str]:
        # Format: P4393-FPKM -> passage=4, donor=393; P12411-FPKM -> passage=12, donor=411
        m = re.match(r"^P(12|6|4)(\d+)", name)
        if m:
            return int(m.group(1)), m.group(2)
        return -1, "unknown"

    parsed = scored["Sample"].map(_parse_passage_donor)
    scored["Passage"] = [p[0] for p in parsed]
    scored["Donor"] = [p[1] for p in parsed]
    scored = scored[scored["Passage"] > 0].sort_values(["Passage", "Donor"]).reset_index(drop=True)
    scored["Group"] = scored["Passage"].map(lambda p: f"P{p}")

    y_late = (scored["Passage"] >= 12).astype(int).to_numpy()
    auroc_p12_vs_rest = float(roc_auc_score(y_late, scored["Senescence_Score_Logit"]))
    rho, pval = spearmanr(scored["Passage"], scored["Senescence_Score_Logit"])

    p4_p12 = scored[scored["Passage"].isin([4, 12])]
    auroc_p12_vs_p4 = float(
        roc_auc_score((p4_p12["Passage"] == 12).astype(int), p4_p12["Senescence_Score_Logit"])
    )

    print("\n--- GSE178514 Sample-Level Zero-Shot Scores (Paired Donors 393, 411, 413) ---")
    print(scored.to_string(index=False))

    summary = {
        "Cohort": "GSE178514 (Human MSC P4/P6/P12)",
        "Comparison": "P12 vs P4+P6 (Extreme: P12 vs P4)",
        "N_Samples": len(scored),
        "Genes_Matched": f"{n_matched}/20",
        "AUROC": auroc_p12_vs_rest,
        "AUROC_Extreme": auroc_p12_vs_p4,
        "Spearman_rho": float(rho),
        "p_value": float(pval),
    }
    return summary, scored


def run_gse146247(
    top20_genes: list[str], lr_frozen: LogisticRegression, id_map: dict[str, str]
) -> tuple[dict, pd.DataFrame]:
    """GSE146247: Human MSC WT (healthy) vs SIRT7-KO (premature senescence)."""
    dfs = {}
    for key in [
        "GSE146247_WT_1", "GSE146247_WT_2", "GSE146247_WT_3",
        "GSE146247_KO_1", "GSE146247_KO_2", "GSE146247_KO_3",
    ]:
        fpath = download_file(URLS[key], BULK_DIR / "GSE146247" / f"{key}.count.txt.gz")
        df = pd.read_csv(fpath, sep="\t", header=None)
        df[1] = pd.to_numeric(df[1], errors="coerce")
        df = df.dropna(subset=[1])
        df = df[~df[0].astype(str).str.startswith("__")]
        s_name = key.replace("GSE146247_", "")
        dfs[s_name] = df.set_index(0)[1]

    counts = pd.DataFrame(dfs).fillna(0.0)
    cpm = counts.div(counts.sum(axis=0), axis=1) * 1e6
    expr = np.log2(cpm + 1.0)

    scored, n_matched = score_bulk_samples(
        expr, top20_genes, lr_frozen, id_map, "GSE146247 (WT vs SIRT7-KO)"
    )
    scored["Group"] = scored["Sample"].map(lambda s: "SIRT7_KO" if "KO" in s else "WT")
    y_ko = (scored["Group"] == "SIRT7_KO").astype(int).to_numpy()

    auroc = float(roc_auc_score(y_ko, scored["Senescence_Score_Logit"]))
    wt_vals = scored.loc[scored["Group"] == "WT", "Senescence_Score_Logit"]
    ko_vals = scored.loc[scored["Group"] == "SIRT7_KO", "Senescence_Score_Logit"]
    _, pval = mannwhitneyu(ko_vals, wt_vals, alternative="greater")

    print("\n--- GSE146247 Sample-Level Zero-Shot Scores ---")
    print(scored.to_string(index=False))

    summary = {
        "Cohort": "GSE146247 (Human MSC WT vs SIRT7-KO)",
        "Comparison": "SIRT7-KO (Senescent) vs WT",
        "N_Samples": len(scored),
        "Genes_Matched": f"{n_matched}/20",
        "AUROC": auroc,
        "AUROC_Extreme": auroc,
        "Spearman_rho": np.nan,
        "p_value": float(pval),
    }
    return summary, scored


def inspect_gse139073(
    top20_genes: list[str], lr_frozen: LogisticRegression, id_map: dict[str, str]
) -> pd.DataFrame:
    """Download GSE139073 VST bulk RNA-seq, score all samples, and print columns."""
    fpath = download_file(URLS["GSE139073_vst"], BULK_DIR / "GSE139073" / "GSE139073_vst_data.txt.gz")
    df = pd.read_csv(fpath, sep=None, engine="python", index_col=0)
    df = df.apply(pd.to_numeric, errors="coerce").dropna(how="all")
    scored, _ = score_bulk_samples(df, top20_genes, lr_frozen, id_map, "GSE139073 (VST Bulk)")
    print(f"\n--- GSE139073 Sample Columns ({len(scored)} total, showing first 16) ---")
    print(scored.head(16).to_string(index=False))
    return scored


# =============================================================================
# 4. PUBLICATION FIGURE
# =============================================================================
def save_bulk_figure(df_178514: pd.DataFrame, df_146247: pd.DataFrame, out_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.5), dpi=300)

    # Panel A: GSE178514 P4 -> P6 -> P12 with paired donor lines
    order_a = ["P4", "P6", "P12"]
    x_map = {g: i for i, g in enumerate(order_a)}
    for donor, sub in df_178514.groupby("Donor"):
        sub = sub.sort_values("Passage")
        xs = [x_map[g] for g in sub["Group"]]
        axes[0].plot(xs, sub["Senescence_Score_Logit"], color="#9CA3AF", lw=1.4, ls="--", zorder=2)

    colors_a = ["#10B981", "#F59E0B", "#EF4444"]
    for i, grp in enumerate(order_a):
        vals = df_178514.loc[df_178514["Group"] == grp, "Senescence_Score_Logit"].to_numpy()
        axes[0].scatter(np.full_like(vals, i, dtype=float), vals, s=85, color=colors_a[i], edgecolor="black", zorder=3)
        axes[0].hlines(np.mean(vals), i - 0.2, i + 0.2, colors="black", lw=2.2, zorder=4)
    axes[0].set_xticks(range(len(order_a)))
    axes[0].set_xticklabels(order_a)
    axes[0].set_ylabel("Zero-Shot 20-Gene Senescence Score (Logit)")
    axes[0].set_title("GSE178514: Human MSC Serial Passaging (3 Donors)")
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)

    # Panel B: GSE146247 WT vs SIRT7-KO
    order_b = ["WT", "SIRT7_KO"]
    colors_b = ["#2563EB", "#DC2626"]
    for i, grp in enumerate(order_b):
        vals = df_146247.loc[df_146247["Group"] == grp, "Senescence_Score_Logit"].to_numpy()
        x = np.full_like(vals, i, dtype=float) + np.linspace(-0.08, 0.08, len(vals))
        axes[1].scatter(x, vals, s=85, color=colors_b[i], edgecolor="black", zorder=3)
        axes[1].hlines(np.mean(vals), i - 0.2, i + 0.2, colors="black", lw=2.2, zorder=4)
    axes[1].set_xticks(range(len(order_b)))
    axes[1].set_xticklabels(["WT (Control)", "SIRT7-KO (Senescent)"])
    axes[1].set_ylabel("Zero-Shot 20-Gene Senescence Score (Logit)")
    axes[1].set_title("GSE146247: Premature MSC Senescence")
    axes[1].spines["top"].set_visible(False)
    axes[1].spines["right"].set_visible(False)

    plt.tight_layout()
    plt.savefig(out_dir / "step3b_bulk_passage_validation.png", dpi=300)
    plt.close(fig)


# =============================================================================
# 5. MAIN ENTRY POINT
# =============================================================================
def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    BULK_DIR.mkdir(parents=True, exist_ok=True)

    if TOP20_CSV.exists():
        top20_genes = pd.read_csv(TOP20_CSV)["Gene"].tolist()[:20]
    else:
        top20_genes = DEFAULT_TOP20_GENES

    id_map = fetch_id_maps_from_mygene(top20_genes)
    lr_frozen, _ = fit_frozen_sc_model(top20_genes)

    sum_178514, df_178514 = run_gse178514(top20_genes, lr_frozen, id_map)
    sum_146247, df_146247 = run_gse146247(top20_genes, lr_frozen, id_map)
    df_139073 = inspect_gse139073(top20_genes, lr_frozen, id_map)

    summary_df = pd.DataFrame([sum_178514, sum_146247])
    print("\n=== Step 3B: Zero-Shot Bulk RNA-seq Validation Summary ===")
    print(summary_df.to_string(index=False))

    summary_df.to_csv(OUT_DIR / "step3b_bulk_validation_summary.csv", index=False)
    df_178514.to_csv(OUT_DIR / "GSE178514_scored.csv", index=False)
    df_146247.to_csv(OUT_DIR / "GSE146247_scored.csv", index=False)
    df_139073.to_csv(OUT_DIR / "GSE139073_scored.csv", index=False)
    save_bulk_figure(df_178514, df_146247, OUT_DIR)
    print(f"\n[Done] Saved bulk validation tables and 300-DPI figure -> {OUT_DIR}")


if __name__ == "__main__":
    main()
