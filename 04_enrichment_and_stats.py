#!/usr/bin/env python3
"""
Step 4 CPU Pipeline: Pathway Enrichment (GO BP, KEGG, Reactome) & Exact
GSE139073 Specificity Statistics — ZERO extra pip installs required!

Uses the official Enrichr REST API directly via `requests` (already installed
on Kaggle/Colab) so it never disturbs numpy/scipy environments, computes exact
GSE139073 STIM vs REST AUROC/Mann-Whitney statistics, and saves 300-DPI
Figure 5 (`step4_fig5_enrichment_and_specificity.png`) + CSV tables.
"""

from __future__ import annotations

import gzip
import json
import re
import urllib.request
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
from scipy.stats import mannwhitneyu
from sklearn.metrics import roc_auc_score


# =============================================================================
# 1. CONFIGURATION
# =============================================================================
WORK_DIR = Path("./msc_senmayo_work")
TOP20_CSV = WORK_DIR / "step2_outputs" / "step2_top20_shap_genes.csv"
GSE139073_SCORED_CSV = WORK_DIR / "step3b_outputs" / "GSE139073_scored.csv"
OUT_DIR = WORK_DIR / "step4_outputs"

DEFAULT_TOP20_GENES = [
    "CXCL6", "COL3A1", "TMEM158", "TIMP1", "TFPI2",
    "PHLDA1", "TNFAIP3", "COL8A1", "WNT5A", "NFKBIA",
    "ITM2B", "TSC22D3", "INHBA", "G0S2", "SOD2",
    "NAMPT", "TMSB4X", "CCDC71L", "LUM", "NEAT1",
]

ENRICHR_BASE = "https://maayanlab.cloud/Enrichr"
PREFERRED_LIBRARIES = {
    "GO_BP": ["GO_Biological_Process_2025", "GO_Biological_Process_2023", "GO_Biological_Process_2021"],
    "KEGG": ["KEGG_2021_Human", "KEGG_2019_Human"],
    "Reactome": ["Reactome_Pathways_2024", "Reactome_2022", "Reactome_2016"],
}


# =============================================================================
# 2. ENRICHR REST API QUERY (ZERO EXTRA PACKAGES)
# =============================================================================
def pick_available_libraries() -> dict[str, str]:
    """Query Enrichr for currently live library names and pick the newest per category."""
    resp = requests.get(f"{ENRICHR_BASE}/datasetStatistics", timeout=60)
    resp.raise_for_status()
    live = {item["libraryName"] for item in resp.json().get("statistics", [])}

    chosen: dict[str, str] = {}
    for label, candidates in PREFERRED_LIBRARIES.items():
        for lib in candidates:
            if lib in live:
                chosen[label] = lib
                break
        if label not in chosen:
            # Fallback to first preference if stats list omits it
            chosen[label] = candidates[0]
    print(f"[Enrichr] Selected libraries: {chosen}")
    return chosen


def run_enrichr_enrichment(genes: list[str]) -> pd.DataFrame:
    """Submit the 20-gene panel to Enrichr and retrieve GO BP, KEGG, and Reactome results."""
    libraries = pick_available_libraries()

    payload = {
        "list": (None, "\n".join(genes)),
        "description": (None, "MSC_Top20_NonSenMayo_SHAP"),
    }
    add_resp = requests.post(f"{ENRICHR_BASE}/addList", files=payload, timeout=60)
    add_resp.raise_for_status()
    user_list_id = add_resp.json()["userListId"]
    print(f"[Enrichr] Uploaded {len(genes)} genes (userListId={user_list_id}).")

    rows: list[dict] = []
    for db_label, lib_name in libraries.items():
        enr_resp = requests.get(
            f"{ENRICHR_BASE}/enrich",
            params={"userListId": user_list_id, "backgroundType": lib_name},
            timeout=60,
        )
        enr_resp.raise_for_status()
        terms = enr_resp.json().get(lib_name, [])
        for entry in terms:
            # Enrichr tuple format:
            # [rank, term, pval, zscore/odds_ratio, combined_score, overlapping_genes, adj_pval, ...]
            term_name = str(entry[1])
            pval = float(entry[2])
            odds_ratio = float(entry[3])
            combined_score = float(entry[4])
            overlap_genes = entry[5] if isinstance(entry[5], list) else []
            adj_pval = float(entry[6])
            rows.append(
                {
                    "Database": db_label,
                    "Library": lib_name,
                    "Term": term_name,
                    "Overlap_Count": len(overlap_genes),
                    "Genes": ";".join(overlap_genes),
                    "P_value": pval,
                    "Adj_P_value": adj_pval,
                    "Odds_Ratio": odds_ratio,
                    "Combined_Score": combined_score,
                    "NegLog10_AdjP": float(-np.log10(max(adj_pval, 1e-300))),
                }
            )

    df = pd.DataFrame(rows).sort_values(["Database", "Adj_P_value", "P_value"]).reset_index(drop=True)
    return df


# =============================================================================
# 3. EXACT GSE139073 STIM VS REST STATISTICS
# =============================================================================
def compute_gse139073_exact_stats() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Merge GSE139073 scores with NCBI GEO metadata and compute exact STIM vs REST stats."""
    mat_dir = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE139nnn/GSE139073/matrix/"
    html = urllib.request.urlopen(mat_dir, timeout=30).read().decode("utf-8", "ignore")
    files = re.findall(r'href="([^"]+\.txt\.gz)"', html)

    meta_rows = []
    for f in files:
        raw = gzip.decompress(urllib.request.urlopen(mat_dir + f, timeout=30).read()).decode("utf-8", "ignore")
        fields, chars = {}, []
        for line in raw.splitlines():
            if line.startswith("!series_matrix_table_begin"):
                break
            parts = [p.strip().strip('"') for p in line.split("\t")]
            if parts[0] in ("!Sample_geo_accession", "!Sample_title"):
                fields[parts[0]] = parts[1:]
            elif parts[0] == "!Sample_characteristics_ch1":
                chars.append(parts[1:])
        for i in range(len(fields.get("!Sample_geo_accession", []))):
            char_str = " | ".join(c[i] for c in chars if i < len(c) and c[i])
            meta_rows.append(
                {
                    "GSM": fields["!Sample_geo_accession"][i],
                    "Title": fields["!Sample_title"][i],
                    "Chars": char_str,
                }
            )

    meta = pd.DataFrame(meta_rows)
    meta["Sample"] = meta["Title"].str.extract(r"(S\d+)")
    meta["Passage"] = meta["Chars"].str.extract(r"passage:\s*([^|]+)").iloc[:, 0].str.strip()
    meta["Stimulation"] = meta["Chars"].str.extract(r"stimulation:\s*([^|]+)").iloc[:, 0].str.strip()

    scored = pd.read_csv(GSE139073_SCORED_CSV)
    df = scored.merge(meta[["Sample", "GSM", "Passage", "Stimulation"]], on="Sample", how="inner")
    df["Condition"] = df["Passage"] + " " + df["Stimulation"]

    stim = df.loc[df["Stimulation"] == "STIM", "Senescence_Score_Logit"].to_numpy()
    rest = df.loc[df["Stimulation"] == "REST", "Senescence_Score_Logit"].to_numpy()
    y_stim = (df["Stimulation"] == "STIM").astype(int).to_numpy()

    auroc = float(roc_auc_score(y_stim, df["Senescence_Score_Logit"]))
    _, p_mwu = mannwhitneyu(stim, rest, alternative="greater")
    pooled_sd = float(np.sqrt(((len(stim) - 1) * np.var(stim, ddof=1) + (len(rest) - 1) * np.var(rest, ddof=1)) / (len(stim) + len(rest) - 2)))
    cohens_d = float((np.mean(stim) - np.mean(rest)) / max(pooled_sd, 1e-12))

    # Also P6 REST vs P3 REST (resting passaging drift check)
    p3 = df.loc[(df["Passage"] == "P3") & (df["Stimulation"] == "REST"), "Senescence_Score_Logit"].to_numpy()
    p6 = df.loc[(df["Passage"] == "P6") & (df["Stimulation"] == "REST"), "Senescence_Score_Logit"].to_numpy()
    _, p_p6_p3 = mannwhitneyu(p6, p3, alternative="two-sided")

    stats_df = pd.DataFrame(
        [
            {
                "Comparison": "P4 STIM (n=7) vs All REST (n=33)",
                "Group1_Mean_SD": f"{np.mean(stim):.3f} ± {np.std(stim, ddof=1):.3f}",
                "Group2_Mean_SD": f"{np.mean(rest):.3f} ± {np.std(rest, ddof=1):.3f}",
                "AUROC": auroc,
                "Cohens_d": cohens_d,
                "MannWhitney_p": float(p_mwu),
            },
            {
                "Comparison": "P6 REST (n=6) vs P3 REST (n=24)",
                "Group1_Mean_SD": f"{np.mean(p6):.3f} ± {np.std(p6, ddof=1):.3f}",
                "Group2_Mean_SD": f"{np.mean(p3):.3f} ± {np.std(p3, ddof=1):.3f}",
                "AUROC": float(roc_auc_score(np.r_[np.ones(len(p6)), np.zeros(len(p3))], np.r_[p6, p3])),
                "Cohens_d": np.nan,
                "MannWhitney_p": float(p_p6_p3),
            },
        ]
    )
    return df, stats_df


# =============================================================================
# 4. FIGURE 5: PATHWAY ENRICHMENT DOTPLOT + GSE139073 SPECIFICITY CONTROL
# =============================================================================
def _shorten_term(term: str, max_len: int = 48) -> str:
    term = re.sub(r"\s*\(GO:\d+\)\s*$", "", term)
    term = re.sub(r"\s*R-HSA-\d+\s*$", "", term)
    return term if len(term) <= max_len else term[: max_len - 3] + "..."


def save_figure5(enrich_df: pd.DataFrame, df_139073: pd.DataFrame, stats_df: pd.DataFrame, out_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.5), dpi=300, gridspec_kw={"width_ratios": [1.35, 1.0]})

    # Panel A: Top 4 enriched terms per database (GO_BP, KEGG, Reactome)
    top_terms = (
        enrich_df.groupby("Database", group_keys=False)
        .head(4)
        .sort_values(["Database", "NegLog10_AdjP"], ascending=[True, True])
        .reset_index(drop=True)
    )
    color_map = {"GO_BP": "#2563EB", "KEGG": "#10B981", "Reactome": "#8B5CF6"}

    y_pos = np.arange(len(top_terms))
    for db, grp in top_terms.groupby("Database"):
        idx = grp.index.to_numpy()
        axes[0].scatter(
            grp["NegLog10_AdjP"],
            idx,
            s=grp["Overlap_Count"] * 45 + 30,
            color=color_map.get(db, "#374151"),
            edgecolor="black",
            alpha=0.9,
            label=db,
            zorder=3,
        )
    axes[0].axvline(-np.log10(0.05), color="#DC2626", ls="--", lw=1.2, label="Adj. p = 0.05")
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels([_shorten_term(t) for t in top_terms["Term"]], fontsize=8.5)
    axes[0].set_xlabel(r"$-\log_{10}(\mathrm{Adjusted\ }p\mathrm{-value})$")
    axes[0].set_title("A. Pathway Enrichment of 20 Non-SenMayo MSC Genes")
    axes[0].legend(loc="lower right", frameon=True, fontsize=8.5)
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)
    axes[0].grid(axis="x", linestyle=":", alpha=0.5)

    # Panel B: GSE139073 Specificity Control (P3 REST, P4 REST, P6 REST vs P4 STIM)
    order = ["P3 REST", "P4 REST", "P6 REST", "P4 STIM"]
    palette = ["#10B981", "#3B82F6", "#F59E0B", "#DC2626"]
    rng = np.random.default_rng(42)

    for i, cond in enumerate(order):
        vals = df_139073.loc[df_139073["Condition"] == cond, "Senescence_Score_Logit"].to_numpy()
        if len(vals) == 0:
            continue
        jitter = rng.uniform(-0.12, 0.12, size=len(vals))
        axes[1].scatter(np.full(len(vals), i) + jitter, vals, s=55, color=palette[i], edgecolor="black", alpha=0.88, zorder=3)
        axes[1].hlines(np.mean(vals), i - 0.25, i + 0.25, colors="black", lw=2.2, zorder=4)

    auroc_stim = stats_df.loc[0, "AUROC"]
    p_stim = stats_df.loc[0, "MannWhitney_p"]
    axes[1].axhline(0.0, color="#6B7280", ls=":", lw=1.0)
    axes[1].set_xticks(range(len(order)))
    axes[1].set_xticklabels(order, fontsize=9)
    axes[1].set_ylabel("Zero-Shot 20-Gene Senescence Score (Logit)")
    axes[1].set_title(f"B. GSE139073 Specificity (STIM vs REST: AUROC={auroc_stim:.3f}, p={p_stim:.1e})")
    axes[1].spines["top"].set_visible(False)
    axes[1].spines["right"].set_visible(False)

    plt.tight_layout()
    plt.savefig(out_dir / "step4_fig5_enrichment_and_specificity.png", dpi=300)
    plt.close(fig)


# =============================================================================
# 5. MAIN ENTRY POINT
# =============================================================================
def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    if TOP20_CSV.exists():
        top20_genes = pd.read_csv(TOP20_CSV)["Gene"].tolist()[:20]
    else:
        top20_genes = DEFAULT_TOP20_GENES

    enrich_df = run_enrichr_enrichment(top20_genes)
    enrich_df.to_csv(OUT_DIR / "step4_pathway_enrichment.csv", index=False)

    print("\n=== Top 5 Enriched Pathways per Database (Adj. p-value sorted) ===")
    top_preview = enrich_df.groupby("Database", group_keys=False).head(5)[
        ["Database", "Term", "Overlap_Count", "Adj_P_value", "Genes"]
    ]
    print(top_preview.to_string(index=False))

    df_139073, stats_df = compute_gse139073_exact_stats()
    stats_df.to_csv(OUT_DIR / "step4_gse139073_exact_stats.csv", index=False)

    print("\n=== GSE139073 Exact Specificity Statistics ===")
    print(stats_df.to_string(index=False))

    save_figure5(enrich_df, df_139073, stats_df, OUT_DIR)
    print(f"\n[Done] Saved enrichment CSV, exact stats CSV, and 300-DPI Figure 5 -> {OUT_DIR}")


if __name__ == "__main__":
    main()
