#!/usr/bin/env python3
"""
Step 1 Starter Pipeline: Human UC-MSC Passaging scRNA-seq (GSE201444)
Downloads GSE201444 directly from NCBI FTP, runs Scanpy QC & clustering,
fetches the validated 125-gene Human SenMayo signature (MSigDB: SAUL_SEN_MAYO / M45803),
and scores both cellular senescence and MSC therapeutic potency markers.

Designed for Google Colab or Kaggle Notebooks (free CPU or T4/P100 GPU).

Install dependencies in a Colab/Kaggle cell before running:
    !pip install -q scanpy anndata leidenalg igraph requests
"""

from __future__ import annotations

import json
import re
import shutil
import tarfile
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import scanpy as sc
from scipy.io import mmread


# =============================================================================
# 1. CONFIGURATION
# =============================================================================
GEO_ACCESSION = "GSE201444"
GEO_RAW_URL = (
    "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE201nnn/GSE201444/suppl/GSE201444_RAW.tar"
)
MSIGDB_SENMAYO_JSON_URL = (
    "https://www.gsea-msigdb.org/gsea/msigdb/human/download_geneset.jsp"
    "?geneSetName=SAUL_SEN_MAYO&fileType=json"
)

WORK_DIR = Path("./msc_senmayo_work")
RAW_DIR = WORK_DIR / "raw"
EXTRACT_DIR = WORK_DIR / "extracted"
OUT_DIR = WORK_DIR / "outputs"

# QC thresholds (standard human MSC scRNA-seq defaults; inspect violin plots first)
MIN_GENES_PER_CELL = 500
MAX_GENES_PER_CELL = 7500
MAX_PCT_MT = 15.0
MIN_CELLS_PER_GENE = 10

# Core MSC identity, trophic, and immunomodulatory genes (ISCT + paracrine panel)
MSC_IDENTITY_MARKERS = ["NT5E", "THY1", "ENG"]  # CD73, CD90, CD105
MSC_POTENCY_MARKERS = [
    "VEGFA", "BDNF", "GDNF", "IGF1", "FGF2", "HGF",
    "IDO1", "TNFAIP6", "LGALS1", "LIF", "SEMA3A", "TGFB1",
]

# Fallback core senescence/SASP genes used only if MSigDB cannot be reached
FALLBACK_SENMAYO_CORE = [
    "CDKN1A", "CDKN2A", "TP53", "IL6", "IL1B", "CXCL8", "CCL2", "MMP1",
    "MMP3", "SERPINE1", "IGFBP3", "IGFBP4", "IGFBP5", "IGFBP7", "GDF15",
    "SPP1", "ICAM1", "TNFRSF1A", "TGFB1", "VEGFA", "TIMP1", "TIMP2",
    "CTSB", "CTSD", "CSF1", "CXCL1", "CXCL2", "IL1A", "EDN1", "PLAUR",
]


# =============================================================================
# 2. DOWNLOAD & EXTRACTION HELPERS
# =============================================================================
def download_file(url: str, dest: Path, expect_tar: bool = False) -> Path:
    """Download a file with a clear User-Agent header; auto-replace corrupt cached archives."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        if expect_tar and not tarfile.is_tarfile(dest):
            print(f"[Cache] Removing invalid cached archive: {dest}")
            dest.unlink()
        else:
            print(f"[Cache] Using existing file: {dest}")
            return dest

    print(f"[Download] Fetching {url} -> {dest}")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=300) as response, open(dest, "wb") as out:
        shutil.copyfileobj(response, out)

    if expect_tar and not tarfile.is_tarfile(dest):
        head = dest.read_bytes()[:200]
        dest.unlink(missing_ok=True)
        raise RuntimeError(f"Downloaded file is not a valid tar archive. First bytes: {head!r}")

    print(f"[Download] Saved {dest.stat().st_size / (1024 ** 2):.2f} MB")
    return dest


def extract_geo_archive(tar_path: Path, extract_dir: Path) -> None:
    """Extract GSE*_RAW.tar safely into extract_dir."""
    extract_dir.mkdir(parents=True, exist_ok=True)
    if any(extract_dir.iterdir()):
        print(f"[Cache] Using already extracted files in {extract_dir}")
        return

    print(f"[Extract] Unpacking {tar_path} -> {extract_dir}")
    with tarfile.open(tar_path, "r:*") as tar:
        tar.extractall(path=extract_dir, filter="data")

    # Also unpack any nested .tar.gz archives inside the GEO bundle
    for nested in sorted(extract_dir.rglob("*.tar.gz")):
        sub_dir = nested.parent / nested.name.replace(".tar.gz", "")
        sub_dir.mkdir(parents=True, exist_ok=True)
        with tarfile.open(nested, "r:gz") as sub_tar:
            sub_tar.extractall(path=sub_dir, filter="data")


# =============================================================================
# 3. BULLETPROOF AUTO-LOADER FOR GEO SINGLE-CELL FORMATS (10x v2/v3, H5, H5AD)
# =============================================================================
def _sample_name_from_path(path: Path) -> str:
    """Extract a clean GSM/sample label (stripping trailing _matrix/_counts)."""
    match = re.search(r"(GSM\d+[^/\.]*)", str(path))
    raw = match.group(1) if match else path.stem
    return re.sub(r"(_matrix|_counts|_filtered.*)$", "", raw, flags=re.IGNORECASE)


def _read_10x_triplet_robust(mtx_path: Path, barcodes_path: Path, features_path: Path) -> sc.AnnData:
    """
    Read any 10x MTX triplet (1-, 2-, or 3-column genes/features TSV) without
    failing on legacy v2 vs v3 column-count differences.
    """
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

    obs_df = pd.DataFrame(index=pd.Index(barcodes, name=None))
    adata = sc.AnnData(X=mat, obs=obs_df, var=var_df)
    adata.var_names_make_unique()
    if "feature_types" in adata.var and (adata.var["feature_types"] == "Gene Expression").any():
        adata = adata[:, adata.var["feature_types"] == "Gene Expression"].copy()
    return adata


def load_geo_sc_datasets(extract_dir: Path) -> sc.AnnData:
    """
    Auto-detect and load GEO supplementary single-cell count files into one
    concatenated AnnData object with a `sample` column in `.obs`.
    """
    adatas: dict[str, sc.AnnData] = {}

    # Case A: .h5ad files
    h5ad_files = sorted(extract_dir.rglob("*.h5ad"))
    if h5ad_files:
        for f in h5ad_files:
            sid = _sample_name_from_path(f)
            print(f"[Load H5AD] {sid}: {f.name}")
            ad = sc.read_h5ad(f)
            ad.var_names_make_unique()
            adatas[sid] = ad

    # Case B: 10x Genomics .h5 files
    if not adatas:
        h5_files = sorted(extract_dir.rglob("*.h5"))
        for f in h5_files:
            sid = _sample_name_from_path(f)
            print(f"[Load 10x H5] {sid}: {f.name}")
            ad = sc.read_10x_h5(f)
            ad.var_names_make_unique()
            adatas[sid] = ad

    # Case C: 10x Genomics matrix.mtx(.gz) triplets (handles 2-col v2 & 3-col v3)
    if not adatas:
        mtx_files = sorted(extract_dir.rglob("*matrix.mtx*"))
        for mtx in mtx_files:
            sid = _sample_name_from_path(mtx)
            prefix = re.sub(r"matrix\.mtx(\.gz)?$", "", mtx.name)
            parent = mtx.parent

            barcodes = next(parent.glob(f"{prefix}barcodes.tsv*"), None)
            features = next(parent.glob(f"{prefix}features.tsv*"), None) or next(
                parent.glob(f"{prefix}genes.tsv*"), None
            )
            if barcodes is None or features is None:
                print(f"[Warn] Incomplete 10x triplet for {mtx.name}; skipping.")
                continue

            print(f"[Load 10x MTX] {sid}: {mtx.name} + {features.name}")
            adatas[sid] = _read_10x_triplet_robust(mtx, barcodes, features)

    # Case D: Text/CSV/TSV count matrices (genes x cells)
    if not adatas:
        txt_files = [
            f
            for f in sorted(extract_dir.rglob("*"))
            if f.is_file()
            and any(
                f.name.endswith(ext)
                for ext in (".csv", ".csv.gz", ".tsv", ".tsv.gz", ".txt", ".txt.gz")
            )
            and "barcodes" not in f.name.lower()
            and "features" not in f.name.lower()
            and "genes" not in f.name.lower()
        ]
        for f in txt_files:
            sid = _sample_name_from_path(f)
            sep = "," if ".csv" in f.name.lower() else "\t"
            print(f"[Load Table] {sid}: {f.name}")
            df = pd.read_csv(f, sep=sep, index_col=0)
            ad = sc.AnnData(df.T)
            ad.var_names_make_unique()
            adatas[sid] = ad

    if not adatas:
        found = [p.name for p in sorted(extract_dir.rglob("*")) if p.is_file()]
        raise RuntimeError(
            f"Could not auto-detect count matrices in {extract_dir}.\n"
            f"Files found: {found[:20]}"
        )

    if len(adatas) == 1:
        sid, adata = next(iter(adatas.items()))
        adata.obs["sample"] = sid
        return adata

    adata = sc.concat(adatas, label="sample", index_unique="-")
    adata.obs_names_make_unique()
    print(f"[Loaded] Combined AnnData: {adata.n_obs} cells x {adata.n_vars} genes")
    print(adata.obs["sample"].value_counts())
    return adata


# =============================================================================
# 4. FETCH OFFICIAL HUMAN SENMAYO GENE SET (MSIGDB M45803)
# =============================================================================
def fetch_senmayo_genes() -> list[str]:
    """Download the 125-gene human SAUL_SEN_MAYO list from MSigDB (with fallback)."""
    cache_path = WORK_DIR / "SAUL_SEN_MAYO.json"
    try:
        download_file(MSIGDB_SENMAYO_JSON_URL, cache_path)
        with open(cache_path, "r", encoding="utf-8") as fh:
            payload = json.load(fh)
        genes = payload["SAUL_SEN_MAYO"]["geneSymbols"]
        print(f"[SenMayo] Loaded {len(genes)} official human genes from MSigDB (M45803).")
        return genes
    except Exception as exc:
        print(f"[Warn] Could not fetch MSigDB SAUL_SEN_MAYO ({exc}). Using fallback core panel.")
        return FALLBACK_SENMAYO_CORE


# =============================================================================
# 5. SCANPY QC, NORMALIZATION, CLUSTERING & SENMAYO SCORING
# =============================================================================
def run_scanpy_pipeline(adata: sc.AnnData, senmayo_genes: list[str]) -> sc.AnnData:
    """Run standard Scanpy QC, UMAP/Leiden clustering, and SenMayo + MSC scoring."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sc.settings.figdir = str(OUT_DIR)
    sc.settings.verbosity = 2

    adata.var["mt"] = adata.var_names.str.upper().str.startswith("MT-")
    adata.var["ribo"] = adata.var_names.str.upper().str.startswith(("RPS", "RPL"))
    sc.pp.calculate_qc_metrics(
        adata, qc_vars=["mt", "ribo"], percent_top=None, log1p=False, inplace=True
    )

    sc.pl.violin(
        adata,
        ["n_genes_by_counts", "total_counts", "pct_counts_mt"],
        groupby="sample",
        jitter=0.3,
        multi_panel=True,
        show=False,
        save="_qc_prefilter.png",
    )

    n_before = adata.n_obs
    adata = adata[
        (adata.obs["n_genes_by_counts"] >= MIN_GENES_PER_CELL)
        & (adata.obs["n_genes_by_counts"] <= MAX_GENES_PER_CELL)
        & (adata.obs["pct_counts_mt"] <= MAX_PCT_MT),
        :,
    ].copy()
    sc.pp.filter_genes(adata, min_cells=MIN_CELLS_PER_GENE)
    print(f"[QC] Retained {adata.n_obs}/{n_before} cells and {adata.n_vars} genes.")

    adata.layers["counts"] = adata.X.copy()

    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)
    adata.raw = adata.copy()

    present_senmayo = [g for g in senmayo_genes if g in adata.var_names]
    present_identity = [g for g in MSC_IDENTITY_MARKERS if g in adata.var_names]
    present_potency = [g for g in MSC_POTENCY_MARKERS if g in adata.var_names]
    print(
        f"[Scoring] Matched {len(present_senmayo)}/{len(senmayo_genes)} SenMayo genes, "
        f"{len(present_identity)}/{len(MSC_IDENTITY_MARKERS)} ISCT identity genes, "
        f"{len(present_potency)}/{len(MSC_POTENCY_MARKERS)} MSC potency genes."
    )

    sc.tl.score_genes(adata, gene_list=present_senmayo, score_name="senmayo_score")
    if present_identity:
        sc.tl.score_genes(adata, gene_list=present_identity, score_name="msc_identity_score")
    if present_potency:
        sc.tl.score_genes(adata, gene_list=present_potency, score_name="msc_potency_score")

    sen_thresh = float(np.percentile(adata.obs["senmayo_score"], 75))
    adata.obs["senescence_state"] = np.where(
        adata.obs["senmayo_score"] >= sen_thresh, "High_SenMayo", "Low_SenMayo"
    )

    sc.pp.highly_variable_genes(adata, min_mean=0.0125, max_mean=3, min_disp=0.5)
    adata_hvg = adata[:, adata.var["highly_variable"]].copy()
    sc.pp.scale(adata_hvg, max_value=10)
    sc.tl.pca(adata_hvg, svd_solver="arpack", n_comps=30)

    adata.obsm["X_pca"] = adata_hvg.obsm["X_pca"]
    sc.pp.neighbors(adata, n_neighbors=15, n_pcs=30)
    sc.tl.umap(adata, random_state=42)
    sc.tl.leiden(adata, resolution=0.5, random_state=42)

    plot_cols = ["sample", "leiden", "senmayo_score"]
    if "msc_potency_score" in adata.obs:
        plot_cols.append("msc_potency_score")
    sc.pl.umap(
        adata,
        color=plot_cols,
        ncols=2,
        color_map="viridis",
        show=False,
        save="_msc_senmayo_overview.png",
    )

    summary_cols = ["n_genes_by_counts", "pct_counts_mt", "senmayo_score"]
    if "msc_potency_score" in adata.obs:
        summary_cols.append("msc_potency_score")
    summary = adata.obs.groupby("sample")[summary_cols].agg(["count", "mean", "median", "std"])
    summary.to_csv(OUT_DIR / f"{GEO_ACCESSION}_sample_senmayo_summary.csv")
    print("\n[Summary by Sample]")
    print(summary)

    out_h5ad = OUT_DIR / f"{GEO_ACCESSION}_qc_senmayo.h5ad"
    adata.write_h5ad(out_h5ad)
    print(f"\n[Done] Saved processed dataset -> {out_h5ad}")
    print(f"[Done] Saved figures & summary CSV -> {OUT_DIR}")
    return adata


# =============================================================================
# 6. MAIN ENTRY POINT
# =============================================================================
def main() -> None:
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    raw_tar = download_file(GEO_RAW_URL, RAW_DIR / f"{GEO_ACCESSION}_RAW.tar", expect_tar=True)
    extract_geo_archive(raw_tar, EXTRACT_DIR)
    adata = load_geo_sc_datasets(EXTRACT_DIR)
    senmayo_genes = fetch_senmayo_genes()
    run_scanpy_pipeline(adata, senmayo_genes)


if __name__ == "__main__":
    main()