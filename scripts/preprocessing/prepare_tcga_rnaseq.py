"""
Builds the TCGA lung RNA-seq matrix used to pretrain the gene decoder
(scripts/pretrain_gene_decoder.py), for the TCGA gene axes of the low-rank head and the
clinical offset, and for the tcga_pca baseline. See FEATURES.md for the reasoning and sources.

Source: UCSC Xena GDC hub (https://xenabrowser.net/datapages/?hub=https://gdc.xenahubs.net)
  TCGA-LUAD.star_fpkm.tsv.gz              ~159 MB   log2(FPKM + 1), Ensembl IDs × samples
  TCGA-LUSC.star_fpkm.tsv.gz              ~150 MB
  gencode.v36.annotation.gtf.gene.probemap  ~3 MB   Ensembl ID → gene symbol

Steps
  1. (--download) fetch the three files into --raw-dir if they are missing
  2. keep primary tumours only (barcode sample type 01), one sample per patient
  3. undo Xena's log2(x+1) → linear FPKM (same unit family as GSE103584)
  4. Ensembl ID → symbol; duplicated symbols keep the highest-mean ID
  5. keep only symbols that also appear in the GSE103584 file (gene NAMES only,
     no GSE expression values are used here)
  6. save an .npz: expr (patients × genes, linear FPKM, float32), genes,
     samples, project (LUAD/LUSC), gse_min_detected (smallest non-NA value in
     the GSE file, used as the detection floor during pretraining)

Usage (from the repository root)
    uv run python -m scripts.preprocessing.prepare_tcga_rnaseq --download
    uv run python -m scripts.preprocessing.prepare_tcga_rnaseq          # files already in --raw-dir
"""

from __future__ import annotations

import argparse
import logging
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s",
                    datefmt="%H:%M:%S")
logger = logging.getLogger("prepare_tcga")

HUB = "https://gdc-hub.s3.us-east-1.amazonaws.com/download/"
PROJECTS = ("TCGA-LUAD", "TCGA-LUSC")
PROBEMAP = "gencode.v36.annotation.gtf.gene.probemap"


def download(raw_dir: Path):
    raw_dir.mkdir(parents=True, exist_ok=True)
    for name in [f"{p}.star_fpkm.tsv.gz" for p in PROJECTS] + [PROBEMAP]:
        dst = raw_dir / name
        if dst.exists():
            logger.info(f"  {name} already present")
            continue
        logger.info(f"  downloading {HUB + name}")
        tmp = dst.with_suffix(dst.suffix + ".part")
        urllib.request.urlretrieve(HUB + name, tmp)
        tmp.rename(dst)


def primary_tumour_per_patient(columns: list[str]) -> list[str]:
    """TCGA-XX-XXXX-01A → primary tumour (sample type 01); first vial per patient."""
    chosen: dict[str, str] = {}
    for s in sorted(columns):
        parts = s.split("-")
        if len(parts) < 4 or not parts[3].startswith("01"):
            continue
        chosen.setdefault("-".join(parts[:3]), s)
    return list(chosen.values())


def load_project(raw_dir: Path, project: str, id2sym: pd.Series) -> pd.DataFrame:
    path = raw_dir / f"{project}.star_fpkm.tsv.gz"
    logger.info(f"Reading {path}")
    df = pd.read_csv(path, sep="\t", index_col=0)
    samples = primary_tumour_per_patient(list(df.columns))
    logger.info(f"  {df.shape[1]} samples → {len(samples)} primary tumours (one per patient)")
    df = df[samples]
    df = np.expm1(df * np.log(2.0))          # log2(x+1) → linear FPKM
    df.index = df.index.map(id2sym)
    df = df[df.index.notna()]
    # duplicated symbols: keep the Ensembl ID with the highest mean expression
    df = df.assign(_m=df.mean(axis=1)).sort_values("_m", ascending=False)
    df = df[~df.index.duplicated(keep="first")].drop(columns="_m")
    df.columns = ["-".join(c.split("-")[:3]) for c in df.columns]
    return df.T                              # patients × genes


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--raw-dir", default="data/tcga_raw")
    p.add_argument("--out", default="data/tcga_lung/tcga_lung_fpkm.npz")
    p.add_argument("--gse", default="data/GSE103584_R01_NSCLC_RNAseq.txt")
    p.add_argument("--download", action="store_true", help="Fetch missing files from the Xena GDC hub")
    args = p.parse_args()

    raw_dir = Path(args.raw_dir)
    if args.download:
        download(raw_dir)

    probemap = pd.read_csv(raw_dir / PROBEMAP, sep="\t")
    id2sym = probemap.set_index("id")["gene"]

    gse = pd.read_csv(args.gse, sep="\t", index_col=0)
    gse_genes = set(gse.index.astype(str))
    vals = gse.to_numpy(dtype=np.float64)
    gse_min_detected = float(np.nanmin(vals[vals > 0]))
    logger.info(f"GSE: {len(gse_genes)} genes | smallest detected value {gse_min_detected:.4g}")

    frames, project = [], []
    for proj in PROJECTS:
        df = load_project(raw_dir, proj, id2sym)
        frames.append(df)
        project += [proj.split("-")[1]] * len(df)
    tcga = pd.concat(frames, axis=0, join="inner")

    shared = sorted(set(tcga.columns) & gse_genes)
    logger.info(f"Symbols: TCGA {tcga.shape[1]} | GSE {len(gse_genes)} | shared {len(shared)} "
                f"({len(shared) / len(gse_genes):.0%} of GSE; the rest are mostly renamed/retired symbols)")
    tcga = tcga[shared]

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        expr=tcga.to_numpy(dtype=np.float32),
        genes=np.array(shared, dtype=str),
        samples=np.array(tcga.index, dtype=str),
        project=np.array(project, dtype=str),
        gse_min_detected=np.float32(gse_min_detected),
    )
    counts = pd.Series(project).value_counts().to_dict()
    logger.info(f"Saved {out}: {tcga.shape[0]} patients ({counts}) × {tcga.shape[1]} genes")


if __name__ == "__main__":
    main()
