# Meniscus (embedding) + FISSURE (clustering) pipeline
# Tools: Alexander Tarashansky, https://github.com/openevidence/meniscus
#                               https://github.com/openevidence/fissure
# Script structure follows run-brisc.py / run.py (Omnibenchmark 0.8.0 API)
# License: MIT (see repository LICENSE)
#
# Sequence (same as the other pipelines): QC metrics -> filter -> feature
# weighting / dispersion -> latent embedding ("PCA") -> clustering at the
# target number of clusters.
#
# Meniscus' public `fit_transform` always runs doublet detection and ambient
# decontamination. We do neither here, so we call its embedding stages
# directly (steps 1-3 of `Meniscus.fit_transform`, meniscus-sc 0.5.2):
#   1. per-batch PCR amplification factor
#   2. pass-1 Anscombe-NB SVD -> micro-states -> conditional EB NB dispersion
#   3. pass-2 Anscombe-NB SVD -> latent Z
# For a single batch, `fit_transform`'s X_meniscus is exactly this Z (the
# doublet weights only enter the cross-batch alignment), so the embedding is
# the same, without the cost of the two steps we skip. These are private
# functions: the env pins meniscus-sc to the version this was written against.
#
# Parameter mapping:
#   n_comp           K_fixed for the pass-2 SVD; 0 = Meniscus' own NB-null K*
#   n_hvg            Meniscus weights every gene (no hard HVG cut); we report
#                    the top n_hvg genes by Meniscus weight in methods_hvgs
#   seed_pca         Meniscus seed (randomized SVD, k-means micro-states)
#   n_neig, seed_knn, seed_graphclust
#                    accepted for parity with the other pipelines but unused:
#                    FISSURE picks its own kNN size (max(6, ceil(2 ln N))) and
#                    is deterministic
#   d_cluster        FISSURE hierarchy cut at true K + d_cluster; FISSURE can
#                    not return more clusters than its certified leaves
#   device           cpu or cuda, for both Meniscus and FISSURE

import sys
import argparse
import json
import time

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch

import meniscus
import fissure
from meniscus._spectral import (
    csr_to_coo_tensors,
    estimate_batch_pcr_factor,
    anscombe_nb_svd,
    estimate_conditional_eb_dispersion_from_clusters,
    _anscombe_nb_stats,
)
from meniscus._alignment import fast_kmeans_anchors
from fissure import Fissure

# Parse command line arguments
parser = argparse.ArgumentParser(description="Meniscus + FISSURE single-cell analysis pipeline")

# dummy args (old api)
parser.add_argument("--output_dir", "-o", type=str, required=True, help="Output directory")
parser.add_argument("--name", "-n", type=str, required=True, help="Dataset name")

# inputs
parser.add_argument("--data_h5ad", dest="data_h5ad", type=str, required=True, help="Input h5ad file")
parser.add_argument("--data_clusters_truth_num", dest="data_clusters_truth_num", type=str,
                    required=True, help="input true number of clusters path")

# parameters
parser.add_argument("--method_name", type=str, choices=["meniscus"], default="meniscus", help="Method to run")
parser.add_argument("--d_cluster", type=int, default=0, help="delta to true number of clusters")
parser.add_argument("--seed_pca", type=int, default=0, help="Meniscus seed (randomized SVD, micro-states)")
parser.add_argument("--seed_knn", type=int, help="unused: FISSURE kNN is deterministic")
parser.add_argument("--seed_graphclust", type=int, help="unused: FISSURE clustering is deterministic")
parser.add_argument("--n_comp", type=int, default=30,
                    help="number of latent components (0 = Meniscus' automatic K*)")
parser.add_argument("--n_neig", type=int, help="unused: FISSURE sets its own kNN size")
parser.add_argument("--n_hvg", type=int, default=1000,
                    help="number of top-weighted genes to report (Meniscus uses soft weights on all genes)")
parser.add_argument("--filter", type=str, choices=["manual"], default="manual",
                    help="filtering strategy (manual uses suggested cutoffs)")
parser.add_argument("--device", type=str, choices=["cpu", "cuda"], default="cpu",
                    help="compute device for Meniscus and FISSURE")

def key_path(s):
    key, sep, path = s.partition("=")  # splits on the first "=" only
    if not sep or not key or not path:
        raise argparse.ArgumentTypeError(f"expected key=path, got {s!r}")
    return key, path

parser.add_argument("--output", type=key_path, action="append", default=[],
                    help="key=pair list of outputs")
args, _ = parser.parse_known_args()
outputs = dict(args.output)


# Logging
print(f"Full command: {' '.join(sys.argv)}")
for k in ("method_name", "d_cluster", "n_comp", "n_neig", "n_hvg", "seed_pca",
          "seed_knn", "seed_graphclust", "filter", "device"):
    print(f"  {k}: {getattr(args, k)}")
print(f"  meniscus {meniscus.__version__}, fissure {fissure.__version__}, torch {torch.__version__}")

for key, path in outputs.items():
    print(f"[outputs] {key}: {path}")

if args.device == "cuda" and not torch.cuda.is_available():
    sys.exit("--device cuda requested, but PyTorch has no CUDA device available")
device = torch.device(args.device)

# time object to store time involved (in seconds) in each step
timings: dict[str, float | None] = {
    "gpu_load": None,
    "find_mit_gene": None,
    "filter": None,
    "normalization": None,
    "hvg": None,
    "scaling": None,
    "pca": None,
    "t_sne": None,
    "umap": None,
    "louvain": None,
    "leiden": None,
}

clustering_info: dict[str, dict] = {
    "resolutions": {
        "louvain": None,
        "leiden": None,
    },
    "num_runs": {
        "louvain": None,
        "leiden": None,
    },
}


def sync():
    if device.type == "cuda":
        torch.cuda.synchronize()


def timed(key, fn):
    """Run fn(), store elapsed seconds in timings[key], return the result."""
    sync()
    start = time.perf_counter()
    result = fn()
    sync()
    timings[key] = time.perf_counter() - start
    return result


# GPU context initialisation (cuda only)
if device.type == "cuda":
    timed("gpu_load", lambda: torch.zeros(1, device=device))
    print(f"  GPU: {torch.cuda.get_device_name(device)}")

# data ####
adata = ad.read_h5ad(args.data_h5ad)
adata.var_names_make_unique()
with open(args.data_clusters_truth_num, "r") as f:
    clusters_truth_num = int(f.read())
n_cluster = clusters_truth_num + args.d_cluster
print("after loading:", adata.shape)


# QC metrics (mitochondrial fraction, genes and counts per cell) ####
def qc_metrics(adata):
    X = sp.csr_matrix(adata.X)
    mt = np.asarray(adata.var_names.str.startswith("MT-"))
    total = np.asarray(X.sum(axis=1)).ravel()
    adata.obs["n_genes_by_counts"] = np.diff(X.indptr)
    adata.obs["total_counts"] = total
    adata.obs["pct_counts_mt"] = (
        100 * np.asarray(X[:, mt].sum(axis=1)).ravel() / np.maximum(total, 1)
    )
    return adata

adata = timed("find_mit_gene", lambda: qc_metrics(adata))


# filtering: same cutoffs and order as the scanpy pipeline ####
def qc_filter(adata):
    qc = pd.DataFrame(adata.uns["qc_thresholds"]).set_index("metric")
    obs = adata.obs
    keep = np.ones(adata.n_obs, dtype=bool)
    # a missing (NA) threshold means no cut on that side
    for col, metric, side in (("n_genes_by_counts", "nFeature", "min"),
                              ("n_genes_by_counts", "nFeature", "max"),
                              ("total_counts", "nCount", "max")):
        t = qc.loc[metric, side]
        if pd.notna(t):
            keep &= (obs[col] >= t) if side == "min" else (obs[col] <= t)
    t = qc.loc["percent.mt", "max"]
    if pd.notna(t):
        keep &= obs["pct_counts_mt"] < t
    adata = adata[keep].copy()
    # genes in >= 3 cells (sc.pp.filter_genes(min_cells=3))
    X = sp.csr_matrix(adata.X)
    adata = adata[:, np.asarray((X > 0).sum(axis=0)).ravel() >= 3].copy()
    return adata

if args.filter == "manual":
    adata = timed("filter", lambda: qc_filter(adata))
print("after filtering:", adata.shape)


# Meniscus embedding (no doublets, no ambient decontamination) ####
X_csr = sp.csr_matrix(adata.X, dtype=np.float32)
X_csr.sum_duplicates()
X_csr.eliminate_zeros()
N, G = X_csr.shape
B = 1
b_idx = torch.zeros(N, dtype=torch.long, device=device)
row, col, val_raw = csr_to_coo_tensors(X_csr, device)


def dispersion():
    """Steps 1-2: PCR factor, pass-1 SVD, micro-states, conditional EB dispersion."""
    phi_b = estimate_batch_pcr_factor(row, col, val_raw, b_idx, B, N, G)
    val_eff = val_raw / phi_b[b_idx[row.long()]]
    th_init = torch.full((G,), 10.0, dtype=torch.float32, device=device)
    p1 = anscombe_nb_svd(row, col, val_eff, b_idx, B, N, G, th_init,
                         compute_null=False, K_fixed=30, seed=args.seed_pca)
    M_micro = max(2, min(48, int(round(np.sqrt(N) * 0.5))))
    state_idx = fast_kmeans_anchors(p1["Z"], M_micro, seed=args.seed_pca)
    M = int(state_idx.max().item()) + 1
    theta_g = estimate_conditional_eb_dispersion_from_clusters(
        row, col, val_eff, state_idx, b_idx, p1["L"], M, B, G)
    return val_eff, theta_g

val_eff, theta_g = timed("normalization", dispersion)

K_fixed = args.n_comp if args.n_comp > 0 else None
spec = timed("pca", lambda: anscombe_nb_svd(
    row, col, val_eff, b_idx, B, N, G, theta_g,
    compute_null=K_fixed is None, K_fixed=K_fixed, seed=args.seed_pca))
Z = spec["Z"].detach().cpu().numpy().astype(np.float32)
print(f"Meniscus: K* = {spec['K_star']}, n_selected_genes = {spec['n_selected_genes']}")


# gene ranking: Meniscus' excess-dispersion weight on the variance-standardised
# scale (w_g * sqrt(v_tot)); reported as the "HVGs" ####
def rank_genes():
    _, _, v_tot, _, _, _ = _anscombe_nb_stats(row, col, val_eff, b_idx, B, N, G, spec["th_med"])
    w = (spec["w_g"] * torch.sqrt(v_tot.clamp(min=1e-6))).detach().cpu().numpy()
    order = np.argsort(-w, kind="stable")
    return adata.var_names[order[w[order] > 0][: args.n_hvg]]

hvgs = timed("hvg", rank_genes)


# FISSURE clustering, cut at n_cluster ####
def cluster():
    model = Fissure(device=args.device).fit(Z)
    return model, model.cut(n_cluster)

model, labels = timed("leiden", cluster)
k_cut = len(np.unique(labels))
print(f"FISSURE: {model.n_clusters_} certified leaf clusters; cut to {k_cut} (target {n_cluster})")
if k_cut < n_cluster:
    print(f"WARNING: target {n_cluster} exceeds FISSURE's {model.n_clusters_} leaves")
clustering_info["num_runs"]["leiden"] = 1
clustering_info["fissure"] = {
    "n_leaf_clusters": int(model.n_clusters_),
    "n_clusters_target": int(n_cluster),
    "n_clusters_cut": int(k_cut),
}
clustering_info["meniscus"] = {
    "K_star": int(spec["K_star"]),
    "n_selected_genes": int(spec["n_selected_genes"]),
}

# Save timings as JSON
with open(outputs["methods_timings"], "w") as f:
    json.dump(timings, f, indent=2)

# Save clustering metadata as JSON
with open(outputs["methods_clustering_info"], "w") as f:
    json.dump(clustering_info, f, indent=2)

# Save cluster assignments as TSV
# hack (as in run-brisc.py): one clustering, written to both columns
lab = pd.Series(labels, index=adata.obs_names).astype(str)
pd.DataFrame({"cell_id": adata.obs_names, "leiden": lab.values, "louvain": lab.values}).to_csv(
    outputs["methods_clusters"], sep="\t", index=False)

pd.Series(hvgs).to_csv(outputs["methods_hvgs"], sep="\t", index=False, header=False)

# Save latent coordinates as TSV (in the PCA slot, as the metrics expect)
pca_df = pd.DataFrame(Z, index=adata.obs_names,
                      columns=[f"PC{i + 1}" for i in range(Z.shape[1])])
pca_df.to_csv(outputs["methods_pca"], sep="\t", index=True, index_label="cell_id")
