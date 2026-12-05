# Code for the paper
#   "Characterizing the Percoll-induced interaction potential of red blood cells
#    from micro- to macro-scale"
#   F. Maurer, K. Korneev, C. Haessig, L. Kaestner, C. Wagner, E. Koos,
#   M. P. Lettinga, A. Darras (submitted to PNAS)
#
# Copyright (c) 2026 Christoph Haessig
# Licensed under the MIT License, see LICENSE.
# SPDX-License-Identifier: MIT
"""
Coordination numbers of red blood cells from 3D Omnipose masks.

For every mask file (3D label image, 0 = background, 1..N = cells):
  1. cell volumes (µm^3) with skimage regionprops, using the voxel size;
  2. remove cells touching the image boundary, keep cells with MIN_VOLUME <= V <= MAX_VOLUME;
  3. coordination number of each accepted cell = number of other accepted cells whose masks touch it
     (face- or edge-adjacent voxels, skimage rag_boundary).

Usage (from the repository root):
  python confocal/coordination_number.py path/to/masks [more/folders ...] [--out confocal/output]
  python confocal/coordination_number.py --help     # all parameters and their defaults
"""

import argparse
import glob
import json
import os
import platform
import re
from importlib.metadata import version, PackageNotFoundError
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import tifffile as tiff
from skimage import graph
from skimage.measure import regionprops


# ---------------------------------------------------------------------------------------------
# Cell centroids, volumes and filtering
# ---------------------------------------------------------------------------------------------
def measure_cells(masks, voxel_size, exclude_boundary=True):
    # Per-cell centroid (µm, Z/Y/X) and volume (µm^3) from a 3D label image.
    #
    # Returns a DataFrame indexed by cell label with columns 'Centroid' (tuple) and 'Volume'.
    props = regionprops(masks, spacing=voxel_size)
    if exclude_boundary:
        # bbox = (z0, y0, x0, z1, y1, x1); z1/y1/x1 are exclusive, so == shape means touching the far face.
        props = [r for r in props
                 if not (r.bbox[0] == 0 or r.bbox[3] == masks.shape[0] or
                         r.bbox[1] == 0 or r.bbox[4] == masks.shape[1] or
                         r.bbox[2] == 0 or r.bbox[5] == masks.shape[2])]
    df = pd.DataFrame({'Centroid': [r.centroid for r in props],
                       'Volume': [r.area for r in props]},
                      index=[r.label for r in props])
    df.index.name = 'Label'
    return df


def apply_volume_filter(df, method='manual', min_volume=60, max_volume=150, mad_k=3.0):
    # Adds boolean column 'size_filter' to df (in place): True = cell accepted for analysis.
    #
    # 'manual': accept min_volume <= V <= max_volume (µm^3, bounds inclusive).
    # 'mad'   : accept |V - median| <= mad_k * MAD, MAD = median(|V - median(V)|).
    # Returns the (lower, upper) volume bounds that were applied.
    volumes = df['Volume']
    if method == 'mad':
        median = volumes.median()
        mad = np.median(np.abs(volumes - median))
        lo, hi = median - mad_k * mad, median + mad_k * mad
    elif method == 'manual':
        lo, hi = min_volume, max_volume
    else:
        raise ValueError(f"Unknown filter method '{method}'. Use 'manual' or 'mad'.")
    df['size_filter'] = volumes.between(lo, hi)
    return float(lo), float(hi)



# ---------------------------------------------------------------------------------------------
# Coordination number from cell contacts
# ---------------------------------------------------------------------------------------------
def contact_graph(masks, accepted_labels):
    # Network of touching cells: nodes = accepted labels, edges = pairs of accepted cells whose masks touch.
    masks = masks.astype(np.int32)
    accepted = set(accepted_labels)
    rag = graph.rag_boundary(masks, masks.astype(float))    # all touching label pairs (connectivity 2)
    touching_pairs = [(n1, n2) for n1, n2 in rag.edges
                      if n1 in accepted and n2 in accepted]
    G = nx.Graph()
    G.add_nodes_from(accepted)
    G.add_edges_from(touching_pairs)
    return G


def coordination_numbers(G):
    # Coordination number (degree) of every cell, as an array in node order, and its mean.
    coord = dict(G.degree())
    coord_array = np.array(list(coord.values()))
    return coord, coord_array, float(np.mean(coord_array))


# ---------------------------------------------------------------------------------------------
# Input / output
# ---------------------------------------------------------------------------------------------
def find_mask_files(folders):
    # All .tif/.tiff files directly in each folder and one subfolder level down.
    files = []
    for d in folders:
        found = sorted(glob.glob(os.path.join(d, "*.tif*")) + glob.glob(os.path.join(d, "*", "*.tif*")))
        if not found:
            print(f"WARNING: no .tif files found in {d}")
        files.extend(found)
    return files


def sample_id(path):
    # File name without extension and stage suffix, e.g. RBC003_IPS00_001_mask.tif -> RBC003_IPS00_001
    stem = re.sub(r"(\.ome)?\.tiff?$", "", os.path.basename(path))
    return re.sub(r"_(mask|masks|segmentation3D)$", "", stem)


def package_versions(packages):
    out = {"python": platform.python_version()}
    for pkg in packages:
        try:
            out[pkg] = version(pkg)
        except PackageNotFoundError:
            out[pkg] = "not installed"
    return out


def add_selection_arguments(p):
    # Cell selection, identical in both scripts (defaults = settings used in the paper).
    p.add_argument("folders", nargs="+", type=Path, help="folder(s) with mask .tif files")
    p.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "output", help="output folder")
    p.add_argument("--voxel-size", type=float, nargs=3, default=[0.2014, 0.1971, 0.1971],
                   metavar=("Z", "Y", "X"), help="voxel size of the masks in µm")
    p.add_argument("--z-min", type=int, default=0, help="first Z slice used")
    p.add_argument("--z-max", type=int, default=None, help="last Z slice (exclusive); default: all")
    p.add_argument("--keep-boundary-cells", action="store_true", help="do not remove cells touching the image boundary")
    p.add_argument("--filter", choices=["manual", "mad"], default="manual", help="volume filter")
    p.add_argument("--min-volume", type=float, default=60, help="µm^3, for --filter manual")
    p.add_argument("--max-volume", type=float, default=150, help="µm^3, for --filter manual")
    p.add_argument("--mad-k", type=float, default=1.5, help="for --filter mad")
    p.add_argument("--no-figures", action="store_true", help="tables only")


def load_and_select(path, a):
    # Load one mask file, measure cells, remove boundary cells, apply the volume filter.
    masks = tiff.imread(path)[a.z_min:a.z_max]
    df = measure_cells(masks, tuple(a.voxel_size), exclude_boundary=not a.keep_boundary_cells)
    vol_lo, vol_hi = apply_volume_filter(df, method=a.filter, min_volume=a.min_volume,
                                         max_volume=a.max_volume, mad_k=a.mad_k)
    return masks, df, df[df["size_filter"]], (vol_lo, vol_hi)


def run_all(a, process_file, name, packages):
    files = find_mask_files(a.folders)
    print(f"{len(files)} mask file(s)")
    a.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for k, f in enumerate(files, 1):
        print(f"[{k}/{len(files)}] {os.path.basename(f)}", flush=True)
        try:
            rows.append({**process_file(f, a), "status": "ok", "error": ""})
        except Exception as e:
            print(f"   FAILED: {e}")
            rows.append({"sample": sample_id(f), "input_file": str(f), "status": "failed", "error": str(e)})
    pd.DataFrame(rows).to_csv(a.out / f"summary_{name}.csv", index=False)
    with open(a.out / f"parameters_{name}.json", "w") as fh:
        json.dump({**vars(a), "package_versions": package_versions(packages)}, fh, indent=2, default=str)
    print(f"Done: {sum(r['status'] == 'ok' for r in rows)}/{len(rows)} files -> {a.out}")


# ---------------------------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------------------------
def process_file(path, a):
    masks, df, df_acc, (vol_lo, vol_hi) = load_and_select(path, a)
    G = contact_graph(masks, df_acc.index)
    coord, _, mean_coord = coordination_numbers(G)
    coord_array = np.array([coord[lbl] for lbl in df_acc.index])     # in label order

    sid = sample_id(path)
    for sub in ("coordination_number", "figures"):
        (a.out / sub).mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"label": df_acc.index, "coordination_number": coord_array}).to_csv(
        a.out / "coordination_number" / f"{sid}_coordination.csv", index=False)
    if not a.no_figures:
        values, counts = np.unique(coord_array, return_counts=True)
        fig, ax = plt.subplots(figsize=(3, 3))
        ax.bar(values, counts, color="#0070BB", edgecolor="black", width=0.4)
        ax.set_xlabel("Coordination number")
        ax.set_ylabel("Number of cells")
        ax.set_xticks(values)
        fig.tight_layout()
        fig.savefig(a.out / "figures" / f"{sid}_coordination.png", dpi=300)
        plt.close(fig)

    return {"sample": sid, "input_file": str(path), "n_cells_non_boundary": len(df),
            "n_cells_accepted": len(df_acc), "volume_bounds_um3": f"{vol_lo:.1f}-{vol_hi:.1f}",
            "n_contacts": G.number_of_edges(), "mean_coordination_number": mean_coord}


def main():
    p = argparse.ArgumentParser(description="Coordination numbers from 3D Omnipose RBC masks.",
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    add_selection_arguments(p)
    run_all(p.parse_args(), process_file, "coordination",
            ("numpy", "pandas", "scikit-image", "tifffile", "networkx", "matplotlib"))


if __name__ == "__main__":
    main()
