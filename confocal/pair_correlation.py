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
Pair correlation function g(r) of red blood cells from 3D Omnipose masks.

For every mask file (3D label image, 0 = background, 1..N = cells):
  1. cell centroids (µm) and volumes (µm^3) with skimage regionprops, using the voxel size;
  2. remove cells touching the image boundary, keep cells with MIN_VOLUME <= V <= MAX_VOLUME;
  3. g(r) of the accepted centroids, edge-corrected: each shell volume is the part inside the
     bounding box of the centroids (analytic + Gauss-Legendre), number density rho = N / V_box.

Usage (from the repository root):
  python confocal/pair_correlation.py path/to/masks [more/folders ...] [--out confocal/output]
  python confocal/pair_correlation.py --help        # all parameters and their defaults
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
import numpy as np
import pandas as pd
import tifffile as tiff
from numpy.polynomial.legendre import leggauss
from scipy.spatial.distance import cdist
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
# Pair correlation function g(r) with exact edge correction
#   g(r_k) = 1/N sum_i n_i(r_k) / (rho V_i(r_k)),  rho = N / V_box,
#   V_box = bounding box of the accepted centroids, V_i = part of the shell [r_k, r_k+dr) inside the box.
# ---------------------------------------------------------------------------------------------
def _S_primitive(y, cy, s):
    # Antiderivative of sqrt(s^2 - (y - cy)^2) with respect to y.
    # The argument of sqrt/arcsin is clipped to avoid NaNs from rounding at the circle's edge.
    t = (y - cy)
    arg = np.clip(s*s - t*t, 0.0, None)
    root = np.sqrt(arg)
    asinn = np.clip(t / (s if s > 0 else 1.0), -1.0, 1.0)
    return 0.5 * (t * root + s*s * np.arcsin(asinn))


def circle_rectangle_intersection_area(cy, cz, s, y0, y1, z0, z1):
    # Exact area of the intersection of the circle (centre (cy, cz), radius s)
    # with the rectangle [y0, y1] x [z0, z1].
    #
    # Area = integral over y of the chord length inside [z0, z1]. The y-range is split at the
    # points where the circle crosses z = z0 or z = z1; on each piece the chord is either the full
    # circle chord, the full rectangle height, or clipped on one side, and is integrated analytically.
    if s <= 0:
        return 0.0

    # y-range where both circle and rectangle exist
    ya = max(y0, cy - s)
    yb = min(y1, cy + s)
    if ya >= yb:
        return 0.0

    # Split points: ends of the y-range plus y-values where the circle meets z0 or z1
    crits = [ya, yb]
    for z_edge in (z0, z1):
        dz = z_edge - cz
        if abs(dz) < s:
            dy = np.sqrt(max(0.0, s*s - dz*dz))
            crits.append(cy - dy)
            crits.append(cy + dy)
    crits = np.array(crits)
    crits = np.unique(crits)
    crits = np.clip(crits, ya, yb)
    crits.sort()

    total = 0.0
    for k in range(len(crits)-1):
        y_a = crits[k]
        y_b = crits[k+1]
        if y_b <= y_a:
            continue
        # Classify this piece using its midpoint
        y_mid = 0.5 * (y_a + y_b)
        t = y_mid - cy
        rad2 = s*s - t*t
        if rad2 <= 0:
            continue
        z_half = np.sqrt(rad2)
        z_left = cz - z_half
        z_right = cz + z_half

        if z_left >= z0 and z_right <= z1:
            # chord entirely inside [z0, z1]: length 2*sqrt(s^2 - (y-cy)^2)
            integral_s = _S_primitive(y_b, cy, s) - _S_primitive(y_a, cy, s)
            total += 2.0 * integral_s
        elif z_left <= z0 and z_right >= z1:
            # chord covers the whole rectangle height: length z1 - z0
            total += (z1 - z0) * (y_b - y_a)
        else:
            if z_left < z0 and z_right > z0 and z_right <= z1:
                # clipped below: length (cz - z0) + sqrt(...)
                integral_s = _S_primitive(y_b, cy, s) - _S_primitive(y_a, cy, s)
                total += (cz - z0) * (y_b - y_a) + integral_s
            elif z_left >= z0 and z_left < z1 and z_right > z1:
                # clipped above: length (z1 - cz) + sqrt(...)
                integral_s = _S_primitive(y_b, cy, s) - _S_primitive(y_a, cy, s)
                total += (z1 - cz) * (y_b - y_a) + integral_s
            # otherwise: no overlap on this piece

    return total


def sphere_box_intersection_volume(center, box_min, box_max, r, n_quad=120):
    # Volume of the sphere (center, radius r) inside the box [box_min, box_max]:
    # integral over the first axis of the cross-section area inside the box,
    # using n_quad-point Gauss-Legendre quadrature.
    if r <= 0:
        return 0.0

    cx, cy, cz = center
    x_lo = max(box_min[0], cx - r)
    x_hi = min(box_max[0], cx + r)
    if x_lo >= x_hi:
        return 0.0

    # Gauss-Legendre nodes/weights mapped from [-1, 1] to [x_lo, x_hi]
    xs, ws = leggauss(n_quad)
    xm = 0.5 * (x_hi + x_lo)
    xr = 0.5 * (x_hi - x_lo)
    x_nodes = xm + xr * xs
    weights = ws * xr

    y0, y1 = box_min[1], box_max[1]
    z0, z1 = box_min[2], box_max[2]

    areas = np.empty_like(x_nodes)
    for i, x in enumerate(x_nodes):
        s2 = r*r - (x - cx)**2            # squared radius of the cross-section at x
        if s2 <= 0.0:
            areas[i] = 0.0
        else:
            areas[i] = circle_rectangle_intersection_area(cy, cz, np.sqrt(s2), y0, y1, z0, z1)

    return float(np.sum(weights * areas))


def shell_volume_in_box(center, box_min, box_max, r_inner, r_outer, n_quad=20):
    # Volume of the spherical shell r_inner <= |x - center| < r_outer inside the box.
    if r_outer <= 0 or r_outer <= r_inner:
        return 0.0
    V_out = sphere_box_intersection_volume(center, box_min, box_max, r_outer, n_quad=n_quad)
    V_in = sphere_box_intersection_volume(center, box_min, box_max, r_inner, n_quad=n_quad) if r_inner > 0 else 0.0
    return max(0.0, V_out - V_in)


def pair_correlation_3d(positions, r_max, dr, n_quad=20, verbose=False):
    # Edge-corrected radial pair correlation function g(r) of 3D points.
    #
    # positions : (N, 3) array in µm.  r_max, dr : µm.
    # Returns r_centers (bin centres, µm), g_r, and a dict with the window used.
    coords = np.asarray(positions, dtype=float)
    N = len(coords)
    if N < 2:
        raise ValueError("Need at least two particles to compute g(r).")

    dist_matrix = cdist(coords, coords)
    np.fill_diagonal(dist_matrix, np.nan)          # exclude self-distances

    bins = np.arange(0, r_max + dr, dr)
    r_centers = 0.5 * (bins[:-1] + bins[1:])

    # Observation window = bounding box of the centroids
    box_min, box_max = np.min(coords, axis=0), np.max(coords, axis=0)
    vol_box = np.prod(box_max - box_min)
    number_density = N / vol_box

    shell_volumes_full = (4.0/3.0) * np.pi * (bins[1:]**3 - bins[:-1]**3)

    g_all = np.zeros((N, len(r_centers)))
    for i, center in enumerate(coords):
        if verbose and (i % 100 == 0 or i == N - 1):
            print(f"   g(r): particle {i+1}/{N}")
        dists = dist_matrix[i, :]
        dists = dists[~np.isnan(dists)]
        counts, _ = np.histogram(dists, bins=bins)

        shell_volumes_in = np.empty_like(r_centers)
        for j, (r1, r2) in enumerate(zip(bins[:-1], bins[1:])):
            if np.all(center - r2 >= box_min) and np.all(center + r2 <= box_max):
                shell_volumes_in[j] = shell_volumes_full[j]      # shell fully inside the box
            else:
                shell_volumes_in[j] = shell_volume_in_box(center, box_min, box_max, r1, r2, n_quad=n_quad)
            if shell_volumes_in[j] <= 0:
                shell_volumes_in[j] = np.nan                      # shell entirely outside: skip in average

        g_all[i, :] = counts / (number_density * shell_volumes_in)

    g_r = np.nanmean(g_all, axis=0)                 # average over reference cells
    window = {"box_min_um": box_min.tolist(), "box_max_um": box_max.tolist(),
              "box_volume_um3": float(vol_box), "number_density_per_um3": float(number_density)}
    return r_centers, g_r, window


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
    centroids = np.array(df_acc["Centroid"].tolist())
    r, g_r, window = pair_correlation_3d(centroids, r_max=a.r_max, dr=a.dr, n_quad=a.n_quad)

    sid = sample_id(path)
    for sub in ("pair_correlation", "centroids", "figures"):
        (a.out / sub).mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"r_um": r, "g_r": g_r}).to_csv(a.out / "pair_correlation" / f"{sid}_gr.csv", index=False)
    cen = np.array(df["Centroid"].tolist()).reshape(-1, 3)
    pd.DataFrame({"label": df.index, "z_um": cen[:, 0], "y_um": cen[:, 1], "x_um": cen[:, 2],
                  "volume_um3": df["Volume"].to_numpy(), "accepted": df["size_filter"].to_numpy()}
                 ).to_csv(a.out / "centroids" / f"{sid}_centroids.csv", index=False)
    if not a.no_figures:
        fig, ax = plt.subplots(figsize=(6, 2.5))
        ax.plot(r, g_r, color="blue", lw=2)
        ax.axhline(1, color="red", ls="--", lw=1)
        ax.set_xlabel(r"$r$ [$\mu$m]")
        ax.set_ylabel(r"$g(r)$")
        fig.tight_layout()
        fig.savefig(a.out / "figures" / f"{sid}_gr.png", dpi=300)
        plt.close(fig)

    return {"sample": sid, "input_file": str(path), "n_cells_non_boundary": len(df),
            "n_cells_accepted": len(df_acc), "volume_bounds_um3": f"{vol_lo:.1f}-{vol_hi:.1f}",
            "box_volume_um3": window["box_volume_um3"],
            "number_density_per_um3": window["number_density_per_um3"]}


def main():
    p = argparse.ArgumentParser(description="g(r) from 3D Omnipose RBC masks.",
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    add_selection_arguments(p)
    p.add_argument("--r-max", type=float, default=30.0, help="largest r in µm")
    p.add_argument("--dr", type=float, default=0.2, help="bin width in µm")
    p.add_argument("--n-quad", type=int, default=20, help="Gauss-Legendre nodes for the edge correction")
    run_all(p.parse_args(), process_file, "gr",
            ("numpy", "scipy", "pandas", "scikit-image", "tifffile", "matplotlib"))


if __name__ == "__main__":
    main()
