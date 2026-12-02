#!/usr/bin/env python3
# Code for the paper
#   "Characterizing the Percoll-induced interaction potential of red blood cells
#    from micro- to macro-scale"
#   F. Maurer, K. Korneev, C. Haessig, L. Kaestner, C. Wagner, E. Koos,
#   M. P. Lettinga, A. Darras (submitted to PNAS)
#
# Copyright (c) 2026 Felix Maurer
# Licensed under the MIT License, see LICENSE.
# SPDX-License-Identifier: MIT
"""The general state map of RBC suspensions at rest (Fig. 6A).

Four regimes (stable sol, cluster fluid, porous erythrogel, dense erythrogel), the
thermal crossover, the percolation threshold (gel point), the packing limit, and three
paths through the map (depletant concentration, drying, ESR), after Trappe et al.,
Nature 411, 772 (2001).  Schematic axes without ticks: x = 0..XS (volume fraction),
y = 0..1 (attraction), equal aspect so the cell glyphs keep their shape.
"""
import numpy as np
import matplotlib.transforms as mtrans
from matplotlib.patches import FancyBboxPatch, Circle, Polygon, FancyArrowPatch
import sys
import figstyle as fs

PT = fs.PT
XS = 1.95
RBC, RBC_E, RBC_L = "#c0392b", "#7b1d14", "#e2786c"
C_SOL, C_FLUID, C_GEL = "#eaf4fa", "#fcf4ea", "#f9e2e2"
C_INF, C_DRY, C_ESR = "#7d3c98", "#1f3a93", "0.30"
C_PATH = "0.10"
NET_S, NET_C, NET_D = 0.85, (0.94, 0.70), (0.045, -0.012)
XB, YB0, YB1, YL = 0.22, 0.50, 0.76, (0.56, 0.70)
YT = 0.19                       # thermal crossover
XP = 1.80                       # packing limit


def perc(x):
    return YT + 0.02 + 0.09 / (x - 0.36)


def _disc_edge(ax, x, y, ang, t=0.020, h=0.090, z=5):
    """a cell seen edge-on: a rounded slab of thickness t and diameter h, rotated by ang"""
    p = FancyBboxPatch((x - t / 2, y - h / 2), t, h, boxstyle="round,pad=0,rounding_size=%g" % (t / 2),
                       fc=RBC, ec=RBC_E, lw=0.35, zorder=z)
    p.set_transform(mtrans.Affine2D().rotate_deg_around(x, y, ang) + ax.transData)
    ax.add_patch(p)


def rouleau(ax, x, y, n, ang, step=0.024, **kw):
    """n cells stacked face to face; the stack axis points along ang (deg)"""
    d = np.array([np.cos(np.radians(ang)), np.sin(np.radians(ang))])
    for k in range(n):
        p = np.array([x, y]) + (k - (n - 1) / 2) * step * d
        _disc_edge(ax, p[0], p[1], ang, **kw)


def singlet(ax, x, y, r=0.032):
    ax.add_patch(Circle((x, y), r, fc=RBC, ec=RBC_E, lw=0.35, zorder=5))
    ax.add_patch(Circle((x, y), 0.45 * r, fc=RBC_L, lw=0, zorder=6))


def _arrow(ax, p0, p1, col, both=False, lw=1.1):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="<|-|>" if both else "-|>", mutation_scale=8,
                                 color=col, lw=lw, shrinkA=0, shrinkB=0, zorder=8))


def draw(ax):
    ax.set_xlim(0, XS); ax.set_ylim(0, 1.0); ax.set_aspect("equal")
    # regions
    x = np.linspace(0.46, XP, 400); y = np.minimum(perc(x), 1.0)
    ax.add_patch(Polygon([[0, 0], [XS, 0], [XS, YT], [0, YT]], fc=C_SOL, lw=0, zorder=0))
    ax.add_patch(Polygon([[0, YT], [XS, YT], [XS, 1], [0, 1]], fc=C_FLUID, lw=0, zorder=0))
    ax.add_patch(Polygon(np.c_[np.r_[x, XS, XS, x[0]], np.r_[y, y[-1], 1, 1]], fc=C_GEL, lw=0, zorder=0))
    ax.add_patch(Polygon([[XP, 0], [XS, 0], [XS, 1], [XP, 1]], fc="0.93", lw=0, zorder=1))
    ax.plot(x, y, color=RBC_E, lw=1.0, ls=(0, (5, 2.5)), zorder=3)
    ax.plot([0, XP], [YT, YT], color="0.45", lw=0.7, ls=":", zorder=3)
    ax.plot([XP, XP], [0, 1], color="0.35", lw=0.8, zorder=3)

    # regime names and sub-labels
    def name(x, y, a, b, col="0.10", ha="center"):
        ax.text(x, y, r"\textbf{%s}" % a, fontsize=PT["annot"], ha=ha, va="bottom", color=col, zorder=9)
        ax.text(x, y - 0.012, b, fontsize=PT["small"], ha=ha, va="top", color="0.35", zorder=9)
    name(0.30, 0.065, "stable sol", "single cells")
    name(0.295, 0.935, "cluster fluid", "finite rouleaux")
    name(1.05, 0.935, "porous erythrogel", "spanning network")
    name(1.55, 0.585, "dense erythrogel", "nematic packing")
    ax.text(XP + 0.075, 0.55, "packing limit", rotation=90, fontsize=PT["small"], ha="center", va="center",
            color="0.30", zorder=9)
    ax.text(0.17, YT + 0.012, "thermal crossover", fontsize=PT["small"], ha="left", va="bottom", color="0.40",
            zorder=9)
    xl = 1.30
    ang = np.degrees(np.arctan2(perc(xl + 0.01) - perc(xl - 0.01), 0.02))
    ax.text(xl, perc(xl) + 0.028, "percolation threshold", rotation=ang, rotation_mode="anchor",
            fontsize=PT["small"], ha="left", va="bottom", color=RBC_E, zorder=9)

    # microstructure
    # sol: single cells whose number density grows to the right, as the volume fraction does
    for xx, yy in sol_cells():
        singlet(ax, xx, yy, r=0.026)
    for (xx, yy, n, a) in [(0.36, 0.80, 4, 100), (0.36, 0.515, 3, 30)]:
        rouleau(ax, xx, yy, n, a)
    # porous network: chains of stacked cells joined at branch points
    nodes = {"a": (0.70, 0.54), "b": (0.90, 0.67), "c": (1.13, 0.57), "d": (0.86, 0.85), "e": (1.22, 0.80),
             "f": (0.66, 0.76)}
    nodes = {k: (NET_C[0] + NET_S * (x - NET_C[0]) + NET_D[0], NET_C[1] + NET_S * (y - NET_C[1]) + NET_D[1])
             for k, (x, y) in nodes.items()}
    for u, v in [("a", "b"), ("b", "c"), ("b", "d"), ("c", "e"), ("d", "f")]:
        (x0, y0), (x1, y1) = nodes[u], nodes[v]
        L = np.hypot(x1 - x0, y1 - y0); n = max(int(round(L / (0.026 * NET_S))) - 1, 2)
        rouleau(ax, 0.5 * (x0 + x1), 0.5 * (y0 + y1), n, np.degrees(np.arctan2(y1 - y0, x1 - x0)),
                step=0.026 * NET_S, h=0.075 * NET_S, t=0.020 * NET_S)
    # dense packing: aligned stacks, and one tilted domain
    for j in range(4):
        rouleau(ax, 1.60, 0.68 + 0.055 * j, 7, 0, step=0.022, h=0.050)
    for j in range(2):
        rouleau(ax, 1.36 - 0.035 * j, 0.68 + 0.042 * j, 5, 40, step=0.022, h=0.050)

    # paths through the map
    _arrow(ax, (0.47, 0.25), (0.47, 0.47), C_INF)
    ax.text(0.495, 0.405, r"\textbf{depletant}", fontsize=PT["small"], ha="left", va="center", color=C_INF,
            zorder=9)
    ax.text(0.495, 0.363, r"\textbf{concentration}", fontsize=PT["small"], ha="left", va="center", color=C_INF,
            zorder=9)
    ax.text(0.495, 0.318, "(e.g., Percoll)", fontsize=PT["small"], ha="left", va="center", color=C_INF, zorder=9)
    paths(ax)
    # schematic axes
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_xlabel(r"volume fraction $\varphi$")
    ax.set_ylabel(r"attraction")
    return ax


def confocal_box():
    """(x0, y0, x1, y1) of the box around the network glyph"""
    return (0.695, 0.515, 1.27, 0.862)


def sol_cells(r=0.026, x0=0.45, x1=1.77, rows=(0.040, 0.150, 0.095), dx_min=0.0186):
    """number density rising linearly with x, from zero at x0 to close packing (three staggered rows) at x1:
    cumulative count N(x) = n_max (x - x0)^2 / (2 (x1 - x0)), n_max = 1/dx_min, cells alternating between the rows"""
    n_max = 1.0 / dx_min; pts = []; k = 1
    while True:
        x = x0 + np.sqrt(2.0 * k * (x1 - x0) / n_max)
        if x > x1:
            break
        pts.append((x, rows[k % len(rows)])); k += 1
    return pts


def _path(ax, x0, y, xl, xr, name, left, right, bg, xr_label=None):
    """start point, arrows to both sides with t written on them, destination labels above the tips"""
    for xe in (xl, xr):
        _arrow(ax, (x0 + np.sign(xe - x0) * 0.012, y), (xe, y), C_PATH, lw=0.9)
        ax.text(0.5 * (x0 + xe), y, r"$t$", fontsize=PT["small"], ha="center", va="center", color=C_PATH, zorder=10,
                bbox=dict(boxstyle="square,pad=0.08", fc=bg, ec="none"))
    ax.plot(x0, y, "o", ms=3.8, color=C_PATH, zorder=11)
    ax.text(x0, y - 0.018, r"\textbf{%s}" % name, fontsize=PT["small"], ha="center", va="top", color=C_PATH, zorder=10)
    ax.text(xl + 0.005, y + 0.016, left, fontsize=PT["small"], ha="left", va="bottom", color=C_PATH, zorder=10)
    ax.text(xr - 0.005 if xr_label is None else xr_label, y + 0.016, right, fontsize=PT["small"], ha="right", va="bottom", color=C_PATH, zorder=10)


def paths(ax):
    """band formation (dilute, after sorting in the gradient) and erythrocyte sedimentation (ESR)"""
    _path(ax, 0.22, 0.63, 0.04, 0.685, "banding", "gaps", "bands", C_FLUID, xr_label=0.535)
    _path(ax, 1.55, 0.452, 1.28, 1.76, "ESR", "supernatant", "RBCs", C_GEL)


def band_path(ax):
    """a band sample.  Loaded at <psi> (dot); sorting in the self-forming Percoll gradient spreads the
    column over a range of local Percoll concentration, hence of attraction (vertical arrow); bands then
    raise the local volume fraction into the gel and the gaps between them lower it (horizontal arrows)."""
    _arrow(ax, (XB, YB0), (XB, YB1), C_PATH, both=True, lw=0.9)
    for y in YL:
        _arrow(ax, (XB + 0.012, y), (0.665, y), C_PATH, lw=0.9)
        _arrow(ax, (XB - 0.012, y), (0.055, y), C_PATH, lw=0.9)
    ax.plot(XB, 0.5 * (YL[0] + YL[1]), "o", ms=3.8, color=C_PATH, zorder=9)
    ax.text(XB + 0.03, 0.5 * (YL[0] + YL[1]), "loading", fontsize=PT["small"], ha="left", va="center", color=C_PATH, zorder=9)
    ax.text(XB, YB0 - 0.012, "sorting", fontsize=PT["small"], ha="center", va="top", color=C_PATH, zorder=9)
    ax.text(0.40, YL[1] + 0.012, "bands", fontsize=PT["small"], ha="center", va="bottom", color=C_PATH, zorder=9)
    ax.text(0.12, YL[1] + 0.012, "gaps", fontsize=PT["small"], ha="center", va="bottom", color=C_PATH, zorder=9)

