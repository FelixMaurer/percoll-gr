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
"""SI Figure S13: width of the measured and simulated spectra.

(a) concentration C of the whole column, (b) C of 16 mm windows, (c) number of maxima;
measured (filled), model at the closure drive, 75 min (open), Ref. maurer2025band (triangles).
Writes figures/figureS_width.pdf.
"""
import os, sys
from paths import ROOT, DATA, DERIVED, OUT  # noqa: F401
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.dont_write_bytecode = True
import figstyle as fs
import spectra_compare as SC
import spectra_width as SW
from matplotlib.lines import Line2D

D = SW.load()


def eb(ax, x, v, mid, mf, col, hair):
    e = ax.errorbar(x, mid, yerr=[[mid - v[0]], [v[1] - mid]], fmt="o", ms=4, mfc=mf, mec="k" if mf != "white" else col,
                    mew=0.5 if mf != "white" else 1.0, ecolor="k" if mf != "white" else col, capsize=1.2, elinewidth=0.6, zorder=3)
    if hair and mf == "white":
        SC.outline(e)


def dots(ax, kind):
    for i, d in enumerate(D):
        c = SC.cmap(SC.norm(d["ips"])); hair = d["ips"] == 90
        if kind == "L":
            for x, v, mf in ((i - 0.15, d["L_m"], c), (i + 0.15, d["L_s"], "white")):
                q1, q2, q3 = np.percentile(v, [25, 50, 75]); eb(ax, x, (q1, q3), q2, mf, c, hair)
            continue
        vm, vs, vp = d[kind + "_m"].astype(float), d[kind + "_s"].astype(float), d[kind + "_p"]
        eb(ax, i - 0.18, (vm.min(), vm.max()), np.median(vm), c, c, hair)
        eb(ax, i, (vs.min(), vs.max()), np.median(vs), "white", c, hair)
        if vp is not None:
            ax.plot(i + 0.18, vp, "^", ms=4, mfc="white", mec=SC.CPUB, mew=1.0, zorder=3)
    ax.set_xticks(range(5)); ax.set_xticklabels(["%d/%d" % (d["ips"], d["psi"]) for d in D]); ax.set_xlim(-0.55, 4.55)
    ax.set_xlabel(r"IPS/$\langle\psi\rangle$ (\%)")


def draw(fig):
    W = 0.25; X0 = 0.075; G = 0.085; axs = [fig.add_axes([X0 + i * (W + G), 0.19, W, 0.62]) for i in range(3)]
    dots(axs[0], "C"); axs[0].set_ylim(0, 1.05); axs[0].set_ylabel(r"$C$")
    dots(axs[1], "L"); axs[1].set_ylim(0, 1.05); axs[1].set_ylabel(r"$C$, 16 mm windows")
    dots(axs[2], "N"); axs[2].set_ylim(0, 6.6); axs[2].set_yticks(range(0, 7)); axs[2].set_ylabel("maxima")
    h = [Line2D([], [], ls="", marker="o", ms=4, mfc="0.5", mec="k", mew=0.5, label="exp."),
         Line2D([], [], ls="", marker="o", ms=4, mfc="white", mec="0.5", mew=1.0, label="model"),
         Line2D([], [], ls="", marker="^", ms=4, mfc="white", mec=SC.CPUB, mew=1.0, label=SC.REF)]
    fig.legend(handles=h, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.0), columnspacing=1.5, handletextpad=0.2)
    return {k: [a] for k, a in zip("abc", axs)}, dict(rows=[["a", "b", "c"]])


if __name__ == "__main__":
    fs.set_style()
    r = fs.build(draw, os.path.join(OUT, "figureS_width.pdf"), print_width_in=fs.TEXTWIDTH, height_in=1.9)
    print("problems:", r.get("problems") if isinstance(r, dict) else r)
