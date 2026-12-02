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
"""Fig. 4 (single column): the growth rate as a competition of two terms.

Drawn from main Eq. (growth) in the solver's units (growth.py), for two measured
drives at ell = 270 um: a weak one (hematocrit 20 %, IPS 40 %, E_int = 14.0 aJ) and
a strong one (hematocrit 20 %, IPS 80 %, E_int = 38.3 aJ).  The drive and the
stiffness term are drawn for the strong drive only.  Words and symbols only, no
formulas (figure rule).
"""
import os, sys
from paths import ROOT, DATA, DERIVED, OUT  # noqa: F401
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import figstyle as fs
import growth as g

HERE = os.path.dirname(os.path.abspath(__file__))
E_WEAK, E_STRONG = 14.0, 38.3
RED, BLUE, GREEN, GREY = "#C0392B", "#2E6DA4", "#3A8E3A", "0.55"


def draw(fig):
    ax = fig.add_axes([0.16, 0.17, 0.80, 0.78])
    k = np.linspace(0, 5.2e3, 600)                    # m^-1
    km = k * 1e-3                                     # mm^-1
    s = lambda y: y * 1e3                             # s^-1 -> 1e-3 s^-1
    drive, stiff = g.parts(k, E_STRONG)
    sb = g.SIG_BUOY
    ax.axhline(0, color="k", lw=0.6)
    ax.plot(km, s(drive), color=RED, lw=1.1)
    ax.plot(km, s(stiff), color=BLUE, lw=1.1)
    ax.plot(km, s(g.sigma(k, E_STRONG)), color="k", lw=1.4)
    ax.plot(km, s(g.sigma(k, E_WEAK)), color=GREY, lw=1.2, ls="--")
    # buoyant offset at k = 0
    ax.annotate("", xy=(0.12, s(-sb)), xytext=(0.12, 0), arrowprops=dict(arrowstyle="-|>", color=GREEN, lw=1.0,
                                                                         mutation_scale=7, shrinkA=0, shrinkB=0))
    ax.text(0.22, s(-sb) * 0.36, r"$-\sigma_\mathrm{buoy}$", color=GREEN, fontsize=fs.PT["annot"], va="center")
    # fastest-growing mode
    ks = g.k_star(); smax = g.sigma(ks, E_STRONG)
    ax.plot([ks * 1e-3] * 2, [s(-4 * sb), s(smax)], color="k", lw=0.6, ls=":")
    ax.plot(ks * 1e-3, s(smax), "o", color="k", ms=3.5)
    ax.text(ks * 1e-3 - 0.08, -6.75, r"$k^{*}$", fontsize=fs.PT["annot"], va="bottom", ha="right")
    ax.text(ks * 1e-3, s(smax) + 0.35, "fastest-growing mode", fontsize=fs.PT["annot"], ha="center", va="bottom")
    # direct labels, placed in data coordinates inside the frame
    ax.text(1.80, 3.3, "drive", color=RED, fontsize=fs.PT["annot"], ha="left", va="center")
    ax.text(2.95, -6.0, "stiffness", color=BLUE, fontsize=fs.PT["annot"], ha="left", va="center")
    ax.text(3.45, 0.9, "strong drive", fontsize=fs.PT["annot"], ha="left", va="center")
    ax.text(3.95, -1.75, "weak drive", color=GREY, fontsize=fs.PT["annot"], ha="left", va="center")
    ax.text(0.15, 3.7, "grows", fontsize=fs.PT["small"], color="0.35", va="top")
    ax.text(0.15, -6.7, "decays", fontsize=fs.PT["small"], color="0.35", va="bottom")
    ax.set_xlim(0, 5.2); ax.set_ylim(-7, 4)
    ax.set_xlabel(r"wavenumber $k$ (mm$^{-1}$)")
    ax.set_ylabel(r"growth rate $\sigma$ ($10^{-3}$\,s$^{-1}$)")
    return {}, {}


if __name__ == "__main__":
    fs.set_style()
    fs.build(draw, os.path.join(OUT, "figure_growth.pdf"), print_width_in=fs.COLUMNWIDTH, height_in=2.4)
