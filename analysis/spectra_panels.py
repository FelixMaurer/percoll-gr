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
"""One spectrum panel per sample (measurement and simulations in one panel).

Measurement: blue solid (16th to 84th percentile of the frames shaded where frames exist).
Present model: red dashed, mean spectrum of the three perturbations.
Simulation of Ref. maurer2025band: orange dotted (hematocrit series only).
Triangles above the curves: centroids.
All spectra from spectra_compare.load(): band window 1.2 to 5 mm, each curve normalized
to its maximum.
"""
import numpy as np
from matplotlib.lines import Line2D
import spectra_compare as SC

C_EXP, C_MOD, C_PUB = "#1f5aa6", "#c0392b", SC.CPUB
Y_EXP, Y_SIM = 1.20, 1.08            # centroid triangles: measurement row above the simulation row


def draw_spec(ax, d, frames=None, ticks=(1.5, 2, 3, 4, 5), ms=3.6, ytop=1.32):
    n = d["meas"].max()
    if frames is not None:
        ax.fill_between(SC.LAM, np.percentile(frames, 16, 0) / n, np.percentile(frames, 84, 0) / n,
                        color=C_EXP, alpha=0.22, lw=0)
    if d["pub"] is not None:
        ax.plot(SC.LAM, d["pub"] / d["pub"].max(), color=C_PUB, lw=1.0, ls=":", zorder=2)
        ax.plot(d["cen_p"], Y_SIM, "v", ms=ms, mfc="white", mec=C_PUB, mew=0.9, zorder=5)
    ax.plot(SC.LAM, d["meas"] / n, color=C_EXP, lw=1.1, zorder=3)
    s = d["sp"].mean(0)
    ax.plot(SC.LAM, s / s.max(), color=C_MOD, lw=1.1, ls="--", zorder=4)
    ax.plot(d["cen_m"], Y_EXP, "v", ms=ms, mfc=C_EXP, mec=C_EXP, mew=0.6, zorder=6)
    ax.plot(float(d["cens"].mean()), Y_SIM, "v", ms=ms, mfc="white", mec=C_MOD, mew=0.9, zorder=6)
    SC.log_lam_axis(ax, ticks=ticks)
    ax.set_ylim(0, ytop); ax.set_yticks([0, 1])


def handles(pub=True):
    h = [Line2D([], [], color=C_EXP, lw=1.1, label="exp."),
         Line2D([], [], color=C_MOD, lw=1.1, ls="--", label="model")]
    if pub:
        h.append(Line2D([], [], color=C_PUB, lw=1.0, ls=":", label=SC.REF))
    return h


def label(d):
    return r"IPS %d\%%, $\langle\psi\rangle=%d\%%$" % (d["ips"], d["psi"])
