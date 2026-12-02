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
"""SI Figure S11: pair structure at the volume fraction of the band experiments (3 % v/v).

Dilute confocal stacks (IPS 0, 20 and 80 %, phi = 0.03; data/gr_combined.xlsx) against
the dense set of the main text.
(a)-(c) g(r) per IPS: dilute replicates, their mean, and the dense curves at the nearest IPS;
(d) the first-shell integral I = int g r^2 dr over the fixed window 1.3-3.3 um for both sets.
Writes figures/figureS_3pct.pdf and data/derived/pct3_shell.csv.
"""
import os, sys, csv
from paths import ROOT, DATA, DERIVED, OUT  # noqa: F401
import numpy as np
import openpyxl
import matplotlib; matplotlib.use("Agg")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import figstyle as fs
from grlib import HERE, DATA, load_gr, KEEP, HCT_LS

XLSX = os.path.join(DATA, "gr_combined.xlsx")
WIN = (1.3, 3.3)                        # um, fixed first-shell window
REF = {0: [], 20: [(20, 25), (25, 25)], 80: [(15, 80), (20, 80)]}
HCT_MK = {15: "D", 18: "o", 20: "s", 25: "^"}
ACC = "#c4441a"


def load_dilute():
    wb = openpyxl.load_workbook(XLSX, data_only=True)
    out = {}
    for ips in (0, 20, 80):
        rows = list(wb[f"IPS_{ips}_phi0.03"].iter_rows(values_only=True))
        hdr, a = rows[0], np.array(rows[1:], float)
        d = {hdr[j]: a[:, j] for j in range(len(hdr))}
        reps = [k for k in d if k.startswith("rep_") and not k.endswith("smooth")]
        out[ips] = dict(r=d["r [um]"], reps=[d[k] for k in reps], mean=d["mean"])
    return out


def shell(r, g):
    m = (r >= WIN[0]) & (r <= WIN[1]) & np.isfinite(g)
    return np.trapezoid(g[m] * r[m] ** 2, r[m])


def main():
    fs.set_style()
    D = load_dilute(); G = load_gr()
    UM = r"\textmu m"

    dense = []
    for (h, i) in sorted(KEEP, key=lambda k: (k[1], k[0])):
        r, g, _ = G[("undirected", h, i)]
        dense.append((h, i, shell(r, g)))
    dil = []
    for ips, d in D.items():
        v = np.array([shell(d["r"], g) for g in d["reps"]])
        dil.append((ips, v.mean(), v.std(ddof=1) / np.sqrt(len(v)), len(v)))

    def draw(fig):
        gs = fig.add_gridspec(1, 4, left=0.06, right=0.995, top=0.90, bottom=0.19, wspace=0.42,
                              width_ratios=[1, 1, 1, 1.15])
        ax = [fig.add_subplot(gs[k]) for k in range(4)]
        for a, ips in zip(ax[:3], (0, 20, 80)):
            d = D[ips]
            for g in d["reps"]:
                a.plot(d["r"], g, color=ACC, lw=0.5, alpha=0.45)
            a.plot(d["r"], d["mean"], color=ACC, lw=1.4, label="3\\%")
            for (h, i) in REF[ips]:
                r, g, _ = G[("undirected", h, i)]
                a.plot(r, g, color="0.45", lw=1.0, ls=HCT_LS[h],   # hematocrit line styles of the main figures
                       label="Hct %d\\%%" % h)
            a.axhline(1.0, color="0.6", lw=0.6, ls=":")
            a.axvspan(*WIN, color="0.85", lw=0, zorder=0)
            a.set_xlim(0, 10); a.set_xticks([0, 2, 4, 6, 8, 10]); a.set_xlabel(r"$r$ (" + UM + ")")
            a.set_title("IPS %d\\%%" % ips, fontsize=fs.PT["title"])
            top = max(np.nanmax(d["mean"]), *[np.nanmax(G[("undirected", h, i)][1])
                                                 for (h, i) in REF[ips]] or [0])
            a.set_ylim(0, 1.12 * top)
            a.legend(loc="upper right", handlelength=1.4)
        ax[0].set_ylabel(r"$g(r)$")

        b = ax[3]
        for h, i, I in dense:
            b.plot(i, I, HCT_MK[h], color="0.35", mfc="white", mew=1.0, ms=4.5)
        for ips, m, se, n in dil:
            b.errorbar(ips, m, yerr=se, fmt="*", color=ACC, ms=8, capsize=2, lw=1.0)
        hs = [b.plot([], [], HCT_MK[h], color="0.35", mfc="white", mew=1.0, ms=4.5,
                     label="Hct %d\\%%" % h)[0] for h in (15, 18, 20, 25)]
        hs.append(b.plot([], [], "*", color=ACC, ms=8, label="3\\%")[0])
        b.legend(handles=hs, loc="upper left", handletextpad=0.2, labelspacing=0.25)
        b.set_xlabel(r"IPS (\%)"); b.set_ylabel(r"first-shell integral (" + UM + r"$^{3}$)")
        b.set_xlim(-5, 95); b.set_ylim(0, None)
        return ({"a": [ax[0]], "b": [ax[1]], "c": [ax[2]], "d": [ax[3]]},
                dict(rows=[["a", "b", "c", "d"]]))

    out = os.path.join(OUT, "figureS_3pct.pdf")
    fs.build(draw, out, print_width_in=fs.TEXTWIDTH, height_in=2.3)
    print("wrote", os.path.abspath(out))

    with open(os.path.join(DERIVED, "pct3_shell.csv"), "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["set", "hct_pct", "ips_pct", "I_um3", "sem", "n_stacks"])
        for ips, m, se, n in dil:
            w.writerow(["3pct", 3, ips, round(m, 3), round(se, 3), n])
        for h, i, I in dense:
            w.writerow(["dense", h, i, round(I, 3), "", ""])
    for ips, m, se, n in dil:
        ref = [I for h, i, I in dense if (h, i) in REF[ips]]
        print("IPS %2d: 3%% I = %.2f +- %.2f (n=%d); dense refs %s; ratio %s"
              % (ips, m, se, n, np.round(ref, 2), np.round([m / x for x in ref], 2)))


if __name__ == "__main__":
    main()
