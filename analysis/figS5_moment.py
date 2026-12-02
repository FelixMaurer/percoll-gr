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
"""SI Figure S5: the stiffness length evaluated on the measured g(r).

ell(R)^2 = int_{r1}^{R} r^4 g dr / (6 int_{r1}^{R} r^2 g dr) on the fifteen undirected
curves, compared with the same estimator for g = 1 on the same lower limit r1,
ell_1(R)^2 = (R^5 - r1^5) / (10 (R^3 - r1^3)) -> R^2/10.
(a) ell(R) per condition, median, and g = 1;
(b) ratio ell / ell_1 per condition and median.
Writes figures/figureS_moment.pdf, data/derived/moment_window.csv and moment_g1.json.
"""
import os, sys, csv, json
from paths import ROOT, DATA, DERIVED, OUT  # noqa: F401
import numpy as np
import matplotlib; matplotlib.use("Agg")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import figstyle as fs
from grlib import HERE, load_gr, first_peak, KEEP, HCT_LS

FIT_LO, FIT_HI = 6.0, 20.0


def ell_of_R(r, g, r1, Rs):
    out = []
    for R in Rs:
        m = (r >= r1) & (r <= R)
        if m.sum() < 4:
            out.append(np.nan); continue
        num = np.trapezoid(g[m] * r[m] ** 4, r[m])
        den = np.trapezoid(g[m] * r[m] ** 2, r[m])
        out.append(np.sqrt(num / (6.0 * den)) if den > 0 else np.nan)
    return np.array(out)


def ell_g1(r1, Rs):
    Rs = np.asarray(Rs, float)
    return np.sqrt((Rs ** 5 - r1 ** 5) / (10.0 * (Rs ** 3 - r1 ** 3)))


def main():
    fs.set_style()
    G = load_gr()
    r0 = G[("undirected",) + tuple(KEEP[0])][0]
    Rs = r0[(r0 >= 3.0) & (r0 <= 26.0)]               # evaluate on the data bins: no step artefacts
    curves, ratio, r1s, tail = {}, {}, {}, {}
    for (h, i) in KEEP:
        if ("undirected", h, i) not in G:
            continue
        r, _, g = G[("undirected", h, i)]
        l, rr = first_peak(r, g)
        r1 = float(r[l]); r1s[(h, i)] = r1
        curves[(h, i)] = ell_of_R(r, g, r1, Rs)
        ratio[(h, i)] = curves[(h, i)] / ell_g1(r1, Rs)
        w = (r >= 10.0) & (r <= 20.0)
        tail[(h, i)] = float(np.mean(g[w] - 1.0))
    M = np.vstack(list(curves.values())); Q = np.vstack(list(ratio.values()))
    med, qmed = np.nanmedian(M, 0), np.nanmedian(Q, 0)
    r1m = float(np.median(list(r1s.values())))
    m = (Rs >= FIT_LO) & (Rs <= FIT_HI)
    prop = float(np.nanmedian(med[m] / Rs[m]))
    slope = float(np.polyfit(np.log(Rs[m]), np.log(med[m]), 1)[0])
    rep = {"ell_over_R_median_6_20": round(prop, 3), "slope_6_20": round(slope, 3),
           "g1_ell_over_R": round(1 / np.sqrt(10), 3), "r1_median_um": round(r1m, 2)}
    for R in (6, 10, 15, 20):
        k = int(np.argmin(abs(Rs - R)))
        rep["ratio_R%d" % R] = [round(float(np.nanmin(Q[:, k])), 3), round(float(qmed[k]), 3),
                                round(float(np.nanmax(Q[:, k])), 3)]
    rep["mean_g_minus_1_10_20um"] = [round(min(tail.values()), 3), round(float(np.median(list(tail.values()))), 3),
                                     round(max(tail.values()), 3)]
    print(json.dumps(rep, indent=1))
    json.dump(rep, open(os.path.join(DERIVED, "moment_g1.json"), "w"), indent=1)

    UM = r"\textmu m"

    def draw(fig):
        gs = fig.add_gridspec(1, 2, left=0.08, right=0.99, top=0.97, bottom=0.15, wspace=0.28)
        ax = [fig.add_subplot(gs[0]), fig.add_subplot(gs[1])]
        for (h, i), c in curves.items():
            ax[0].plot(Rs, c, color="0.6", lw=0.6, ls=HCT_LS.get(h, "-"))
            ax[1].plot(Rs, ratio[(h, i)], color="0.6", lw=0.6, ls=HCT_LS.get(h, "-"))
        ax[0].plot(Rs, med, color="k", lw=1.4, label="measured $g(r)$, median")
        ax[0].plot(Rs, ell_g1(r1m, Rs), color="tab:blue", ls="--", lw=1.2, label=r"$g=1$")
        ax[0].set_xlabel(r"$R$ (" + UM + ")"); ax[0].set_ylabel(r"$\ell$ (" + UM + ")")
        ax[0].set_xlim(0, 26); ax[0].set_ylim(0, 9)
        ax[0].set_xticks([0, 5, 10, 15, 20, 25])
        ax[0].legend(loc="upper left")
        ax[1].plot(Rs, qmed, color="k", lw=1.4)
        ax[1].axhline(1.0, color="tab:blue", ls="--", lw=1.2)
        ax[1].set_xlabel(r"$R$ (" + UM + ")")
        ax[1].set_ylabel(r"$\ell/\ell_{g=1}$")
        ax[1].set_xlim(0, 26); ax[1].set_ylim(0.75, 1.03)
        ax[1].set_xticks([0, 5, 10, 15, 20, 25])
        return {"a": [ax[0]], "b": [ax[1]]}, dict(rows=[["a", "b"]])

    out = os.path.join(OUT, "figureS_moment.pdf")
    fs.build(draw, out, print_width_in=fs.TEXTWIDTH, height_in=2.4)
    with open(os.path.join(DERIVED, "moment_window.csv"), "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["R_um", "ell_median_um", "ratio_to_g1_median"])
        for R, v, q in zip(Rs, med, qmed):
            w.writerow([round(float(R), 3), round(float(v), 4), round(float(q), 4)])


if __name__ == "__main__":
    main()

