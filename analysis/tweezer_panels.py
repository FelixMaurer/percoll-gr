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
"""Shared panels of the two microscale measurements (used by fig3_micro.py).

Optical tweezers: geometry strip, force against normalised length, peak force against
IPS with its 95 % band.  Confocal microscopy: segmented-network rendering and the
undirected g(r) of every analysed condition.
"""
import os, sys, csv
from paths import ROOT, DATA, DERIVED, OUT  # noqa: F401
from collections import defaultdict
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.cm as cm, matplotlib.image as mpimg
from matplotlib.lines import Line2D
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import figstyle as fs
from grlib import HERE, DATA, load_gr, KEEP, IPS_LIST, HCT_LIST, HCT_LS

PT = fs.PT
SRC_RENDER = os.path.join(DATA, "panelA_network.png")      # rouleaux network (IPS 60 / Hct 18)
Y0, Y1, X0, X1 = 86, 212, 22, 1132                          # photo strip inside the composite


def clean_photo():
    """The photo strip without the annotations drawn into the composite."""
    im = mpimg.imread(os.path.join(DATA, "tweezer_geometry_rot.png"))[..., :3].copy()
    bx0, bx1, by0, by1 = 988, 1072, 176, 219                  # the 'dx' bracket and its label
    ring = np.concatenate([im[by0 - 6:by0 - 2, bx0:bx1].reshape(-1, 3),
                           im[by0:by1, bx0 - 6:bx0 - 2].reshape(-1, 3),
                           im[by0:by1, bx1 + 2:bx1 + 6].reshape(-1, 3)])
    im[by0:by1, bx0:bx1] = np.median(ring, axis=0)
    return im[Y0:Y1, X0:X1]


def load_curves(fn):
    d = defaultdict(list)
    for r in csv.DictReader(open(os.path.join(DATA, fn))):
        d[int(round(float(r["IPS"])))].append((float(r["l_over_l0"]), float(r["F_pN"])))
    return {k: np.array(sorted(v)) for k, v in d.items()}


def main():
    fs.set_style()
    UM, PCT = r"\textmu m", r"\%"
    curves = load_curves("tweezer_curves.csv"); raw = load_curves("tweezer_raw.csv")
    pts = np.array([[float(r["IPS"]), float(r["F_peak"])]
                    for r in csv.DictReader(open(os.path.join(DATA, "tweezer_points.csv")))])
    band = np.array([[float(r["IPS"]), float(r["pred"]), float(r["lo"]), float(r["hi"])]
                     for r in csv.DictReader(open(os.path.join(DATA, "tweezer_fitband.csv")))])
    fit = {r[0]: float(r[1]) for r in csv.reader(open(os.path.join(DATA, "tweezer_fit.txt")))}
    ips = sorted(curves); cmap = cm.viridis; norm = plt.Normalize(20, 87)
    G = load_gr()
    photo = clean_photo(); Hp, Wp = photo.shape[:2]
    render = mpimg.imread(SRC_RENDER)[..., :3].copy()
    # the render's own 10 um bar (x 3211-3456, y 2943-2957, 245 px) sits far from the cells;
    # erase it, crop tightly to the cells, and redraw the bar next to them
    BAR_PX = 245.0
    render[2930:2975, 3190:3480] = 1.0
    nonwhite = render.min(axis=2) < 0.80          # ignores the faint frame line of the render
    ys_, xs_ = np.where(nonwhite)
    mg = 20
    render = render[max(ys_.min() - mg, 0):ys_.max() + mg, max(xs_.min() - mg, 0):xs_.max() + mg]

    def draw(fig):
        outer = fig.add_gridspec(2, 2, width_ratios=[1.12, 1.0], height_ratios=[1.0, 0.78],
                                 left=0.075, right=0.985, top=0.965, bottom=0.10,
                                 wspace=0.26, hspace=0.42)
        left = outer[0, 0].subgridspec(2, 1, height_ratios=[0.62, 1.0], hspace=0.45)
        A = fig.add_subplot(left[0]); B = fig.add_subplot(left[1]); C = fig.add_subplot(outer[0, 1])
        D = fig.add_subplot(outer[1, 0]); E = fig.add_subplot(outer[1, 1])

        # ------------------------------------------------------------ (a) geometry
        A.imshow(photo); A.set_xticks([]); A.set_yticks([])
        for s in A.spines.values():
            s.set_visible(False)
        A.set_xlim(-2, Wp + 2); A.set_ylim(Hp + 52, -40)
        A.set_anchor("NW")
        def bar(x0, x1, y, lab):
            A.annotate("", xy=(x0 - X0, y), xytext=(x1 - X0, y), annotation_clip=False,
                       arrowprops=dict(arrowstyle="|-|", lw=0.7, color="k", mutation_scale=2.2,
                                       shrinkA=0, shrinkB=0))
            A.text(0.5 * (x0 + x1) - X0, y - 6, lab, ha="center", va="bottom", fontsize=PT["annot"])
        bar(177, 367, -12, r"$L_0$")
        bar(733, 973, -12, r"$L$")
        bar(997, 1058, -12, r"$\Delta x$")
        for x in (997, 1058):                             # drop lines from the bracket to bead and trap
            A.plot([x - X0] * 2, [-12, 50], color="k", lw=0.4, ls=(0, (2, 1.5)))
        yb = Hp + 34
        A.plot([470], [yb], marker="x", ms=4.5, mew=1.3, color="#e8262a", ls="none")
        A.text(495, yb, "fixed trap", va="center", ha="left", fontsize=PT["annot"])
        A.plot([700], [yb], marker="x", ms=4.5, mew=1.3, color="#1fbf2f", ls="none")
        A.text(725, yb, "moving trap", va="center", ha="left", fontsize=PT["annot"])
        A.annotate("", xy=(Wp - 4, Hp + 10), xytext=(112, Hp + 10), annotation_clip=False,
                   arrowprops=dict(arrowstyle="-|>", lw=0.7, color="k", mutation_scale=6,
                                   shrinkA=0, shrinkB=0))
        A.text(4, Hp + 10, "time", va="center", ha="left", fontsize=PT["annot"])

        # ------------------------------------------------------------ (b) F(L/L0)
        for ip in ips:
            col = cmap(norm(ip))
            if ip in raw:
                a = raw[ip]
                B.plot(a[:, 0], a[:, 1], "o", mfc="none", mec=col, ms=1.6, mew=0.4, alpha=0.55)
            a = curves[ip]; B.plot(a[:, 0], a[:, 1], "-", color=col, lw=1.0, label=r"IPS %d\%%" % ip)
        a = curves[max(ips)]; f = a[:, 1]
        ipk = next((j for j in range(1, len(f) - 1) if f[j] >= f[j - 1] and f[j] > f[j + 1]),
                   int(np.argmax(f)))
        B.plot(a[ipk, 0], a[ipk, 1], "v", ms=4.5, mfc="k", mec="k", zorder=6)
        B.annotate(r"$F_\mathrm{peak}$", (a[ipk, 0], a[ipk, 1]), textcoords="offset points",
                   xytext=(-3, 4), ha="right", va="bottom", fontsize=PT["annot"])
        B.set_xlabel(r"$L/L_0$"); B.set_ylabel(r"$F$ (pN)")
        B.set_xlim(1, 2.1); B.set_ylim(0, 6.2)
        B.legend(loc="upper center", bbox_to_anchor=(0.5, -0.30), ncol=3, columnspacing=1.0,
                 handlelength=1.4)

        # ------------------------------------------------------------ (c) F_peak(IPS)
        slope, icpt = fit["slope"], fit["intercept"]
        o = np.argsort(band[:, 0]); bd = band[o]; m = (bd[:, 0] >= 22) & (bd[:, 0] <= 82)
        C.fill_between(bd[m, 0], bd[m, 2], bd[m, 3], color="0.7", alpha=0.35, lw=0, label=r"95\% CI")
        xx = np.linspace(22, 92, 60); C.plot(xx, slope * xx + icpt, "-", color="k", lw=0.9)
        err = []
        for x, y in pts:
            ip = int(round(x)); cv = curves.get(ip); rw = raw.get(ip); e = np.nan
            if cv is not None and rw is not None:
                ff = cv[:, 1]
                loc = next((cv[j, 0] for j in range(1, len(ff) - 1) if ff[j] >= ff[j - 1] and ff[j] > ff[j + 1]),
                           cv[int(np.argmax(ff)), 0])
                near = rw[np.abs(rw[:, 0] - loc) < 0.12]
                if len(near) >= 3:
                    e = float(near[:, 1].std())
            err.append(e)
        C.errorbar(pts[:, 0], pts[:, 1], yerr=err, fmt="o", ms=3.2, mfc="k", mec="k", ecolor="0.45",
                   elinewidth=0.6, capsize=1.8, zorder=4, label="measured")
        an = [60, 87]; anF = [slope * x + icpt for x in an]
        C.plot(an, anF, "D", ms=4.2, mfc="tab:red", mec="k", mew=0.5, zorder=5, label="extrapolated")
        C.annotate(r"IPS 60\%", (60, anF[0]), textcoords="offset points", xytext=(6, -2),
                   ha="left", va="top", fontsize=PT["annot"], color="tab:red")
        C.annotate(r"IPS 87\%", (87, anF[1]), textcoords="offset points", xytext=(-6, 0),
                   ha="right", va="center", fontsize=PT["annot"], color="tab:red")
        C.set_xlim(20, 94); C.set_ylim(0, 10.5)
        C.set_xlabel(r"IPS (" + PCT + ")"); C.set_ylabel(r"$F_\mathrm{peak}$ (pN)")
        C.legend(loc="lower right", handlelength=1.2)
        C.text(0.04, 0.96, r"$F_\mathrm{peak}=%.3f\,\mathrm{IPS}%+.3f$ pN" % (slope, icpt)
               + "\n" + r"$R^2=%.3f$, $r=%.3f$" % (fit["R2"], fit["pearson"]),
               transform=C.transAxes, fontsize=PT["annot"], va="top", ha="left", linespacing=1.3)

        # ------------------------------------------------------------ (d) render
        D.imshow(render); D.axis("off"); D.set_anchor("NW")
        Hh, Ww = render.shape[:2]
        xb1 = Ww - 10; xb0 = xb1 - BAR_PX; yb_ = Hh - 25
        D.plot([xb0, xb1], [yb_, yb_], color="k", lw=1.4, solid_capstyle="butt")
        D.text(0.5 * (xb0 + xb1), yb_ - 0.03 * Hh, "10 " + UM, ha="center", va="bottom",
               fontsize=PT["small"])

        # ------------------------------------------------------------ (e) g(r)
        for (h, i) in KEEP:
            ru, _, gu = G[("undirected", h, i)]
            E.plot(ru, gu, HCT_LS[h], color=cmap(norm(i)), lw=0.8)
        E.set_yscale("log"); E.set_xlim(0, 10); E.set_ylim(1e-1, 3e3)
        E.axhline(1, ls=":", color="0.4", lw=0.6)
        E.set_ylabel(r"$g(r)$"); E.set_xlabel(r"$r$ (" + UM + ")")
        hcol = [Line2D([0], [0], color=cmap(norm(i)), lw=1.6, label=r"IPS %d\%%" % i) for i in IPS_LIST]
        hsty = [Line2D([0], [0], color="0.3", ls=HCT_LS[h], lw=1.0, label=r"Hct %d\%%" % h) for h in HCT_LIST]
        E.legend(handles=hcol + hsty, loc="upper right", ncol=2, columnspacing=0.9,
                 handlelength=1.8, borderaxespad=0.4)
        # (d) fills the full height of row 2: from the top of (e) to the bottom of its x label
        fig.canvas.draw()
        inv = fig.transFigure.inverted()
        etb = inv.transform(E.get_tightbbox(fig.canvas.get_renderer()).get_points())
        pe, pd = E.get_position(), D.get_position()
        col = outer[1, 0].get_position(fig)
        D.set_position([col.x0, etb[0, 1], col.width, pe.y1 - etb[0, 1]])
        D.set_anchor("C")
        panels = {"a": [A], "b": [B], "c": [C], "d": [D], "e": [E]}
        return panels, dict(rows=[["a", "c"], ["d", "e"]], cols=[["a", "b", "d"], ["c", "e"]])

    fs.build(draw, os.path.join(OUT, "figure_2_tweezer.pdf"),
             print_width_in=fs.TEXTWIDTH, height_in=5.0)


if __name__ == "__main__":
    main()
