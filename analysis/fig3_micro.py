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
"""Figure 3: the microscale measurements.

Row 1, optical tweezers:
  (a) geometry, (b) F(L/L0), (c) F_peak(IPS) with the measured and the extrapolated range.
Row 2, confocal pair structure:
  (d) segmented network rendering, (e) g(r) of the fifteen dense conditions,
  (f) how n_c is read from one g(r), first shell shaded.
Row 3, neighbours:
  (g) touching-neighbour distributions at Phi_RBC = 20 % for three IPS
      (data/christoph_coordination_hist.csv),
  (h) n_c against IPS for all fifteen conditions with a least-squares line and its
      95 % confidence band,
  (i) the first-shell integral against IPS, dense conditions and the 3 % stacks.
Writes figures/figure_3_micro.pdf.
"""
import os, sys, csv
from paths import ROOT, DATA, DERIVED, OUT  # noqa: F401
from collections import defaultdict
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.cm as cm, matplotlib.image as mpimg
from matplotlib.lines import Line2D
from scipy import stats
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import figstyle as fs
from grlib import HERE, DATA, load_gr, KEEP, IPS_LIST, HCT_LIST, HCT_LS, first_peak
from tweezer_panels import clean_photo, load_curves, SRC_RENDER, X0
from conditions import COND

PT = fs.PT
HCT_MK = {15: "D", 18: "o", 20: "s", 25: "^"}
ACC = "#c4441a"                               # the 3 % stacks, as in Fig. S11
EXTRA = "#f6e3e1"                             # extrapolated range
F_EX = (20, 60)                               # the condition shown in (f)
G_PHI, G_IPS = 20, (20, 40, 80)               # the histograms shown in (g)


def nc_counted():
    """n_c at the sample volume fraction (main Eq. nc)."""
    return [(h, i, nc * (h / 100.0) / 0.30) for h, i, nc in COND]


def regression(rows):
    x = np.array([i for _, i, _ in rows], float); y = np.array([n for _, _, n in rows])
    r = stats.linregress(x, y)
    n = len(x); xx = np.linspace(20, 92, 100)
    t = stats.t.ppf(0.975, n - 2)
    s = np.sqrt(np.sum((y - (r.intercept + r.slope * x)) ** 2) / (n - 2))
    se = s * np.sqrt(1 / n + (xx - x.mean()) ** 2 / np.sum((x - x.mean()) ** 2))
    return r, xx, r.intercept + r.slope * xx, se * t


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
    BAR_PX = 245.0
    render[2930:2975, 3190:3480] = 1.0
    nonwhite = render.min(axis=2) < 0.80
    ys_, xs_ = np.where(nonwhite); mg = 20
    render = render[max(ys_.min() - mg, 0):ys_.max() + mg, max(xs_.min() - mg, 0):xs_.max() + mg]
    hist = defaultdict(list)
    for r in csv.DictReader(open(os.path.join(DATA, "christoph_coordination_hist.csv"))):
        hist[(int(r["ips"]), int(r["phi_rbc"]))].append((int(r["z"]), float(r["p"])))
    sh = [r for r in csv.DictReader(open(os.path.join(DERIVED, "pct3_shell.csv")))]
    NC = nc_counted(); reg, xx, yy, ci = regression(NC)
    print("n_c regression: slope %.4f +- %.4f /IPS%%, intercept %.2f, r = %.3f, R2 = %.3f, p = %.3f"
          % (reg.slope, reg.stderr, reg.intercept, reg.rvalue, reg.rvalue ** 2, reg.pvalue))

    def draw(fig):
        outer = fig.add_gridspec(3, 1, height_ratios=[0.92, 0.80, 0.70], left=0.07, right=0.99,
                                 top=0.975, bottom=0.06, hspace=0.36)
        r1 = outer[0].subgridspec(1, 2, width_ratios=[1.12, 1.0], wspace=0.26)
        left = r1[0].subgridspec(2, 1, height_ratios=[0.56, 1.0], hspace=0.17)
        A = fig.add_subplot(left[0]); B = fig.add_subplot(left[1]); C = fig.add_subplot(r1[1])
        r2 = outer[1].subgridspec(1, 3, width_ratios=[1.0, 1.05, 1.0], wspace=0.34)
        D = fig.add_subplot(r2[0]); E = fig.add_subplot(r2[1]); F = fig.add_subplot(r2[2])
        r3 = outer[2].subgridspec(1, 3, width_ratios=[1.0, 1.05, 1.0], wspace=0.34)
        Gx = fig.add_subplot(r3[0]); H = fig.add_subplot(r3[1]); I = fig.add_subplot(r3[2])

        # (a) geometry ------------------------------------------------------------
        A.imshow(photo); A.set_xticks([]); A.set_yticks([])
        for s in A.spines.values():
            s.set_visible(False)
        A.set_xlim(-2, Wp + 2); A.set_ylim(Hp + 58, -40); A.set_anchor("NW")
        def bar(x0, x1, y, lab):
            A.annotate("", xy=(x0 - X0, y), xytext=(x1 - X0, y), annotation_clip=False,
                       arrowprops=dict(arrowstyle="|-|", lw=0.7, color="k", mutation_scale=2.2, shrinkA=0, shrinkB=0))
            A.text(0.5 * (x0 + x1) - X0, y - 6, lab, ha="center", va="bottom", fontsize=PT["annot"])
        bar(177, 367, -12, r"$L_0$"); bar(733, 973, -12, r"$L$"); bar(997, 1058, -12, r"$\Delta x$")
        for x in (997, 1058):
            A.plot([x - X0] * 2, [-12, 50], color="k", lw=0.4, ls=(0, (2, 1.5)))
        yb = Hp + 42
        A.plot([470], [yb], marker="x", ms=4.5, mew=1.3, color="#e8262a", ls="none")
        A.text(495, yb, "fixed trap", va="center", ha="left", fontsize=PT["annot"])
        A.plot([700], [yb], marker="x", ms=4.5, mew=1.3, color="#1fbf2f", ls="none")
        A.text(725, yb, "moving trap", va="center", ha="left", fontsize=PT["annot"])
        A.annotate("", xy=(Wp - 92, Hp + 15), xytext=(4, Hp + 15), annotation_clip=False,
                   arrowprops=dict(arrowstyle="-|>", lw=0.7, color="k", mutation_scale=6, shrinkA=0, shrinkB=0))
        A.text(Wp - 2, Hp + 15, "time", va="center", ha="right", fontsize=PT["annot"])
        # 5 um scale bar, calibrated on the 3 um polystyrene bead (dark ring 52-53 px across)
        PX_UM = 52.5 / 3.0
        xb0 = 14; xb1 = xb0 + 5.0 * PX_UM; ybb = Hp - 10
        A.plot([xb0, xb1], [ybb, ybb], color="k", lw=1.4, solid_capstyle="butt")
        A.text(0.5 * (xb0 + xb1), ybb - 5, "5 " + UM, ha="center", va="bottom", fontsize=PT["small"])

        # (b) F(L/L0) -------------------------------------------------------------
        for ip in ips:
            col = cmap(norm(ip))
            if ip in raw:
                a = raw[ip]; B.plot(a[:, 0], a[:, 1], "o", mfc="none", mec=col, ms=1.6, mew=0.4, alpha=0.55)
            a = curves[ip]; B.plot(a[:, 0], a[:, 1], "-", color=col, lw=1.0, label=r"IPS %d\%%" % ip)
        a = curves[max(ips)]; f = a[:, 1]
        ipk = next((j for j in range(1, len(f) - 1) if f[j] >= f[j - 1] and f[j] > f[j + 1]), int(np.argmax(f)))
        B.plot(a[ipk, 0], a[ipk, 1], "v", ms=4.5, mfc="k", mec="k", zorder=6)
        B.annotate(r"$F_\mathrm{peak}$", (a[ipk, 0], a[ipk, 1]), textcoords="offset points",
                   xytext=(-5, 3), ha="right", va="bottom", fontsize=PT["annot"])
        B.set_xlabel(r"$L/L_0$"); B.set_ylabel(r"$F$ (pN)"); B.set_xlim(1, 2.1); B.set_ylim(0, 6.2)
        B.legend(loc="lower right", ncol=2, columnspacing=0.8, handlelength=1.2, handletextpad=0.5,
                 borderaxespad=0.3)

        # (c) F_peak(IPS), measured vs extrapolated ------------------------------
        slope, icpt = fit["slope"], fit["intercept"]
        C.axvspan(50, 94, color=EXTRA, lw=0, zorder=0)
        C.text(72, 0.5, "extrapolated", ha="center", va="bottom", fontsize=PT["annot"], color="tab:red")
        C.text(35, 0.5, "measured", ha="center", va="bottom", fontsize=PT["annot"], color="0.25")
        o = np.argsort(band[:, 0]); bd = band[o]; m = (bd[:, 0] >= 22) & (bd[:, 0] <= 90)
        C.fill_between(bd[m, 0], bd[m, 2], bd[m, 3], color="0.6", alpha=0.35, lw=0)
        xm = np.linspace(22, 50, 30); xe = np.linspace(50, 90, 40)
        C.plot(xm, slope * xm + icpt, "-", color="k", lw=0.9)
        C.plot(xe, slope * xe + icpt, "--", color="k", lw=0.9)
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
                   elinewidth=0.6, capsize=1.8, zorder=4)
        an = [60, 87]; anF = [slope * x + icpt for x in an]
        C.plot(an, anF, "X", ms=5.0, mfc="tab:red", mec="k", mew=0.4, zorder=5)
        C.annotate(r"IPS 60\%", (60, anF[0]), textcoords="offset points", xytext=(6, -2), ha="left", va="top",
                   fontsize=PT["annot"], color="tab:red")
        C.annotate(r"IPS 87\%", (87, anF[1]), textcoords="offset points", xytext=(-6, 0), ha="right", va="center",
                   fontsize=PT["annot"], color="tab:red")
        C.set_xlim(20, 90); C.set_ylim(0, 10.5)
        C.set_xlabel(r"IPS (" + PCT + ")"); C.set_ylabel(r"$F_\mathrm{peak}$ (pN)")

        # (d) render ---------------------------------------------------------------
        D.imshow(render); D.axis("off")
        Hh, Ww = render.shape[:2]; xb1 = Ww - 10; xb0 = xb1 - BAR_PX; yb_ = Hh - 25
        D.plot([xb0, xb1], [yb_, yb_], color="k", lw=1.4, solid_capstyle="butt")
        D.text(0.5 * (xb0 + xb1), yb_ - 0.03 * Hh, "10 " + UM, ha="center", va="bottom", fontsize=PT["small"])

        # (e) g(r), all conditions ----------------------------------------------
        for (h, i) in KEEP:
            ru, _, gu = G[("undirected", h, i)]
            E.plot(ru, gu, HCT_LS[h], color=cmap(norm(i)), lw=0.8)
        E.set_yscale("log"); E.set_xlim(0, 10); E.set_ylim(1e-1, 3e3)
        E.axhline(1, ls=":", color="0.4", lw=0.6)
        E.set_ylabel(r"$g(r)$"); E.set_xlabel(r"$r$ (" + UM + ")")
        hcol = [Line2D([0], [0], color=cmap(norm(i)), lw=1.6, label=r"IPS %d\%%" % i) for i in IPS_LIST]
        hsty = [Line2D([0], [0], color="0.3", ls=HCT_LS[h], lw=1.0, label=r"Hct %d\%%" % h) for h in HCT_LIST]
        lg = E.legend(handles=hcol, loc="upper right", handlelength=1.5, borderaxespad=0.3,
                      labelspacing=0.2, fontsize=PT["small"])
        E.add_artist(lg)
        E.legend(handles=hsty, loc="lower right", ncol=2, columnspacing=0.8, handlelength=1.8,
                 borderaxespad=0.3, labelspacing=0.2, fontsize=PT["small"])

        # (f) first shell -----------------------------------------------------------
        ru, _, gu = G[("undirected",) + F_EX]
        l, rr = first_peak(ru, gu)
        F.plot(ru, gu, color=cmap(norm(F_EX[1])), lw=1.0)
        F.fill_between(ru[l:rr + 1], 0, gu[l:rr + 1], color=cmap(norm(F_EX[1])), alpha=0.35, lw=0)
        F.axhline(1, ls=":", color="0.4", lw=0.6)
        F.annotate("first shell", xy=(ru[l] + 0.45 * (ru[rr] - ru[l]), 0.18 * gu.max()),
                   xytext=(ru[rr] + 0.5, 0.45 * gu.max()), fontsize=PT["annot"], ha="left", va="center",
                   arrowprops=dict(arrowstyle="-", lw=0.5, color="0.2", shrinkA=1.5, shrinkB=0))
        F.set_xlim(0, 8); F.set_ylim(0, 1.08 * gu.max())
        F.set_xlabel(r"$r$ (" + UM + ")"); F.set_ylabel(r"$g(r)$")

        # (g) touching-neighbour distributions -----------------------------------
        w = 0.26
        for j, ip in enumerate(G_IPS):
            zp = np.array(sorted(hist[(ip, G_PHI)]))
            Gx.bar(zp[:, 0] + (j - 1) * w, zp[:, 1], width=w, color=cmap(norm(max(ip, 20))), lw=0,
                   label=r"IPS %d\%%" % ip)
        Gx.set_xlim(-0.6, 8.6); Gx.set_xticks(range(0, 9, 2)); Gx.set_yticks([0, 0.1, 0.2, 0.3])
        Gx.set_xlabel(r"touching neighbors per cell"); Gx.set_ylabel("fraction of cells")
        Gx.legend(loc="upper right", handlelength=1.0)

        # (h) n_c vs IPS, one group --------------------------------------------------
        H.fill_between(xx, yy - ci, yy + ci, color="0.75", alpha=0.45, lw=0)
        H.plot(xx, yy, color="k", lw=0.9)
        for h, i, n in NC:
            H.plot(i, n, HCT_MK[h], color="0.25", mfc="white", mew=0.9, ms=4.0)
        hs = [H.plot([], [], HCT_MK[h], color="0.25", mfc="white", mew=0.9, ms=4.0, label=r"Hct %d\%%" % h)[0]
              for h in HCT_LIST]
        H.legend(handles=hs, loc="lower right", ncol=2, columnspacing=0.6, handletextpad=0.2, fontsize=PT["small"])
        H.set_xlim(20, 92); H.set_ylim(0, 4.6)
        H.set_xlabel(r"IPS (" + PCT + ")"); H.set_ylabel(r"coordination number $n_c$")

        # (i) first-shell integral, dense and 3 % ----------------------------------
        for r in sh:
            if r["set"] == "dense":
                I.plot(int(r["ips_pct"]), float(r["I_um3"]), HCT_MK[int(r["hct_pct"])], color="0.25",
                       mfc="white", mew=0.9, ms=4.0)
            else:
                I.errorbar(int(r["ips_pct"]), float(r["I_um3"]), yerr=float(r["sem"]), fmt="*", color=ACC,
                           ms=7, capsize=2, lw=0.9)
        I.plot([], [], "*", color=ACC, ms=7, label=r"3\%")
        I.legend(loc="upper left", handletextpad=0.2)
        I.set_xlim(-5, 95); I.set_ylim(0, None)
        I.set_xlabel(r"IPS (" + PCT + ")")
        I.set_ylabel(r"first-shell integral (" + UM + r"$^{3}$)")

        fig.canvas.draw()
        return ({"a": [A], "b": [B], "c": [C], "d": [D], "e": [E], "f": [F], "g": [Gx], "h": [H], "i": [I]},
                dict(rows=[["a", "c"], ["d", "e", "f"], ["g", "h", "i"]],
                     cols=[["a", "b", "d", "g"], ["e", "h"], ["f", "i"]]))

    fs.build(draw, os.path.join(OUT, "figure_3_micro.pdf"), print_width_in=fs.TEXTWIDTH, height_in=6.9)


if __name__ == "__main__":
    main()

