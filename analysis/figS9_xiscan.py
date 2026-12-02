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
"""How the onset and the spacing move with the calibrated stiffness length.
-> ../figureS_xiscan.png, xiscan_table.csv, xiscan_summary.json

The solver is run over the fifteen measured conditions at four values of ell, the
only quantity that changes between arms (mu = nu ell^2).  Everything else is the
production configuration of the band map: N = 256, dt = 5 ms, T = 5400 s,
psi = 0.03, alpha = 2e-5, PL = 8 g/l.

Classification.  The band score of the Methods is a band-pass fraction taken on
the raw end state.  It separates the published runs cleanly at the production
ell, but it is not usable across a scan: the odd central stencils leave the
two-cell mode undamped, and at large ell -- where the physical mode is weak --
that mode carries most of the variance and the fraction stops discriminating.
Every profile here is therefore first passed through the same three-point filter
already applied to Fig. 5(a), and classified by the relative modulation of the
detrended interior,

    relmod = std( psi - cubic ) / mean( psi ),   interior 30 to 70 % of the column.

At the production ell this reproduces the classification of the stored CUDA runs
for all fifteen conditions, with non-banding states at 2.9 to 6.7 % and banding
ones at 26 to 75 %, so the 15 % threshold used below sits in an empty gap.
"""
import os, sys, csv, json, glob
from paths import ROOT, DATA, DERIVED, OUT  # noqa: F401
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import figstyle as fs
from grlib import HERE, DATA
from conditions import table, K_NU
from solver_torch import DX_FINE

H_BETA, H_ALPHA = 7.4e23, 2e-5
G_GRAD = 8.0 / 0.06
SIG_BUOY = H_ALPHA * G_GRAD
PSI0 = 0.030
LAM_EXP = 2.30                       # mm, power-weighted centroid, IPS 90 % tube
LAM_LO, LAM_HI = 1.62, 3.20          # mm, central 68 % of the measured band power
ELL_PROD = 270.6                    # um, the production calibration
THR = 0.15
E_BUOY = 2000 * 9.81 * 9e-17 * 4.0 * (3 * 9e-17 / (4 * np.pi)) ** (1 / 3) * 1e18


def nyq(p, n=3):
    k = np.array([1., 2., 1.]); k /= k.sum(); q = np.asarray(p, float).copy()
    for _ in range(n):
        q = np.convolve(np.pad(q, 1, "edge"), k, "same")[1:-1]
    return q


def interior(p):
    p = nyq(p); n = len(p)
    return p[int(0.30 * n):int(0.70 * n)]


def relmod(p):
    a = interior(p); x = np.arange(len(a))
    return float((a - np.polyval(np.polyfit(x, a, 3), x)).std() / max(a.mean(), 1e-12))


def spacing(p, IZ):
    a = interior(p); L = len(a); x = np.arange(L) * IZ
    a = a - np.polyval(np.polyfit(x, a, 3), x)
    F = np.abs(np.fft.rfft((a - a.mean()) * np.hanning(L), 16 * L)) ** 2
    k = np.fft.rfftfreq(16 * L, IZ)
    s = (k > 5.0 / (L * IZ)) & (k < 1 / 0.4)
    return float(1 / k[s][np.argmax(F[s])])


def main():
    fs.set_style()
    # the four arms: the three from the sensitivity scan plus the production ell
    a = np.load(os.path.join(DERIVED, "xiscan_psi_191_270_363_460.npz"))
    b = np.load(os.path.join(DERIVED, "xiscan_psi_339.npz"))
    keep = np.isin(a["xi_um"], [191.0, 270.6, 460.0])
    psi = np.concatenate([a["psi"][keep], b["psi"]])
    xis = np.concatenate([a["xi_um"][keep], b["xi_um"]])
    names = np.concatenate([a["name"][keep], b["name"]])
    N = psi.shape[1]; IZ = DX_FINE * (255 * 256) / (N - 1) * 1e3
    E = {r["name"]: r["E_int"] for r in table()}
    uxi = sorted(set(xis.tolist()))

    # validation of the classifier against the stored CUDA runs at the production ell
    ok = tot = 0
    for f in sorted(glob.glob(os.path.join(DATA, "bandmap", "Hct*_IPS*.dat"))):
        c = os.path.basename(f)[:-4]
        w = np.where((xis == 270.6) & (names == c))[0]
        if not len(w):
            continue
        tot += 1
        ok += (relmod(np.loadtxt(f).ravel()) > THR) == (relmod(psi[int(w[0])]) > THR)
    print("classifier reproduces the stored CUDA classification %d/%d at ell = 270.6 um\n"
          % (ok, tot))

    kk = H_BETA * PSI0 * K_NU * 1e-18 / 4.0                # sigma_max = kk E / ell^2
    E_th = lambda l: SIG_BUOY * l ** 2 / kk                # l in m, E in aJ

    out = []
    print("%8s %7s %20s %14s %11s %11s" %
          ("ell(um)", "n band", "strongest non-band", "weakest band", "E_th (aJ)", "Lam_sim"))
    for l in uxi:
        m = xis == l
        e = np.array([E[x] for x in names[m]]); r = np.array([relmod(p) for p in psi[m]])
        nb, bd = e[r <= THR], e[r > THR]
        lam = spacing(psi[m][int(np.argmax(e))], IZ)
        print("%8.1f %7d %20s %14s %11.1f %11.2f"
              % (l, int((r > THR).sum()),
                 "%.1f" % max(nb) if len(nb) else "-",
                 "%.1f" % min(bd) if len(bd) else "-",
                 E_th(l * 1e-6), lam))
        out.append(dict(ell_um=l, n_band=int((r > THR).sum()), n_cond=int(m.sum()),
                        strongest_nonbanding_aJ=round(float(max(nb)), 1) if len(nb) else "",
                        weakest_banding_aJ=round(float(min(bd)), 1) if len(bd) else "",
                        E_threshold_analytic_aJ=round(float(E_th(l * 1e-6)), 1),
                        Lambda_sim_mm=round(lam, 2),
                        Lambda_star_mm=round(2 * np.pi * np.sqrt(2) * l * 1e-3, 2),
                        max_modulation_pct=round(float(r.max() * 100), 1)))

    ell_lam = LAM_EXP / (2 * np.pi * np.sqrt(2)) * 1e3      # um

    UM = r"\textmu m"
    cols = plt.cm.copper(np.linspace(0.15, 0.85, len(uxi)))   # viridis is reserved for IPS

    def draw(fig):
        gs = fig.add_gridspec(1, 2, left=0.08, right=0.99, top=0.97, bottom=0.15, wspace=0.26)
        ax = [fig.add_subplot(gs[0]), fig.add_subplot(gs[1])]

        for c, l in zip(cols, uxi):
            m = xis == l
            e = np.array([E[x] for x in names[m]]); r = np.array([relmod(p) for p in psi[m]])
            o = np.argsort(e)
            ax[0].semilogy(e[o], r[o] * 100, "o-", color=c, ms=3.2, lw=0.9,
                           label=r"$\ell=%.0f$ " % round(l, -1) + UM)
        ax[0].axhline(THR * 100, color="0.35", ls=":", lw=0.7)
        ax[0].annotate("banded", xy=(0.015, THR * 100 * 1.10), xycoords=("axes fraction", "data"),
                       ha="left", va="bottom", fontsize=fs.PT["annot"], color="0.35")
        ax[0].set_xlabel(r"$E_\mathrm{int}$ (aJ)")
        ax[0].set_ylabel(r"$\mathcal{M}$ (\%)")
        ax[0].set_ylim(1.5, 130); ax[0].set_yticks([2, 5, 10, 20, 50, 100])
        ax[0].yaxis.set_major_formatter(plt.FuncFormatter(lambda v, p: f"{v:g}"))
        ax[0].yaxis.set_minor_formatter(plt.NullFormatter())
        ax[0].legend(loc="upper left", ncol=2, columnspacing=1.0, handlelength=1.4)

        ll = np.linspace(150e-6, 520e-6, 300)
        ax[1].plot(ll * 1e6, E_th(ll), color="k", lw=1.2,
                   label=r"linear threshold")
        for c, l in zip(cols, uxi):
            m = xis == l
            e = np.array([E[x] for x in names[m]]); r = np.array([relmod(p) for p in psi[m]])
            nb, bd = e[r <= THR], e[r > THR]
            if len(nb) and len(bd):
                ax[1].plot([l, l], [max(nb), min(bd)], color=c, lw=5, alpha=.6,
                           solid_capstyle="butt", zorder=3)
            elif len(nb):
                ax[1].plot([l], [max(nb)], marker="X", color=c, ms=5.5, zorder=3)
        ax[1].axhline(E_BUOY, color="0.4", ls="--", lw=0.8)
        ax[1].annotate(r"$E_\mathrm{buoy}$", xy=(0.985, E_BUOY * 1.03),
                       xycoords=("axes fraction", "data"), ha="right", va="bottom",
                       fontsize=fs.PT["annot"], color="0.4")
        for e in sorted({round(float(E[x]), 1) for x in names}):
            ax[1].plot([154], [e], marker="_", color="0.55", ms=6, mew=0.9)
        c = 2 * np.pi * np.sqrt(2)
        ax[1].axvspan(LAM_LO * 1e3 / c, LAM_HI * 1e3 / c, color="firebrick", alpha=.10, zorder=0)
        ax[1].axvline(ELL_PROD, color="firebrick", ls="-.", lw=1.2)
        ax[1].set_xlabel(r"$\ell$ (" + UM + ")")
        ax[1].set_ylabel(r"$E_\mathrm{int}$ (aJ)")
        ax[1].set_xlim(150, 500); ax[1].set_ylim(0, 72)
        ax[1].legend(loc="lower right", handlelength=1.4)
        return {"a": [ax[0]], "b": [ax[1]]}, dict(rows=[["a", "b"]])

    o = os.path.join(OUT, "figureS_xiscan.pdf")
    fs.build(draw, o, print_width_in=fs.TEXTWIDTH, height_in=2.5)
    print("\nwrote", os.path.abspath(o))
    with open(os.path.join(DERIVED, "xiscan_table.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
    json.dump(dict(rows=out, ell_matching_Lambda_exp_um=round(ell_lam, 1),
                   E_threshold_at_that_ell_aJ=round(float(E_th(ell_lam * 1e-6)), 1),
                   classifier_validation="%d/%d" % (ok, tot), threshold=THR),
              open(os.path.join(DERIVED, "xiscan_summary.json"), "w"), indent=1)
    print("ell from the measured centroid = %.0f um; its analytic threshold %.1f aJ"
          % (ell_lam, E_th(ell_lam * 1e-6)))
    print("wrote xiscan_table.csv, xiscan_summary.json")


if __name__ == "__main__":
    main()
