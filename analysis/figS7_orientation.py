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
"""Orientation of the pattern: growth in the plane against growth along the axis.
-> ../figureS_orientation.png, orientation_table.csv, orientation_summary.json

The reduction to one dimension is exact -- a state uniform in every horizontal
plane feels no horizontal force -- but it is not, by itself, preferred.  If the
interaction kernel depends on the modulus of the wavevector alone, a mode across
the tube grows exactly as fast as one along it, and the buoyant term of the
imposed gradient acts on the axial component only, so it penalises bands rather
than selecting them.  Something has to break the tie the other way.

The pair structure supplies it.  A red cell is a disc that bonds face to face, so
its pair correlation is uniaxial: the second moment is a tensor, with a shorter
stiffness length along the stacking axis than across it.  A shorter stiffness
length allows a faster peak growth rate, and the axial branch wins as soon as the
advantage exceeds the buoyant penalty,

    xi_par / xi_perp  <  sqrt(1 - sigma_buoy / sigma_max) .

This script measures the left-hand side from the directed against the undirected
pair correlation, evaluates the right-hand side from the measured drive and the
calibrated stiffness length, and locates the drive at which the two cross.  The
comparison of that drive with the range in which the solver actually bands is the
numerical experiment.
"""
import os, sys, csv, json, glob, re
from paths import ROOT, DATA, DERIVED, OUT  # noqa: F401
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import figstyle as fs
from grlib import (HERE, DATA, load_gr, load_wtw, first_peak, KEEP, EXCLUDE_DIRECTED,
                   EXCLUDE_HCT)
from conditions import K_NU
from endstates import load as load_endstates, modulation, THR

# ---- solver constants (constants.cu, at 2000 g) ---------------------------
H_BETA, H_ALPHA = 7.4e23, 2e-5
G_GRAD = 8.0 / 0.06                 # prepared gradient, PL / gradL = 133.3 kg m^-4
SIG_BUOY = H_ALPHA * G_GRAD         # 2.67e-3 s^-1
PSI0 = 0.030                        # loading held by the solver in the interior
XI_CAL = 270.6e-6                  # calibrated axial stiffness length
R_CONFOCAL = 30.0                   # reach of the confocal field of view, um
R_READ = 15.0                       # largest limit at which every directed curve exists


def m2(r, g, lo, hi):
    """<r^2> = int r^4 g dr / int r^2 g dr, the second-moment length squared x 6."""
    m = (r >= lo) & (r <= hi)
    if m.sum() < 4:
        return np.nan
    return np.trapezoid(g[m] * r[m] ** 4, r[m]) / np.trapezoid(g[m] * r[m] ** 2, r[m])


def anisotropy_vs_R(Rs):
    """xi_par/xi_perp and xi_perp against the upper limit of the moment integral.

    The directed curve is taken in the shell-equivalent form g_par/r^2 in which it
    is compared with the undirected one throughout the paper; both integrals start
    at the inner edge of the first coordination shell and run to the same R, so the
    ratio is a property of the shape of the correlation and not of either
    normalisation.
    """
    G = load_gr()
    ratio, xiperp = {}, {}
    for R in Rs:
        v, x = [], []
        for (h, i) in KEEP:
            if (h, i) in EXCLUDE_DIRECTED or ("directed", h, i) not in G:
                continue
            ru, _, gu = G[("undirected", h, i)]
            rd, gd, _ = G[("directed", h, i)]
            if rd.max() < R or ru.max() < R:
                continue
            lo = ru[first_peak(ru, gu)[0]]
            a, b = m2(rd, gd / np.maximum(rd, 1e-9) ** 2, lo, R), m2(ru, gu, lo, R)
            if np.isfinite(a) and np.isfinite(b) and b > 0:
                v.append(np.sqrt(a / b)); x.append(np.sqrt(b / 6.0))
        if v:
            ratio[R] = (float(np.median(v)), float(min(v)), float(max(v)), len(v))
            xiperp[R] = float(np.median(x))
    return ratio, xiperp


def main():
    fs.set_style()
    W = load_wtw()
    Rs = [3.1, 4, 5, 6, 8, 10, 12, 15]
    ratio, xiperp = anisotropy_vs_R(Rs)
    r_shell = ratio[Rs[0]][0]; r_edge = ratio[R_READ][0]
    print("anisotropy xi_par/xi_perp")
    for R in Rs:
        m_, lo_, hi_, n_ = ratio[R]
        print("  R = %5.1f um : %.3f  (%.3f-%.3f, n=%d)   xi_perp = %.2f um"
              % (R, m_, lo_, hi_, n_, xiperp[R]))

    # ---- the solver's own answer: band score against the measured drive ----
    names, PSI, _ = load_endstates()
    sim = []
    for nm, p in zip(names, PSI):
        h, i = [int(x) for x in re.findall(r"Hct(\d+)_IPS(\d+)", nm)[0]]
        if h in EXCLUDE_HCT or (h, i) not in W:
            continue
        sim.append((W[(h, i)]["n_c"] * W[(h, i)]["W"], modulation(p), h, i))
    sim.sort()
    E_nb = max(E for E, s, _, _ in sim if s <= THR)
    E_bd = min(E for E, s, _, _ in sim if s > THR)
    print("solver onset window: %.1f to %.1f aJ  (ell = %.0f um)"
          % (E_nb, E_bd, XI_CAL * 1e6))

    # ---- the two branches ----
    # sigma_max^0 = H_beta psi_0 |nu| / (4 xi_par^2)  is linear in E_int
    kk = H_BETA * PSI0 * K_NU * 1e-18 / (4.0 * XI_CAL ** 2)          # s^-1 per aJ
    E_any = SIG_BUOY / kk                                            # any pattern grows
    # axial beats in plane when kk E (1 - r^2) > sigma_buoy
    E_ax = SIG_BUOY / (kk * (1.0 - r_edge ** 2))
    print("thresholds on E_int:  any pattern %.1f aJ   axial mode wins %.1f aJ "
          "(anisotropy read at R = %.0f um)" % (E_any, E_ax, R_READ))
    print("   with the first-shell anisotropy %.3f the axial threshold would be %.0f aJ"
          % (r_shell, SIG_BUOY / (kk * (1.0 - r_shell ** 2))))

    # ------------------------------------------------------------------ figure
    UM = r"\textmu m"
    E0 = max(E for E, _, _, _ in sim)
    pref = H_BETA * PSI0 * K_NU * E0 * 1e-18
    k = np.logspace(np.log10(2 * np.pi / 4e-2), np.log10(2 * np.pi / 3e-4), 900)
    lam_mm = 2 * np.pi / k * 1e3
    s_ax = pref * (k ** 2 - XI_CAL ** 2 * k ** 4) - SIG_BUOY
    s_tr = pref * (k ** 2 - (XI_CAL / r_edge) ** 2 * k ** 4)
    top = (s_ax + SIG_BUOY).max() * 1e3
    lam_pk = 2 * np.pi * np.sqrt(2) * XI_CAL * 1e3

    def draw(fig):
        gs = fig.add_gridspec(1, 3, left=0.07, right=0.94, top=0.97, bottom=0.16, wspace=0.36)
        ax = [fig.add_subplot(gs[j]) for j in range(3)]

        # (a) the two branches of sigma(k) at the strongest measured condition
        ax[0].semilogx(lam_mm, s_ax * 1e3, color="tab:red", lw=1.3,
                       label=r"axial, $k_\perp=0$")
        ax[0].semilogx(lam_mm, s_tr * 1e3, color="tab:blue", lw=1.3, ls="--",
                       label=r"in plane, $k_z=0$")
        ax[0].semilogx(lam_mm, (s_ax + SIG_BUOY) * 1e3, color="0.6", lw=0.8, ls=":",
                       label="axial, buoyancy off")
        ax[0].axhline(0, color="0.6", lw=.6)
        ax[0].set_ylim(-0.48 * top, 1.62 * top)
        ax[0].annotate("", xy=(lam_pk, s_ax.max() * 1e3),
                       xytext=(lam_pk, (s_ax.max() + SIG_BUOY) * 1e3),
                       arrowprops=dict(arrowstyle="<->", color="0.35", lw=0.8,
                                       shrinkA=0, shrinkB=0, mutation_scale=6))
        ax[0].text(lam_pk * 1.12, (s_ax.max() + 0.5 * SIG_BUOY) * 1e3,
                   r"$\sigma_\mathrm{buoy}$", fontsize=fs.PT["annot"], color="0.3", va="center")
        ax[0].set_xlabel(r"wavelength $2\pi/k$ (mm)")
        ax[0].set_ylabel(r"growth rate $\sigma$ ($10^{-3}\,$s$^{-1}$)")
        ax[0].set_xlim(1.0, 20); ax[0].legend(loc="upper right", handlelength=1.4)
        ax[0].set_xticks([1, 2, 5, 10, 20])
        ax[0].set_yticks([-2, 0, 2, 4, 6, 8])
        ax[0].xaxis.set_major_formatter(plt.FuncFormatter(lambda v, p: f"{v:g}"))
        ax[0].xaxis.set_minor_formatter(plt.NullFormatter())

        # (b) the measured anisotropy has not converged either
        rr = np.array(Rs); med = np.array([ratio[R][0] for R in Rs])
        lo = np.array([ratio[R][1] for R in Rs]); hi = np.array([ratio[R][2] for R in Rs])
        ax[1].fill_between(rr, lo, hi, color="0.75", alpha=.45, label="range, 14 conditions")
        ax[1].plot(rr, med, "o-", color="k", lw=1.1, ms=3.5, label="median")
        ax[1].axhline(np.sqrt(1 - SIG_BUOY / (kk * E0)), color="tab:red", ls="-.", lw=1.0,
                      label=r"required at $E_\mathrm{int}=%.0f$ aJ" % E0)
        ax[1].axvspan(R_READ, R_CONFOCAL, color="0.9", zorder=0)
        ax[1].set_xticks([5, 10, 15, 20, 25, 30])
        ax[1].get_xaxis().set_major_formatter(plt.FuncFormatter(lambda v, p: f"{v:g}"))
        ax[1].get_xaxis().set_minor_formatter(plt.NullFormatter())
        ax[1].set_xlabel(r"$R$ (" + UM + ")")
        ax[1].set_ylabel(r"$\ell_\parallel/\ell_\perp$")
        ax[1].set_ylim(0.38, 1.03); ax[1].legend(loc="lower left")

        # (c) the numerical experiment
        Ee = np.linspace(4, 70, 500)
        ax[2].plot(Ee, (kk * Ee - SIG_BUOY) * 1e3, color="tab:red", lw=1.3, label="axial peak")
        ax[2].plot(Ee, kk * Ee * r_edge ** 2 * 1e3, color="tab:blue", lw=1.3, ls="--",
                   label="in-plane peak")
        ax[2].axhline(0, color="0.6", lw=.6)
        ax[2].axvspan(E_nb, E_bd, color="green", alpha=.16, zorder=0)
        ax[2].axvline(E_ax, color="k", ls="-.", lw=1.0)
        axb = ax[2].twinx()
        axb.scatter([E for E, s, _, _ in sim], [100 * s for _, s, _, _ in sim],
                    marker="s", s=14, linewidths=0.5,
                    facecolor=["tab:red" if s > THR else "w" for _, s, _, _ in sim],
                    edgecolor="0.25", zorder=4, label="solver band score")
        axb.set_ylabel(r"band score $\mathcal{M}$ (\%)")
        axb.set_ylim(-3, 100 * max(0.85, max(s for _, s, _, _ in sim) * 1.15))
        axb.axhline(100 * THR, color="0.4", ls=":", lw=.7)
        ax[2].set_xlabel(r"$E_\mathrm{int}$ (aJ)")
        ax[2].set_ylabel(r"$\sigma_\mathrm{max}$ ($10^{-3}\,$s$^{-1}$)")
        ax[2].legend(loc="lower right", handlelength=1.4, handletextpad=0.5)
        return ({"a": [ax[0]], "b": [ax[1]], "c": [ax[2], axb]},
                dict(rows=[["a", "b", "c"]]))

    out = os.path.join(OUT, "figureS_orientation.pdf")
    fs.build(draw, out, print_width_in=fs.TEXTWIDTH, height_in=2.4)
    print("wrote", os.path.abspath(out))

    with open(os.path.join(DERIVED, "orientation_table.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["R_um", "ratio_median", "ratio_min", "ratio_max", "n", "xi_perp_um"])
        for R in Rs:
            m_, lo_, hi_, n_ = ratio[R]
            w.writerow([R, round(m_, 4), round(lo_, 4), round(hi_, 4), n_, round(xiperp[R], 3)])
    json.dump(dict(ratio_first_shell=r_shell, ratio_at_R15=r_edge,
                   E_any_aJ=E_any, E_axial_aJ=E_ax, solver_window_aJ=[E_nb, E_bd],
                   sigma_buoy=SIG_BUOY, xi_cal_um=XI_CAL * 1e6,
                   sigma_max_per_aJ=kk),
              open(os.path.join(DERIVED, "orientation_summary.json"), "w"), indent=1)
    print("wrote orientation_table.csv, orientation_summary.json")


if __name__ == "__main__":
    main()
