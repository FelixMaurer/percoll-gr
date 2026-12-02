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
"""Figure 2: the earlier model, a simulation, and how a band spacing is measured.

Row 1, the model of Ref. maurer2025band solved on an example (run_column_demo.py;
generic drive, ell = 300 um):
  (a) varphi(z, rho) at two times, (b) psi(z, t), (c) end-state psi(z).
Row 2, the measurement:
  (d) the IPS 90 % tube laid horizontally above its detrended optical density,
  (e) the Fourier power spectrum of that profile in the band window, with the spacing,
  (f) measured spectrum, present model and the simulation of Ref. maurer2025band for
      the sample at <psi> = 2 % (spectra_panels.draw_spec, shared with Fig. 5F).
Writes figures/figure_2_methods.pdf.
"""
import os, sys, json
from paths import ROOT, DATA, DERIVED, OUT  # noqa: F401
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import figstyle as fs
from grlib import HERE, DATA
from model_demo import load_demo, red_cmap
import spectra_compare as SC
import spectra_panels as SP

PT = fs.PT
ESTIMATOR = os.environ.get("FIG2_ESTIMATOR", "centroid")       # "peak" or "centroid"
TUBE90 = SP.C_EXP
MM_PX, BOT_MM = 0.030, 4.0                                 # tubes.strip() geometry


def main():
    fs.set_style()
    PCT = r"\%"
    D = load_demo()
    z, R, P, t_psi, phi, t_phi = D["z"], D["R"], D["P"], D["t_psi"], D["phi"], D["t_phi"]
    zmax = float(z[-1]); vmax = float(P.max()); blood = red_cmap(0.01, vmax)
    want = [min(range(len(t_phi)), key=lambda k: abs(t_phi[k] - T)) for T in (300.0, t_phi[-1])]
    zmid = (z > 0.20 * zmax) & (z < 0.80 * zmax)
    F = np.stack([phi[k] * 100 for k in want])[:, zmid, :]
    vmax_a = float(np.percentile(F[F > 0], 99.0))
    S = np.load(os.path.join(DERIVED, "fig2_spacing.npz"))
    zs, ds, lam, Pw = S["z"], S["d"], S["lam"], S["P"]
    win = tuple(S["win"])
    lam_mark = float(S["cen"]) if ESTIMATOR == "centroid" else float(lam[(lam >= win[0]) & (lam <= win[1])][
        np.argmax(Pw[(lam >= win[0]) & (lam <= win[1])])])
    ex = json.load(open(os.path.join(DERIVED, "hct4_example.json")))
    tubes = mpimg.imread(os.path.join(DATA, "exp_tubes_hires.png"))
    Ht, Wt = tubes.shape[:2]; wt = int(round(1.16 * 16.0 / MM_PX))
    t90 = tubes[:, Wt - wt:, :]
    t90h = np.transpose(t90, (1, 0, 2))[:, ::-1, :]          # z (bottom -> top) runs left -> right
    z_left = -BOT_MM; z_right = Ht * MM_PX - BOT_MM

    def draw(fig):
        # the psi color bar belongs to B only, so it sits between B and C
        top = fig.add_gridspec(1, 10, width_ratios=[0.045, 0.20, 0.62, 0.62, 0.10, 1.35, 0.045, 0.045,
                                                     0.24, 0.95],
                               left=0.075, right=0.985, top=0.965, bottom=0.56, wspace=0.0)
        cb_phi = fig.add_subplot(top[0])
        d1 = fig.add_subplot(top[2]); d2 = fig.add_subplot(top[3], sharey=d1)
        ax_e = fig.add_subplot(top[5], sharey=d1); ax_f = fig.add_subplot(top[9], sharey=d1)
        cb_psi = fig.add_subplot(top[7])
        p1, p2 = d1.get_position(), d2.get_position()
        d2.set_position([p1.x1 + 0.006, p2.y0, p2.width - 0.006, p2.height])
        bot = fig.add_gridspec(1, 3, width_ratios=[0.80, 0.88, 1.12], left=0.075, right=0.985,
                               top=0.45, bottom=0.075, wspace=0.45)
        sub = bot[0].subgridspec(1, 2, width_ratios=[0.42, 0.50], wspace=0.06)
        ax_t = fig.add_subplot(sub[0]); ax_p = fig.add_subplot(sub[1], sharey=ax_t)
        ax_s = fig.add_subplot(bot[1])
        ax_x = fig.add_subplot(bot[2])

        # (a) varphi
        ext = [R[0], R[-1], z[0], z[-1]]
        for k, ax in zip(want, (d1, d2)):
            ax.imshow(phi[k].T * 100, aspect="auto", origin="lower", cmap=blood, vmin=0, vmax=vmax_a, extent=ext)
            ax.set_xticks([1090, 1110])
            ax.text(0.07, 0.975, r"$t=%.0f$ min" % (t_phi[k] / 60), transform=ax.transAxes,
                    fontsize=PT["small"], va="top", ha="left", color="0.1")
        d1.set_ylabel(r"$z$ (cm)"); plt.setp(d2.get_yticklabels(), visible=False); d1.set_ylim(z[0], z[-1])
        pp = d1.get_position(); qq = d2.get_position()
        d1.set_xlabel(r"$\rho$ (kg\,m$^{-3}$)")
        d1.xaxis.label.set_x((qq.x1 - pp.x0) / (2 * pp.width))      # centred under both, on the row's baseline
        d1.set_title(r"$\varphi(z,\rho)$", x=(qq.x1 - pp.x0) / (2 * pp.width), pad=4)
        # (b) psi(z, t)
        ax_e.imshow(P.T, aspect="auto", origin="lower", cmap=blood, vmin=0, vmax=vmax,
                    extent=[t_psi[0] / 60, t_psi[-1] / 60, z[0], z[-1]])
        ax_e.set_xlabel(r"$t$ (min)"); plt.setp(ax_e.get_yticklabels(), visible=False)
        ax_e.set_title(r"$\psi(z,t)$", pad=4)
        # (c) end profile
        pend = P[-1]
        ax_f.plot(pend, z, lw=0.8, color="firebrick"); ax_f.set_xlim(0, float(pend.max()) * 1.06)
        ax_f.set_xlabel(r"$\psi$ (" + PCT + ")"); plt.setp(ax_f.get_yticklabels(), visible=False)
        ax_f.set_title(r"$\psi(z,t_{\mathrm{end}})$", pad=4)
        sm = plt.cm.ScalarMappable(cmap=blood, norm=plt.Normalize(0, vmax))
        cb = fig.colorbar(sm, cax=cb_psi); cb.set_label(r"$\psi$ (" + PCT + ")", labelpad=2)
        sm2 = plt.cm.ScalarMappable(cmap=blood, norm=plt.Normalize(0, vmax_a * 100))
        cb2 = fig.colorbar(sm2, cax=cb_phi)
        cb_phi.yaxis.set_ticks_position("left"); cb_phi.yaxis.set_label_position("left")
        cb2.set_label(r"$\varphi$ ($10^{-2}$\," + PCT + ")", labelpad=3)

        # (d) tube (upright, true aspect) and its profile on one z axis, 10 mm scale bar
        wmm = t90.shape[1] * MM_PX
        ax_t.imshow(t90, extent=[0, wmm, z_left, z_right], interpolation="lanczos")
        ax_t.set_aspect("equal", adjustable="box"); ax_t.set_xticks([]); ax_t.axis("off")
        xb = 0.5 * (wmm - 10.0); yb = z_left - 1.0
        ax_t.plot([xb, xb + 10.0], [yb, yb], color="k", lw=1.4, solid_capstyle="butt", clip_on=False)
        ax_t.text(xb + 5.0, yb - 1.2, "10 mm", ha="center", va="top", fontsize=PT["small"], clip_on=False)
        ax_p.plot(ds * 1e3, zs, lw=0.6, color=TUBE90)
        ax_p.set_ylim(z_left, z_right)
        ax_p.set_xlim(-160, 180); ax_p.set_xticks([-100, 0, 100])
        ax_p.set_xlabel(r"$10^{3}\,\delta\mathrm{OD}$"); ax_p.set_ylabel(r"$z$ (cm)")
        ax_p.set_yticks([0, 10, 20, 30, 40, 50, 60]); ax_p.set_yticklabels(["0", "1", "2", "3", "4", "5", "6"])
        ax_p.yaxis.set_label_position("right"); ax_p.yaxis.tick_right()
        # (e) spectrum
        m = (lam >= 1.2) & (lam <= 6.0)
        ax_s.axvspan(*win, color="green", alpha=.10, lw=0, zorder=0)
        ax_s.plot(lam[m], Pw[m] / Pw[m].max(), lw=0.9, color=TUBE90)
        ax_s.axvline(lam_mark, color="k", ls="--", lw=0.8)
        ax_s.text(lam_mark * 1.05, 0.97, r"centroid", transform=ax_s.get_xaxis_transform(),
                  ha="left", va="top", fontsize=PT["annot"])
        ax_s.set_xscale("log"); ax_s.set_xlim(1.2, 6.0); ax_s.set_ylim(0, 1.3)
        ax_s.set_xticks([1.5, 2, 3, 4, 6]); ax_s.get_xaxis().set_minor_formatter(plt.NullFormatter())
        ax_s.get_xaxis().set_major_formatter(plt.FuncFormatter(lambda v, p: "%g" % v))
        ax_s.set_xlabel(r"$\Lambda$ (mm)"); ax_s.set_ylabel("power (norm.)"); ax_s.set_yticks([0, 0.5, 1])
        ax_s.set_yticklabels(["0", "0.5", "1"])
        # (f) the sample, measurement, present model and the published simulation in one panel
        d4 = [d for d in SC.load() if d["name"] == "IPS76_2"][0]
        SP.draw_spec(ax_x, d4, ytop=1.55)
        ax_x.set_ylabel("power (norm.)"); ax_x.set_yticklabels(["0", "1"])
        ax_x.set_title(SP.label(d4), pad=4)
        ax_x.legend(handles=SP.handles(), loc="upper left", ncol=2, handlelength=1.8, columnspacing=1.0, borderaxespad=0.3)
        panels = {"a": [cb_phi, d1, d2], "b": [ax_e, cb_psi], "c": [ax_f], "d": [ax_t, ax_p], "e": [ax_s],
                  "f": [ax_x]}
        return panels, dict(rows=[["a", "b", "c"], ["d", "e", "f"]], cols=[["a", "d"]])

    fs.build(draw, os.path.join(OUT, "figure_2_methods.pdf"), print_width_in=fs.TEXTWIDTH, height_in=5.1)
    print("estimator:", ESTIMATOR, " Lambda marked = %.3f mm" % lam_mark)


if __name__ == "__main__":
    main()
