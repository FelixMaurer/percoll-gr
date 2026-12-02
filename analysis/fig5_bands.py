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
"""Figure 5 and SI Figures S6 and S8: the macroscale bands.

Figure 5:
  (a) simulated end-state band map for every condition with the band-score strip,
  (b) experimental band patterns in the density gradient (Ref. maurer2025band),
  (c) the two measured inputs, n_c and the bond depth W_tw(IPS),
  (d) cohesive binding energy E_int against the buoyant stabilisation,
  (e) optical density down each of the four tubes of (b), de-grained and detrended,
  (f) measured spectra, present model and Ref. maurer2025band, one panel per sample.
SI Fig. S6 (band spacing of the IPS series) and SI Fig. S8 (band map of all conditions).
Also writes data/derived/fig2_spacing.npz, read by fig2_methods.py.
"""
import os, glob, re, csv, sys
from paths import ROOT, DATA, DERIVED, OUT  # noqa: F401
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.colors as mcolors, matplotlib.image as mpimg, matplotlib.cm as cm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from grlib import HERE, DATA, load_wtw, KEEP, HCT_LIST, EXCLUDE_HCT, PHI_GEL
import figstyle as fs
from wavelib import (detrend, fft_spacing, spectrum, band_power_fraction, smooth,
                     centroid_spacing)
from endstates import load as load_endstates, modulation, THR, ELL_PROD
import tubes as TH
import spectra_compare as SC
import spectra_panels as SP

DX_FINE = 1.041412353515625e-6
A_G, V_C, SIG_RHO = 2000 * 9.81, 9e-17, 4.0
SIGMA = (3.0 * V_C / (4.0 * np.pi)) ** (1.0 / 3.0)
E_BUOY = A_G * V_C * SIG_RHO * SIGMA * 1e18
CH = np.array([[145.7586, 134.7227, 130.9048], [-130.4334, -124.1164, -101.2598],
               [0.4656, -0.4106, -0.4582], [0.7014, 0.3524, 0.4840], [2.4949, 2.2571, 5.9188]])
BAND_LO, BAND_HI = 2.0, 5.0                     # the band-forming spectral window, mm
LAMBDA_EXP_TXT = r"2.3(2)"                     # quoted spacing: centroid over the fifty frames



C_EXP_G, C_MOD_G = "#1f5aa6", "#c0392b"


def draw_spectrum_g(b, D):
    """panel G: IPS 90 %, measurement (solid, 16th to 84th percentile of the frames shaded) and model (dashed)"""
    d = D[1]; FR = SC.A["ips90_frames"]; n = d["meas"].max()
    b.fill_between(SC.LAM, np.percentile(FR, 16, 0) / n, np.percentile(FR, 84, 0) / n, color=C_EXP_G, alpha=0.22, lw=0)
    b.plot(SC.LAM, d["meas"] / n, color=C_EXP_G, lw=1.1, label="exp.")
    s = d["sp"].mean(0); b.plot(SC.LAM, s / s.max(), color=C_MOD_G, lw=1.1, ls="--", label="model")
    SC.log_lam_axis(b); b.set_ylim(0, 1.4); b.set_ylabel("power (norm.)")
    b.legend(loc="upper right", handlelength=1.8)

def _cm(b, x):
    xc = x.astype(complex); t = (xc - b[2]) / b[3]
    return np.real(b[0] + b[1] * t / (1 + t ** b[4]) ** (1 / b[4]))


def red_cmap(pmin, pmax):
    pmin = max(float(pmin), 0.01); pmax = max(float(pmax), pmin * 1.001)
    lg = np.log10(np.linspace(pmin, pmax, 256) / 2.22); lg[np.isinf(lg)] = np.log10(1e-3)
    return mcolors.ListedColormap(
        np.clip(np.column_stack([_cm(CH[:, i], lg) for i in range(3)]), 0, 255) / 255.)


def nyq(p, n=3):
    """kill the 2-grid checkerboard of the odd central stencils (lambda = 2 dz is undamped)"""
    k = np.array([1., 2., 1.]); k /= k.sum(); q = p.copy()
    for _ in range(n):
        q = np.convolve(np.pad(q, 1, mode="edge"), k, mode="same")[1:-1]
    return q


def bandpass(p):
    n = len(p); a = p[int(0.30 * n):int(0.70 * n)]; L = len(a)
    if a.max() < 1e-12:
        return np.zeros(L), 0.0
    x = np.arange(L); a = a - np.polyval(np.polyfit(x, a, 3), x)
    F = np.fft.rfft(a); k = np.arange(len(F)); lam = np.where(k > 0, L / np.maximum(k, 1), 1e9)
    Fb = F.copy(); Fb[~((lam <= 40) & (lam >= 5))] = 0
    bp = np.fft.irfft(Fb, L)
    return bp, bp.std() / max(a.std(), 1e-9)


def main():
    fs.set_style()
    PT = fs.PT; PCT = r"\%"; UM = r"\textmu m"
    W = load_wtw(); cmap = cm.viridis; norm = plt.Normalize(20, 87)

    # ------------------------------------------------------------------ data
    names, PSI, IZ_mm = load_endstates()
    conds = []
    for nm, p in zip(names, PSI):
        h, i = [int(x) for x in re.findall(r"Hct(\d+)_IPS(\d+)", nm)[0]]
        if h in EXCLUDE_HCT:
            continue
        conds.append((h, i, p))
    conds.sort(key=lambda x: (x[1], x[0]))
    N = max(len(p) for _, _, p in conds); IZ = DX_FINE * (255 * 256) / (N - 1)
    zc = np.arange(N) * IZ * 100
    M = np.full((N, len(conds)), np.nan); sc = []
    for j, (h, i, p) in enumerate(conds):
        M[:len(p), j] = nyq(p) * 100; sc.append(modulation(p))   # band score, Eq. (relmod)
    vmax = float(np.nanpercentile(M, 99.8)); cmp2 = red_cmap(0.01, vmax)
    onx = [j for j, (_, i, _) in enumerate(conds) if i >= 60]
    Eof = {(h, i): W[(h, i)]["n_c"] * W[(h, i)]["W"] for (h, i) in KEEP}
    e_nb = [Eof[(h, i)] for (h, i, _), s_ in zip(conds, sc) if s_ <= 0.15]
    e_bd = [Eof[(h, i)] for (h, i, _), s_ in zip(conds, sc) if s_ > 0.15]
    nb, bd = max(e_nb), min(e_bd)
    tubes_img = mpimg.imread(os.path.join(DATA, "exp_tubes_hires.png"))
    fitp = {row[0]: float(row[1]) for row in csv.reader(open(os.path.join(DATA, "tweezer_fit.txt")))}
    mp = [(float(r["IPS"]), float(r["F_peak"])) for r in
          csv.DictReader(open(os.path.join(DATA, "tweezer_points.csv")))]
    tubecol = {i: cmap(norm(max(i, 20))) for i in (0, 27, 63, 90)}     # IPS = viridis, as everywhere
    tubes = TH.tubes()
    prof, bars = [], []
    for t in tubes:
        zw, dd = TH.profile(t)
        prof.append((t, zw, dd))
        bars.append(("%d" % t["ips"], band_power_fraction(zw, dd, BAND_LO, BAND_HI), tubecol[t["ips"]]))
    raw = [spectrum(zw, dd, norm="none") for _, zw, dd in prof]
    gmax = max(P.max() for _, P in raw)
    tb = [t for t, _, _ in prof if t["ips"] == 90][0]
    f = TH.centroid(tb, band=(1.2, 5.0))
    strongest = max(conds, key=lambda c: Eof[(c[0], c[1])])
    ps = nyq(strongest[2])
    Ns = len(ps); zs = np.arange(Ns) * DX_FINE * (255 * 256) / (Ns - 1) * 1e3
    ms_ = (zs > zs.max() * 0.30) & (zs < zs.max() * 0.70)
    asim = detrend(zs[ms_], ps[ms_], deg=3)
    lsim, Psim = spectrum(zs[ms_], asim); Psim = Psim * 0.55
    fsim = centroid_spacing(zs[ms_], asim, band=(1.2, 5.0))
    mk = {15: "D", 18: "o", 20: "s", 25: "^"}

    # ================================================================ shared: band map
    def draw_map(fig, axs, axm, axcb, cl, show_hct=True):
        """band-score strip (band score M of Eq. relmod) above the end-state map of `cl`."""
        Mcl = np.full((N, len(cl)), np.nan)
        for j, (h, i, p) in enumerate(cl):
            Mcl[:len(p), j] = nyq(p) * 100
        scl = [modulation(p) for _, _, p in cl]
        axs.bar(range(len(cl)), np.array(scl) * 100, width=0.75,
                color=["tab:red" if s_ > THR else "0.6" for s_ in scl])
        axs.axhline(THR * 100, ls=":", color="k", lw=.6)
        axs.set_ylabel(r"$\mathcal{M}$ (" + PCT + ")"); axs.set_ylim(0, 85); axs.set_yticks([0, 40, 80])
        plt.setp(axs.get_xticklabels(), visible=False); axs.tick_params(axis="x", length=0)
        im = axm.imshow(Mcl, aspect="auto", origin="lower", cmap=cmp2, vmin=0, vmax=vmax,
                        extent=[-.5, len(cl) - .5, zc[0], zc[-1]])
        axm.set_xticks(range(len(cl)))
        axm.set_ylabel(r"$z$ (cm)"); axm.set_yticks([1, 2, 3, 4, 5, 6])
        cb = fig.colorbar(im, cax=axcb); cb.set_label(r"$\psi$ (" + PCT + ")", labelpad=2)
        cb.set_ticks([0, 5, 10, 15, 20])
        if not show_hct:                     # one column per IPS: label the IPS only
            axm.set_xticklabels([f"{i}" for _, i, _ in cl])
            axm.set_xlabel(r"IPS (" + PCT + ")")
        else:
            axm.set_xticklabels([f"{h}" for h, _, _ in cl], fontsize=PT["small"])
            axm.tick_params(axis="x", length=2, pad=1.5)
            axm.annotate(r"Hct (" + PCT + ")", xy=(-0.012, -0.018), xycoords="axes fraction", ha="right",
                         va="top", fontsize=PT["small"], annotation_clip=False)
            axm.annotate(r"IPS (" + PCT + ")", xy=(-0.012, -0.125), xycoords="axes fraction", ha="right",
                         va="top", fontsize=PT["small"], annotation_clip=False)
            groups = []
            for j, (h, i, _) in enumerate(cl):
                if groups and groups[-1][0] == i:
                    groups[-1][2] = j
                else:
                    groups.append([i, j, j])
            for ips_val, j0, j1 in groups:
                y = -0.100
                axm.annotate("", xy=(j0 - 0.40, y), xytext=(j1 + 0.40, y),
                             xycoords=("data", "axes fraction"), textcoords=("data", "axes fraction"),
                             arrowprops=dict(arrowstyle="-", lw=0.6, color="0.3"), annotation_clip=False)
                axm.annotate(f"{ips_val}", xy=(0.5 * (j0 + j1), y - 0.022),
                             xycoords=("data", "axes fraction"), ha="center", va="top",
                             fontsize=PT["small"], annotation_clip=False)

        fig.align_ylabels([axs, axm])
        onx_ = [j for j, (_, i, _) in enumerate(cl) if i >= 60]
        for ax in (axs, axm):
            ax.axvline(min(onx_) - .5, color="g", ls="--", lw=1.0)
        return scl

    # the main figure shows one hematocrit: 20 %, or the nearest probed one where 20 % was
    # not measured at that IPS (IPS 87: 18 %)
    by_ips = {}
    for h, i, p in conds:
        by_ips.setdefault(i, []).append((h, i, p))
    sel = [min(v, key=lambda c: (abs(c[0] - 20), c[0])) for _, v in sorted(by_ips.items())]
    print("Fig. 3(a) conditions:", [(h, i) for h, i, _ in sel])

    # the strongest banding experimental column and its spectrum
    t90, z90, d90 = [(t, zw, dd) for t, zw, dd in prof if t["ips"] == 90][0]
    WIN = (1.2, 5.0)                                       # band window of the centroid (Methods)
    lam90, P90 = spectrum(z90, d90, band=(1.2, 6.0), norm="none")
    P90 = P90 / P90.max()
    cen = TH.centroid(t90, band=WIN)

    # spacing measurement of the IPS 90 tube, handed to the Fig. 2 script
    np.savez(os.path.join(DERIVED, "fig2_spacing.npz"), z=z90, d=d90, lam=lam90, P=P90, cen=cen["lam"],
             win=np.array(WIN), cen_width_k=cen["width_k"])
    import growth as GR

    # ================================================================ Fig. 5
    def draw_main(fig):
        Wf, Hf = fig.get_size_inches()
        y_bot, y_top = 3.70 / 5.675, 5.50 / 5.675
        tw = 1.25 * (y_top - y_bot) * Hf / Wf           # exp_tubes_hires.png is 1.25 wide per high
        axe = fig.add_axes([0.0, y_bot, tw, y_top - y_bot])
        xb0 = tw + 0.075; xb1 = xb0 + 0.105
        axex = fig.add_axes([xb0, y_bot, xb1 - xb0, y_top - y_bot])     # same top/bottom as (c)
        top = fig.add_gridspec(2, 2, height_ratios=[0.9, 3.4], width_ratios=[40, 1.5],
                               left=xb1 + 0.085, right=0.935, top=y_top, bottom=y_bot,
                               hspace=0.05, wspace=0.05)
        axs = fig.add_subplot(top[0, 0]); axm = fig.add_subplot(top[1, 0], sharex=axs)
        axcb = fig.add_subplot(top[1, 1])
        bot = fig.add_gridspec(1, 2, width_ratios=[1.25, 1.0], left=0.075, right=0.985,
                               top=3.20 / 5.675, bottom=1.95 / 5.675, wspace=0.22)
        axg = fig.add_subplot(bot[0]); axd = fig.add_subplot(bot[1])
        bot2 = fig.add_gridspec(1, 5, left=0.075, right=0.985, top=1.40 / 5.675, bottom=0.45 / 5.675, wspace=0.10)
        axf = [fig.add_subplot(bot2[i]) for i in range(5)]

        # (a) the four published tubes, with the 10 mm bar
        axe.imshow(tubes_img); axe.axis("off"); axe.set_anchor("C")
        mm_px = 0.030; Hh, Ww = tubes_img.shape[:2]
        x0b_, y0b = 0.04 * Ww, 1.03 * Hh
        axe.plot([x0b_, x0b_ + 10.0 / mm_px], [y0b, y0b], color="k", lw=1.6, solid_capstyle="butt",
                 clip_on=False)
        axe.text(x0b_ + 5.0 / mm_px, y0b + 0.02 * Hh, "10 mm", ha="center", va="top",
                 fontsize=PT["small"], clip_on=False)
        wt_ = int(round(1.16 * 16.0 / mm_px)); gap_ = int(round(4.0 / mm_px))
        for k_, ips_ in enumerate((0, 27, 63, 90)):
            axe.text(wt_ / 2 + k_ * (wt_ + gap_), -0.01 * Hh, r"IPS %d\%%" % ips_, ha="center", va="bottom",
                     fontsize=PT["small"], clip_on=False)

        # (b) band power of the four measured tubes
        lblx = [x[0] for x in bars]; valx = [x[1] for x in bars]; colx = [x[2] for x in bars]
        axex.bar(range(len(valx)), np.array(valx) * 100, color=colx, edgecolor="k", lw=.4, width=0.7)
        axex.set_xticks(range(len(valx))); axex.set_xticklabels(lblx, fontsize=PT["small"])
        axex.set_xlabel(r"IPS (" + PCT + ")"); axex.set_ylabel(r"band power (" + PCT + ")")
        axex.set_ylim(0, 60); axex.set_yticks([0, 20, 40, 60])

        # (c) simulated end states, one hematocrit per IPS
        draw_map(fig, axs, axm, axcb, sel, show_hct=False)

        # (d) growth rate of the same conditions, main Eq. (growth)
        k = np.linspace(0, 4.6e3, 400)
        for h, i, _ in sel:
            axg.plot(k * 1e-3, GR.sigma(k, Eof[(h, i)]) * 1e3, color=cmap(norm(i)), lw=1.0,
                     label=r"%d\%%" % i)
        axg.axhline(0, color="k", lw=0.6)
        axg.axvline(GR.k_star() * 1e-3, color="k", ls=":", lw=0.6)
        axg.set_xlim(0, 4.6); axg.set_ylim(-4.5, 6.0)
        axg.set_xlabel(r"wavenumber $k$ (mm$^{-1}$)"); axg.set_ylabel(r"growth rate $\sigma$ ($10^{-3}$\,s$^{-1}$)")
        axg.legend(loc="upper left", ncol=2, title=r"IPS", title_fontsize=PT["small"], fontsize=PT["small"],
                   handlelength=1.2, columnspacing=0.8, borderaxespad=0.3)

        # (e) E_int against E_buoy
        axd.axhspan(nb, bd, color="green", alpha=.13, lw=0)
        axd.axhline(E_BUOY, color="k", ls="--", lw=0.8)
        for (h, i) in KEEP:
            axd.plot(i, Eof[(h, i)], mk[h], ms=3.8, mfc=cmap(norm(i)), mec="k", mew=0.5, zorder=3)
        axd.set_yscale("log"); axd.set_ylim(3.5, 90)
        axd.set_yticks([5, 10, 20, 50]); axd.set_yticklabels(["5", "10", "20", "50"])
        axd.yaxis.set_minor_formatter(plt.NullFormatter())
        axd.set_xticks([25, 50, 75])
        axd.set_xlabel(r"IPS (" + PCT + ")"); axd.set_ylabel(r"energy (aJ)")
        hmk = [Line2D([0], [0], marker=mk[h], mfc="0.6", mec="k", ls="none", ms=3.5, label=r"Hct %d\%%" % h)
               for h in HCT_LIST]
        axd.legend(handles=hmk + [Line2D([0], [0], color="k", ls="--", lw=0.8, label=r"$E_\mathrm{buoy}$"),
                                  Patch(facecolor="green", alpha=.18, label="onset")],
                   loc="lower right", ncol=2, handlelength=1.0, columnspacing=0.6, borderaxespad=0.3,
                   fontsize=PT["small"])
        # (f, g) spectral comparison with the present model
        SD = SC.load()
        for i, (ax, d) in enumerate(zip(axf, SD)):
            fr = SC.A[d["name"].replace("IPS", "ips").split("_")[0] + "_frames"] if d["ips"] in (63, 90) else None
            SP.draw_spec(ax, d, frames=fr, ticks=(2, 3, 4))
            ax.set_title(SP.label(d), pad=3, fontsize=PT["small"])
            if i:
                ax.set_yticklabels([])
            else:
                ax.set_ylabel("power (norm.)"); ax.set_yticklabels(["0", "1"])
        panels = {"a": [axe], "b": [axex], "c": [axs, axm, axcb], "d": [axg], "e": [axd], "f": axf}
        return panels, dict(rows=[["a", "b", "c"], ["d", "e"], ["f"]], cols=[["a", "d", "f"]])

    r_ = fs.build(draw_main, os.path.join(OUT, "figure_5_bands.pdf"),
                  print_width_in=fs.TEXTWIDTH, height_in=5.675)
    print("problems:", r_.get("problems") if isinstance(r_, dict) else r_)

    # ================================================================ Fig. S: all conditions
    def draw_all(fig):
        g = fig.add_gridspec(2, 2, height_ratios=[0.9, 3.4], width_ratios=[40, 0.9],
                             left=0.10, right=0.93, top=0.965, bottom=0.14, hspace=0.05, wspace=0.03)
        axs = fig.add_subplot(g[0, 0]); axm = fig.add_subplot(g[1, 0], sharex=axs)
        axcb = fig.add_subplot(g[1, 1])
        scl = draw_map(fig, axs, axm, axcb, conds)
        print("all conditions, band score M (%%): unbanded %.1f-%.1f, banded %.1f-%.1f" % (
            100 * min(s for s in scl if s <= THR), 100 * max(s for s in scl if s <= THR),
            100 * min(s for s in scl if s > THR), 100 * max(s for s in scl if s > THR)))
        return {}, {}

    fs.build(draw_all, os.path.join(OUT, "figureS_allconds.pdf"),
             print_width_in=fs.TEXTWIDTH, height_in=3.3)

    print("Fig. 3(c): centroid of this frame over %.1f-%.1f mm = %.3f mm" % (WIN[0], WIN[1], cen["lam"]))

    # ================================================================ Fig. S7
    def draw_S(fig):
        g = fig.add_gridspec(1, 3, width_ratios=[0.95, 1.45, 0.50], wspace=0.34,
                             left=0.07, right=0.985, top=0.88, bottom=0.17)
        axtu = fig.add_subplot(g[0]); axsp = fig.add_subplot(g[1]); axfr = fig.add_subplot(g[2])
        for k, (t, zw, dd) in enumerate(prof):
            off = k * 4.0
            axtu.plot(dd / dd.std() + off, zw, lw=0.45, color=tubecol[t["ips"]])
        axtu.set_ylim(-0.5, max(t["column_mm"] for t in tubes) + 1)
        xr_ = max(float((dd / dd.std()).max()) + 4.0 * k for k, (_, _, dd) in enumerate(prof))
        xl_ = min(float((dd / dd.std()).min()) + 4.0 * k for k, (_, _, dd) in enumerate(prof))
        axtu.set_xlim(xl_ - 1.0, xr_ + 1.0)                       # equal margins left and right
        axtu.set_xticks([0, 4, 8, 12]); axtu.set_xticklabels([str(t["ips"]) for t in tubes])
        for lab, (t, _, _) in zip(axtu.get_xticklabels(), prof):
            lab.set_color(tubecol[t["ips"]])
        axtu.set_xlabel(r"IPS (" + PCT + ")"); axtu.set_ylabel(r"$z$ (cm)")
        axtu.set_yticks([0, 10, 20, 30, 40, 50]); axtu.set_yticklabels(["0", "1", "2", "3", "4", "5"])
        axtu.set_title("density")

        axsp.axvspan(BAND_LO, BAND_HI, color="green", alpha=.10, zorder=0, lw=0)
        for (t, zw, dd), (lt, Pt) in zip(prof, raw):
            axsp.loglog(lt, Pt / gmax, lw=1.2 if t["ips"] == 90 else 0.7,
                        color=tubecol[t["ips"]], alpha=.95 if t["ips"] == 90 else .8,
                        label=r"IPS %d\%%" % t["ips"])
        axsp.loglog(lsim, Psim, lw=1.0, color="k", ls="--",
                    label=r"model, $\ell=%.0f$ %s" % (round(ELL_PROD * 1e6, -1), UM))
        axsp.axvline(f["lam"], color=tubecol[90], ls=":", lw=0.8)
        axsp.axvline(fsim["lam"], color="k", ls=":", lw=0.8)
        xlab_ = max(f["lam"], fsim["lam"]) * 1.025                  # just right of both dotted lines
        axsp.annotate(r"model %.2f mm" % fsim["lam"], xy=(xlab_, 0.965),
                      xycoords=("data", "axes fraction"), ha="left", va="top",
                      fontsize=PT["annot"], color="k")
        axsp.annotate(r"this frame %.2f mm" % f["lam"], xy=(xlab_, 0.885),
                      xycoords=("data", "axes fraction"), ha="left", va="top",
                      fontsize=PT["annot"], color="k")
        axsp.set_xlabel(r"wavelength $\Lambda$ (mm)")
        axsp.set_ylabel("spectral power (common scale)")
        axsp.set_xlim(1.2, 9.5); axsp.set_ylim(3e-4, 30.0)
        axsp.set_xticks([1.5, 2, 3, 4, 6, 9])
        axsp.get_xaxis().set_minor_formatter(plt.NullFormatter())
        axsp.get_xaxis().set_major_formatter(plt.FuncFormatter(lambda v, p: "%g" % v))
        axsp.set_yticks([1e-3, 1e-2, 1e-1, 1e0, 1e1])
        axsp.legend(loc="upper center", bbox_to_anchor=(0.5, -0.155), ncol=3, columnspacing=0.9, handlelength=1.4,
                    borderaxespad=0.3)

        lbl = [x[0] for x in bars]; val = [x[1] for x in bars]; col = [x[2] for x in bars]
        axfr.bar(range(len(val)), np.array(val) * 100, color=col, edgecolor="k", lw=.4, width=0.7)
        axfr.set_xticks(range(len(val))); axfr.set_xticklabels(lbl)
        axfr.set_xlabel(r"IPS (" + PCT + ")")
        axfr.set_ylabel(r"power in 2--5 mm (" + PCT + ")")
        axfr.set_title("band")
        panels = {"a": [axtu], "b": [axsp], "c": [axfr]}
        return panels, dict(rows=[["a", "b", "c"]])

    fs.build(draw_S, os.path.join(OUT, "figureS_spacing.pdf"),
             print_width_in=fs.TEXTWIDTH, height_in=2.7)
    print("E_buoy = %.1f aJ ; onset window [%.1f, %.1f] aJ" % (E_BUOY, nb, bd))
    print("Lambda(IPS 90 tube) = %.3f mm  (tallest peak %.2f, band power %.2e)"
          % (f["lam"], f["lam_peak"], f["power"]))
    print("Lambda(model, ell = %.0f um) = %.3f mm" % (ELL_PROD * 1e6, fsim["lam"]))
    for lb, v, _ in bars:
        print("  band-window power, IPS %-3s = %5.1f%%" % (lb, v * 100))


if __name__ == "__main__":
    main()
