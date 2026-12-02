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
"""Spectra of the measured and simulated band profiles on a common grid.

Inputs in data/spectra/: results_five_closure.npz (N = 1024, ell = 270 um, three seeds),
n1024_*.npz (ell scan), all_samples.npz (measured and published spectra on the common
k grid).
Spectrum: three-point filter, column 12-57 mm, Gaussian high pass 8 mm, Hann window,
unit area on k in 1/5 to 1/1.2 per mm.  Centroid: power-weighted mean of k over that
window, inverted.  W1: earth mover's distance between two unit-area spectra in ln(Lambda).
Running this file writes data/derived/spectra_numbers.json, the source of the numbers
quoted in the text.
"""
import os, sys, json
from paths import ROOT, DATA, DERIVED, OUT  # noqa: F401
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from endstates import nyq
from wavelib import smooth
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib import cm
from matplotlib.lines import Line2D

DATA5 = os.path.join(DATA, "spectra")
A = np.load(os.path.join(DATA5, "all_samples.npz")); K = A["k"]; LAM = 1 / K; X = -np.log(K)
R = np.load(os.path.join(DATA5, "results_five_closure.npz")); IZ5 = float(R["IZ_mm"]); ELL = float(R["ell_um"])
LS = 2 * np.pi * np.sqrt(2) * ELL / 1000
ZWIN = (12.0, 57.0); HP = 8.0; TM = 75; CPUB = "#e08a1e"; REF = "Maurer et al. 2025"
TUBES = [("IPS63_3", "ips63", None, 63, 3), ("IPS90_3", "ips90", None, 90, 3),
         ("IPS76_2", "hct2", "pub2", 76, 2), ("IPS76_3", "hct3", "pub3", 76, 3), ("IPS76_4", "hct4", "pub4", 76, 4)]
cmap = cm.viridis; norm = plt.Normalize(20, 87)
HAIR = [pe.withStroke(linewidth=1.7, foreground="0.25")]


def W1(p, q):
    P = np.concatenate([[0], np.cumsum(0.5 * (p[1:] + p[:-1]) * np.diff(K))])
    Q = np.concatenate([[0], np.cumsum(0.5 * (q[1:] + q[:-1]) * np.diff(K))])
    D = np.abs(P - Q)
    return float(np.sum(0.5 * (D[1:] + D[:-1]) * np.abs(np.diff(X))))


def cen(p):
    return float(1.0 / (np.trapezoid(p * K, K) / np.trapezoid(p, K)))


def sim_spec(psi, IZ, pad=16):
    q = nyq(psi); z = np.arange(q.size) * IZ; m = (z >= ZWIN[0]) & (z <= ZWIN[1])
    a = q[m]; d = a - smooth(a, IZ, HP); M = float(d.std() / max(a.mean(), 1e-12))
    d = d - d.mean(); n = len(d)
    P = np.abs(np.fft.rfft(d * np.hanning(n), pad * n)) ** 2; k = np.fft.rfftfreq(pad * n, IZ)
    p = np.interp(K, k, P)
    return p / np.trapezoid(p, K), M


def load():
    it = list(R["t_min"]).index(TM); out = []
    for name, key, pub, ips, h in TUBES:
        cs = np.where(R["tube"] == name)[0]; meas = A[key]
        P = [sim_spec(R["psi"][c, it], IZ5) for c in cs]; sp = np.array([p[0] for p in P])
        out.append(dict(name=name, ips=ips, psi=h, meas=meas, sp=sp, M=np.array([p[1] for p in P]),
                        cens=np.array([cen(s) for s in sp]), w=np.array([W1(s, meas) for s in sp]), cen_m=cen(meas),
                        sd=float(np.std([cen(f) for f in A[key + "_frames"]])) if key + "_frames" in A.files else np.nan,
                        pub=A[pub] if pub else None, cen_p=cen(A[pub]) if pub else np.nan, w_p=W1(A[pub], meas) if pub else np.nan))
    return out


def ell_scan(key, files):
    """{ell: (centroids, W1)} per seed at twice the measured drive, 75 min (class width zero)"""
    tgt = A[key]; out = {}
    for fn in files:
        S = np.load(os.path.join(DATA5, fn)); iz = float(S["IZ_mm"]); s = list(S["t_min"]).index(TM)
        for l in np.unique(S["ell_um"]):
            cs = np.where((S["ell_um"] == l) & (S["f"] == 2.0))[0]
            P = [sim_spec(S["psi"][c, s], iz)[0] for c in cs]
            out[int(l)] = (np.array([cen(p) for p in P]), np.array([W1(p, tgt) for p in P]))
    return out


def outline(cont):
    cont[0].set_path_effects(HAIR)
    for art in list(cont[1]) + list(cont[2]):
        art.set_path_effects(HAIR)


def draw_centroids(a, D, PT):
    a.axhline(LS, color="k", lw=0.8, ls="--", zorder=1)
    for i, d in enumerate(D):
        c = cmap(norm(d["ips"])); kw = dict(capsize=1.2, elinewidth=0.6, zorder=3)
        yerr = None if np.isnan(d["sd"]) else d["sd"]
        a.errorbar(i - 0.18, d["cen_m"], yerr=yerr, fmt="o", ms=4, mfc=c, mec="k", mew=0.5, ecolor="k", **kw)
        m = d["cens"].mean()
        e = a.errorbar(i, m, yerr=[[m - d["cens"].min()], [d["cens"].max() - m]], fmt="o", ms=4, mfc="white", mec=c, mew=1.0, ecolor=c, **kw)
        if d["ips"] == 90:
            outline(e)
        if not np.isnan(d["cen_p"]):
            a.plot(i + 0.18, d["cen_p"], "^", ms=4, mfc="white", mec=CPUB, mew=1.0, zorder=3)
    a.set_xticks(range(5)); a.set_xticklabels(["%d\n%d" % (d["ips"], d["psi"]) for d in D])
    a.set_xlim(-0.55, 4.55); a.set_ylim(1.9, 4.1); a.set_ylabel("centroid (mm)")
    a.annotate(r"IPS (\%)", xy=(-0.03, 0), xycoords="axes fraction", xytext=(0, -4.4), textcoords="offset points", ha="right", va="top", fontsize=PT["tick"])
    a.annotate(r"$\langle\psi\rangle$ (\%)", xy=(-0.03, 0), xycoords="axes fraction", xytext=(0, -12.0), textcoords="offset points", ha="right", va="top", fontsize=PT["tick"])
    a.text(4.5, LS + 0.03, r"$\Lambda^*$", fontsize=PT["annot"], ha="right", va="bottom")
    h = [Line2D([], [], ls="", marker="o", ms=4, mfc="0.5", mec="k", mew=0.5, label="exp."),
         Line2D([], [], ls="", marker="o", ms=4, mfc="white", mec="0.5", mew=1.0, label="model"),
         Line2D([], [], ls="", marker="^", ms=4, mfc="white", mec=CPUB, mew=1.0, label=REF)]
    a.legend(handles=h, loc="upper left", ncol=3, columnspacing=0.9, handletextpad=0.2)


def log_lam_axis(b, ticks=(1.5, 2, 3, 4, 5)):
    b.set_xscale("log"); b.set_xlim(1.2, 5.0); b.set_yticks([0, 1])
    b.set_xticks(list(ticks)); b.get_xaxis().set_minor_formatter(plt.NullFormatter())
    b.get_xaxis().set_major_formatter(plt.FuncFormatter(lambda v, p: "%g" % v))
    b.set_xlabel(r"$\Lambda$ (mm)")


def draw_spectrum(b, D):
    d = D[1]; c = cmap(norm(d["ips"])); FR = A["ips90_frames"]; n = d["meas"].max()
    b.fill_between(LAM, np.percentile(FR, 16, 0) / n, np.percentile(FR, 84, 0) / n, color=c, alpha=0.35, lw=0)
    b.plot(LAM, d["meas"] / n, color=c, lw=1.1, label="exp.", path_effects=HAIR)
    s = d["sp"].mean(0); b.plot(LAM, s / s.max(), color=c, lw=1.1, ls="--", label="model", path_effects=HAIR)
    log_lam_axis(b); b.set_ylim(0, 1.4); b.set_ylabel("power (norm.)")
    b.legend(loc="upper right", handlelength=1.8)


def numbers(D, S90, S4):
    F = [(round(d["cen_m"], 3), round(float(d["cens"].mean()), 3)) for d in D]
    dif = [abs(a - b) for a, b in F]; cm_ = [d["cen_m"] for d in D]
    H = D[2:]
    out = dict(Lambda_star=round(LS, 3), ell_um=ELL,
               tubes={d["name"]: dict(cen_meas=round(d["cen_m"], 3), cen_model=round(float(d["cens"].mean()), 3), cen_model_min=round(float(d["cens"].min()), 3),
                                      cen_model_max=round(float(d["cens"].max()), 3), frame_sd=None if np.isnan(d["sd"]) else round(d["sd"], 3),
                                      cen_published=None if np.isnan(d["cen_p"]) else round(d["cen_p"], 3), W1_model=round(float(d["w"].mean()), 3),
                                      W1_published=None if np.isnan(d["w_p"]) else round(d["w_p"], 3), M_model_median=round(float(np.median(d["M"])), 3)) for d in D},
               mean_abs_diff_five=round(float(np.mean(dif)), 3), mean_abs_diff_hct=round(float(np.mean(dif[2:])), 3),
               mean_abs_diff_published_hct=round(float(np.mean([abs(d["cen_p"] - d["cen_m"]) for d in H])), 3),
               published_minus_measured=[round(d["cen_p"] - d["cen_m"], 3) for d in H],
               measured_sd_five=round(float(np.std(cm_, ddof=1)), 3), measured_mean_five=round(float(np.mean(cm_)), 3),
               same_profile_hct=bool(np.allclose(D[2]["sp"], D[3]["sp"], rtol=1e-6) and np.allclose(D[3]["sp"], D[4]["sp"], rtol=1e-6)),
               ell_scan_ips90={str(l): dict(cen=round(float(v[0].mean()), 3), W1=round(float(v[1].mean()), 3)) for l, v in sorted(S90.items())},
               ell_scan_hct4={str(l): dict(cen=round(float(v[0].mean()), 3), W1=round(float(v[1].mean()), 3)) for l, v in sorted(S4.items())})
    return out


if __name__ == "__main__":
    D = load()
    S90 = ell_scan("ips90", ["n1024_ips90.npz"]); S4 = ell_scan("hct4", ["n1024_hct4.npz", "n1024_hct4_bracket.npz"])
    N = numbers(D, S90, S4)
    json.dump(N, open(os.path.join(DERIVED, "spectra_numbers.json"), "w"), indent=1)
    print(json.dumps(N, indent=1))
