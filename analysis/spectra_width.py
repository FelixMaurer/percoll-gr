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
"""Width of the measured and simulated spectra.

Inputs in data/spectra/: all_samples.npz, results_five_closure.npz (model, closure drive,
75 min), measured_profiles.npz (detrended measured profiles) and abs_spectra.npz (spectra
without normalization of the banded tubes and of the unbanded tubes in the same pictures).
Concentration C: largest fraction of the band-window power (1.2 to 5 mm) inside any
interval Lambda0 to 1.5 Lambda0.  Maxima: interior maxima of the spectrum with prominence
above 25 % of the tallest.  Windowed C: C of the spectrum of 16 mm windows of the
profile, step 2 mm.  Running this file writes data/derived/spectra_width_numbers.json.
"""
import os, sys, json
from paths import ROOT, DATA, DERIVED, OUT  # noqa: F401
import numpy as np
from scipy.signal import find_peaks
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.dont_write_bytecode = True
import spectra_compare as SC
from endstates import nyq
from wavelib import smooth

K, X, A, R = SC.K, SC.X, SC.A, SC.R
DATA5 = SC.DATA5; IT = list(R["t_min"]).index(SC.TM); IZ = SC.IZ5
FAC = 1.5; PROM = 0.25; WL, ST = 16.0, 2.0
PR = np.load(os.path.join(DATA5, "measured_profiles.npz")); AB = np.load(os.path.join(DATA5, "abs_spectra.npz"))
assert np.allclose(AB["k"], K)


def spec(z, d, pad=16):
    """unit-area Hann-windowed power spectrum of a detrended profile on the common k grid"""
    d = np.asarray(d, float) - np.mean(d); dz = abs(float(np.median(np.diff(z)))); n = len(d)
    P = np.abs(np.fft.rfft(d * np.hanning(n), pad * n)) ** 2; k = np.fft.rfftfreq(pad * n, dz)
    p = np.interp(K, k, P); return p / np.trapezoid(p, K)


def conc(p, fac=FAC):
    w = p * np.gradient(K); w = w / w.sum(); o = np.argsort(X); xs, ws = X[o], w[o]
    c = np.concatenate([[0], np.cumsum(ws)]); j = np.searchsorted(xs, xs + np.log(fac), side="right")
    return float(np.max(c[j] - c[:len(xs)]))


def nmax(p, prom=PROM):
    """interior maxima only: a spectrum still rising at the window edge does not count"""
    return int(len(find_peaks(p / p.max(), prominence=prom)[0]))


def harmonics(p, prom=PROM, tol=0.10):
    """(secondary maxima within tol of 1/3, 1/2, 2 or 3 times the tallest, all secondary maxima)"""
    q = p / p.max(); i = find_peaks(q, prominence=prom)[0]
    if len(i) < 2:
        return 0, 0
    lam = 1 / K[i]; top = lam[np.argmax(q[i])]; sec = [l for l in lam if l != top]
    return sum(any(abs(l / (top * f) - 1) < tol for f in (1 / 3, 0.5, 2.0, 3.0)) for l in sec), len(sec)


def windows(z, d):
    o = np.argsort(z); z, d = z[o], d[o]; zc, C, cen = [], [], []
    for a in np.arange(z.min(), z.max() - WL + 1e-9, ST):
        m = (z >= a) & (z < a + WL); p = spec(z[m], d[m]); zc.append(a + WL / 2); C.append(conc(p)); cen.append(SC.cen(p))
    zc, cen = np.array(zc), np.array(cen)
    return C, float(np.polyfit(zc, cen, 1)[0] * 10)            # drift of the local centroid, mm per 10 mm


def sim_profile(c):
    q = nyq(R["psi"][c, IT]); z = np.arange(q.size) * IZ; m = (z >= SC.ZWIN[0]) & (z <= SC.ZWIN[1])
    a = q[m]; return z[m], a - smooth(a, IZ, SC.HP)


def profiles(key):
    i = 0; out = []
    while "%s_z_%02d" % (key, i) in PR.files:
        out.append((PR["%s_z_%02d" % (key, i)], PR["%s_d_%02d" % (key, i)])); i += 1
    return out


def unit(p):
    p = np.clip(p, 0, None); return p / np.trapezoid(p, K)


def floor(key):
    """fraction of band-window power of the unbanded reference, and C after subtracting it (median over frames)"""
    if key.startswith("ips"):
        B = AB[key]; F = 0.5 * (AB["ips0"] + AB["ips27"])
    else:
        B = AB[key]; F = AB["hct1_in" + key[3:]]
    dC = [conc(unit(b - f)) - conc(unit(b)) for b, f in zip(B, F)]
    refs = [AB["ips0"], AB["ips27"]] if key.startswith("ips") else [AB["hct1_in" + key[3:]]]
    fr = max(np.trapezoid(np.mean(f, 0), K) / np.trapezoid(np.mean(B, 0), K) for f in refs)   # frame-averaged power
    return float(fr), float(np.max(np.abs(dC)))


def load():
    D = []
    for name, key, pub, ips, h in SC.TUBES:
        fr = A[key + "_frames"] if key + "_frames" in A.files else [A[key]]
        cs = np.where(R["tube"] == name)[0]; sp = [SC.sim_spec(R["psi"][c, IT], IZ)[0] for c in cs]
        wm = [windows(z, d) for z, d in profiles(key)]; ws = [windows(*sim_profile(c)) for c in cs]
        ff, dC = floor(key)
        D.append(dict(name=name, ips=ips, psi=h, C_m=np.array([conc(p) for p in fr]), C_s=np.array([conc(p) for p in sp]),
                      C_p=conc(A[pub]) if pub else None, N_m=np.array([nmax(p) for p in fr]), N_s=np.array([nmax(p) for p in sp]),
                      N_p=nmax(A[pub]) if pub else None, H_m=np.array([harmonics(p) for p in fr]), L_m=np.array(sum([w[0] for w in wm], [])), L_s=np.array(sum([w[0] for w in ws], [])),
                      drift_m=np.array([w[1] for w in wm]), drift_s=np.array([w[1] for w in ws]), floor=ff, dC_floor=dC,
                      C_m_fac=[float(np.median([conc(p, f) for p in fr])) for f in (1.35, 1.65)],
                      C_s_fac=[float(np.median([conc(p, f) for p in sp])) for f in (1.35, 1.65)]))
    return D


def numbers(D):
    r = lambda v: round(float(v), 3)
    z = np.arange(0, 45, 0.0275); sine45 = conc(spec(z, np.cos(2 * np.pi * z / 2.45)))
    z = np.arange(0, 16, 0.0275); sine16 = conc(spec(z, np.cos(2 * np.pi * z / 2.45)))
    return dict(factor=FAC, prominence=PROM, window_mm=WL, C_sine_2p45_45mm=r(sine45), C_sine_2p45_16mm=r(sine16),
                tubes={d["name"]: dict(C_meas=r(np.median(d["C_m"])), C_meas_frames=[r(d["C_m"].min()), r(d["C_m"].max())],
                                       C_model=r(np.median(d["C_s"])), C_model_range=[r(d["C_s"].min()), r(d["C_s"].max())],
                                       C_published=None if d["C_p"] is None else r(d["C_p"]),
                                       maxima_meas=float(np.median(d["N_m"])), maxima_meas_frames=[int(d["N_m"].min()), int(d["N_m"].max())],
                                       maxima_model=[int(d["N_s"].min()), int(d["N_s"].max())], maxima_published=d["N_p"],
                                       C16_meas=r(np.median(d["L_m"])), C16_model=r(np.median(d["L_s"])),
                                       drift_meas_mm_per_10mm=r(np.median(d["drift_m"])), drift_model_max_abs=r(np.max(np.abs(d["drift_s"]))),
                                       harmonic_secondaries=[int(d["H_m"][:, 0].sum()), int(d["H_m"][:, 1].sum())],
                                       C16_meas_q=[r(np.percentile(d["L_m"], 25)), r(np.percentile(d["L_m"], 75))],
                                       floor_fraction_frame_averaged=r(d["floor"]), max_change_C_floor_subtracted=r(d["dC_floor"]),
                                       C_meas_fac135_165=[r(v) for v in d["C_m_fac"]], C_model_fac135_165=[r(v) for v in d["C_s_fac"]])
                       for d in D})


if __name__ == "__main__":
    N = numbers(load())
    json.dump(N, open(os.path.join(DERIVED, "spectra_width_numbers.json"), "w"), indent=1)
    print(json.dumps(N, indent=1))
