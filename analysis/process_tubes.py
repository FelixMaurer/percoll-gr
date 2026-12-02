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
"""Measure psi(z) and the band spacing from the IPS-concentration tubes.

Input: raw camera files developed to 16-bit sRGB TIFF with RawTherapee (develop.pp3,
the same profile the RBC-to-RGB colour calibration was made with):

    rawtherapee-cli -o dev/IMG_xxxx.tif -p develop.pp3 -t -b16 -Y -c raw/IMG_xxxx.CR3

For each frame the script locates every tube from its blood column, straightens it
on its two walls, calibrates the length scale on the 16 mm inner diameter, inverts the
photographic colour model row by row to give psi(z), and measures the band spacing.
The functions are used by tubes.py; the command-line run needs the raw frames.
"""
import argparse, os, sys, csv
import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
from wavelib import detrend, fft_spacing, peak_spacing, smooth, centroid_spacing, \
    band_power_fraction, search_band                                     # noqa: E402

ID_MM = 16.0                      # tube inner diameter, the length standard
SIGMA_PX_MM = 0.10                # de-graining, well below any band spacing
SIGMA_HP_MM = 8.0                 # Gaussian baseline for the high pass
TRIM_MM = (4.0, 5.0)              # cut from the bottom and top of the blood column
BAND_LO, BAND_HI = 2.0, 5.0
SEARCH = (1.5, 6.0)               # wavelengths the column can resolve as bands

# ---- photographic colour model (colorModel.chBfit, as in plotter_python.py) ----
CH_B_FIT = np.array([
    [145.7586,  134.7227,  130.9048],
    [-130.4334, -124.1164, -101.2598],
    [  0.4656,   -0.4106,   -0.4582],
    [  0.7014,    0.3524,    0.4840],
    [  2.4949,    2.2571,    5.9188],
])


def _cm(b, x):
    xc = np.asarray(x).astype(complex)
    t = (xc - b[2]) / b[3]
    return np.real(b[0] + b[1] * t / (1 + t ** b[4]) ** (1 / b[4]))


def psi_to_rgb(psi_pct):
    """psi in per cent -> RGB in 0..255, the calibrated suspension colour."""
    lg = np.log10(np.maximum(np.asarray(psi_pct, float), 1e-6) / 2.22)
    return np.clip(np.stack([_cm(CH_B_FIT[:, i], lg) for i in range(3)], -1), 0, 255)


def build_lut(n=6000, lo=0.01, hi=80.0):
    psi = np.logspace(np.log10(lo), np.log10(hi), n)
    return psi, psi_to_rgb(psi)


def redness(rgb):
    return rgb[..., 0] - 0.5 * (rgb[..., 1] + rgb[..., 2])


def wall_edges(mask, min_run=20):
    n = mask.shape[0]
    L = np.full(n, np.nan); R = np.full(n, np.nan)
    for i in range(n):
        idx = np.flatnonzero(mask[i])
        if idx.size > min_run:
            L[i], R[i] = idx[0], idx[-1]
    return L, R


def find_tubes(rgb, frac=0.30):
    """Column x-ranges that carry a blood column."""
    H, W = rgb.shape[:2]
    red = redness(rgb)
    hit = (red > frac * np.percentile(red, 99.5)).sum(axis=0)
    runs, s = [], None
    for x in range(W):
        if hit[x] > 0.03 * H and s is None:
            s = x
        elif hit[x] <= 0.03 * H and s is not None:
            if x - s > 0.01 * W:
                runs.append((s, x))
            s = None
    if s is not None and W - s > 0.01 * W:
        runs.append((s, W))
    return runs


def straighten(sub, thr):
    """Rotate a single-tube crop so its walls are vertical."""
    L, R = wall_edges(redness(sub) > thr)
    rows = np.flatnonzero(np.isfinite(L) & np.isfinite(R))
    if rows.size < 50:
        return sub, 0.0
    # index through `rows` rather than over a contiguous span starting at rows[0]:
    # the finite rows need not be contiguous, and a gap in the column puts NaNs
    # into the fit and returns a NaN angle
    sel = rows[int(0.10 * rows.size):int(0.80 * rows.size)]
    slope = 0.5 * (np.polyfit(sel, L[sel], 1)[0] + np.polyfit(sel, R[sel], 1)[0])
    ang = np.degrees(np.arctan(slope))
    h, w = sub.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), -ang, 1.0)
    return cv2.warpAffine(sub, M, (w, h), flags=cv2.INTER_CUBIC,
                          borderMode=cv2.BORDER_REPLICATE), ang


def process_frame(path, out_prefix, verbose=True):
    raw = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise SystemExit("cannot read " + path)
    rgb = raw[..., ::-1].astype(np.float64)
    rgb = rgb / 257.0 if rgb.max() > 300 else rgb          # 16-bit -> 0..255
    H, W = rgb.shape[:2]
    thr = 0.35 * np.percentile(redness(rgb), 99.5)
    runs = find_tubes(rgb)
    if verbose:
        print("%s: %dx%d, %d tubes at %s"
              % (os.path.basename(path), W, H, len(runs),
                 ", ".join("x=%d-%d" % r for r in runs)))

    psi_grid, lut = build_lut()
    out = []
    for n, (x0, x1) in enumerate(runs):
        pad = int(0.45 * (x1 - x0))
        sub = rgb[:, max(0, x0 - pad):min(W, x1 + pad)]
        # threshold from this tube alone: the pale, low-depletant columns are much
        # less red than the dark ones, and one frame-wide threshold misses them
        thr_l = 0.35 * np.percentile(redness(sub), 99.5)
        st, ang = straighten(sub, thr_l)

        L2, R2 = wall_edges(redness(st) > thr_l)
        rows2 = np.flatnonzero(np.isfinite(L2) & np.isfinite(R2))
        sel2 = rows2[int(0.10 * rows2.size):int(0.80 * rows2.size)]
        id_px = float(np.median((R2 - L2)[sel2]))
        mm_per_px = ID_MM / id_px
        xc = 0.5 * (np.nanmedian(L2[sel2]) + np.nanmedian(R2[sel2]))

        half = int(0.30 * id_px)
        col = st[:, int(xc) - half:int(xc) + half].mean(axis=1)
        pr = redness(col)
        med = np.median(pr[pr > 0.5 * pr.max()])
        blood = np.flatnonzero(pr > 0.25 * med)
        top, bot = blood[0], blood[-1]
        col_mm = (bot - top) * mm_per_px

        # normalise on the cell-free region just above the column, which absorbs
        # illumination, white balance and the glass in one gain
        n8, n2 = int(8.0 / mm_per_px), int(2.0 / mm_per_px)
        sup = col[max(0, top - n8):max(1, top - n2)].mean(axis=0)
        gain = psi_to_rgb(0.02) / np.maximum(sup, 1e-6)

        d = ((lut[None, :, :] - np.clip(col * gain, 0, 255)[:, None, :]) ** 2).sum(axis=2)
        k = np.argmin(d, axis=1)
        psi = psi_grid[k]
        resid = np.sqrt(d[np.arange(len(k)), k])
        z = (bot - np.arange(len(col))) * mm_per_px

        out.append(dict(tube=n, bore_px=id_px, mm_per_px=mm_per_px, tilt=ang,
                        column_mm=col_mm, top=int(top), bot=int(bot),
                        z=z, psi=psi, resid=resid, xc=float(xc), img=st))
        if verbose:
            m = (z >= 0) & (z <= col_mm)
            print("   tube %d: bore %.0f px -> %.2f um/px, tilt %+.2f deg, column %.1f mm"
                  ", psi %.1f-%.1f%% (median %.1f), gain %s, residual %.1f/255"
                  % (n, id_px, mm_per_px * 1e3, ang, col_mm, psi[m].min(), psi[m].max(),
                     np.median(psi[m]), np.round(gain, 3), resid[m].mean()))
    return out


def autocorr(z, a, lo=1.2, hi=12.0, min_h=0.15):
    """First genuine side maximum of the autocorrelation: (lag, height).

    This is the estimator that actually requires periodicity.  A band train
    repeats and puts a maximum at its spacing (and often at twice it); a mottled
    or monotone column has an autocorrelation that only decays, and returns
    nothing.  Used here to decide which columns are banded at all.
    """
    from scipy.signal import find_peaks
    dz = abs(float(np.median(np.diff(z))))
    x = np.asarray(a, float) - np.mean(a)
    n = len(x)
    ac = np.correlate(x, x, "full")[n - 1:]
    ac = ac / ac[0]
    lags = np.arange(n) * dz
    pk, _ = find_peaks(ac, height=min_h)
    pk = [q for q in pk if lo < lags[q] < hi]
    if not pk:
        return dict(lam=float("nan"), height=0.0, harmonics=0)
    q = pk[0]
    harm = sum(1 for r in pk if abs(lags[r] / lags[q] - round(lags[r] / lags[q])) < 0.15)
    return dict(lam=float(lags[q]), height=float(ac[q]), harmonics=int(harm))


def measure(t, trim=TRIM_MM, sigma=SIGMA_PX_MM, hp=SIGMA_HP_MM):
    z, psi, mmpx, col = t["z"], t["psi"], t["mm_per_px"], t["column_mm"]
    o = np.argsort(z); z, psi = z[o], psi[o]
    m = (z >= trim[0]) & (z <= col - trim[1])
    zw = z[m]
    d = smooth(psi[m], mmpx, sigma)
    d = d - smooth(d, mmpx, hp)
    return zw, d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("frames", nargs="*", default=["0856", "0857", "0858", "0871"])
    a = ap.parse_args()
    rows = []
    for fr in a.frames:
        ts = process_frame(os.path.join(HERE, "dev", "IMG_%s.tif" % fr),
                           os.path.join(HERE, "tubes_%s" % fr))
        np.savez_compressed(
            os.path.join(HERE, "tubes_%s.npz" % fr),
            **{("t%d_%s" % (t["tube"], k)): v for t in ts
               for k, v in t.items() if k != "img"},
            **{("t%d_img" % t["tube"]): t["img"][::3, ::3].astype(np.uint8) for t in ts},
            n_tubes=np.int64(len(ts)))
        for t in ts:
            zw, d = measure(t)
            f = fft_spacing(zw, d, band=SEARCH)
            c = centroid_spacing(zw, d, band=SEARCH)
            ac = autocorr(zw, d)
            frac = band_power_fraction(zw, d, BAND_LO, BAND_HI, band=SEARCH)
            print("   tube %d: %-8s ACF %.2f mm (h=%.2f, %d harmonics) | FFT peak %.2f"
                  " | centroid %.2f | band power %.0f%%"
                  % (t["tube"], "BANDED" if ac["height"] > 0.25 else "-",
                     ac["lam"], ac["height"], ac["harmonics"], f["lam"], c["lam"], frac * 100))
            rows.append(dict(frame=fr, tube=t["tube"], um_per_px=round(t["mm_per_px"]*1e3, 2),
                             bore_px=round(t["bore_px"], 1), tilt_deg=round(t["tilt"], 3),
                             column_mm=round(t["column_mm"], 2),
                             lam_peak_mm=round(f["lam"], 3),
                             lam_centroid_mm=round(c["lam"], 3),
                             centroid_lo=round(c["lo"], 3), centroid_hi=round(c["hi"], 3),
                             lam_acf_mm=round(ac["lam"], 3),
                             acf_height=round(ac["height"], 3),
                             acf_harmonics=ac["harmonics"],
                             banded=int(ac["height"] > 0.25),
                             band_power=round(frac, 4),
                             rms=round(float(d.std()), 4)))
    with open(os.path.join(HERE, "ips_series_measurements.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print("\nwrote ips_series_measurements.csv")


if __name__ == "__main__":
    main()
