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
"""The four IPS tubes, read from the original camera frame rather than the print.

Fig. 5(b) of Ref. [maurer2025band] reproduces four tubes at IPS 0, 27, 63 and 90 %; the
published panel is frame IMG_0696 (data/raw/IMG_0696.JPG), identified by correlating
the four optical-density profiles against the printed figure, r = 0.998.  The four
media were 0, 30, 70 and 100 % Percoll, balance Optiprep, at 3 % hematocrit, spun
60 min; times the 0.90 Percoll stock fraction those are the published IPS labels.

The frames are 6000x4000 with a 16 mm bore across about 800 px (20 um per pixel), and
the length scale comes from the bore.
"""
import os, sys
from paths import ROOT, DATA, DERIVED, OUT  # noqa: F401
import numpy as np
import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
from process_tubes import redness, wall_edges, find_tubes, straighten, ID_MM  # noqa: E402

FRAME = os.path.join(DATA, "raw", "IMG_0696.JPG")
IPS = [0, 27, 63, 90]
SIGMA_PX_MM = 0.10      # mm, de-grains the sensor; a twentieth of the spacing
SIGMA_HP_MM = 8.0       # mm, Gaussian baseline, three times the largest spacing sought
TRIM = (4.0, 5.0)       # mm cut from the bottom and the top of the blood column
BAND = (1.5, 4.0)       # mm, the window the centroid is taken over


def _column(rgb, x0, x1):
    """Straighten one tube, calibrate on its bore, return the axial density trace."""
    H, W = rgb.shape[:2]
    pad = int(0.45 * (x1 - x0))
    sub = rgb[:, max(0, x0 - pad):min(W, x1 + pad)]
    thr = 0.35 * np.percentile(redness(sub), 99.5)
    st, ang = straighten(sub, thr)
    L, R = wall_edges(redness(st) > thr)
    rows = np.flatnonzero(np.isfinite(L) & np.isfinite(R))
    if rows.size < 200:
        return None
    sel = rows[int(0.10 * rows.size):int(0.80 * rows.size)]
    id_px = float(np.median((R - L)[sel]))
    mmpx = ID_MM / id_px
    xc = 0.5 * (np.nanmedian(L[sel]) + np.nanmedian(R[sel]))
    half = int(0.30 * id_px)
    band = st[:, int(xc) - half:int(xc) + half]
    pr = redness(band.mean(axis=1))
    med = np.median(pr[pr > 0.5 * pr.max()])
    ys = np.flatnonzero(pr > 0.25 * med)
    top, bot = int(ys.min()), int(ys.max())
    od = -np.log10(np.clip(band.mean(axis=1).mean(axis=1) / 255.0, 1e-3, 1.0))
    return dict(image=st, x_centre=xc, id_px=id_px, mmpx=mmpx, tilt=ang,
                top=top, bot=bot, column_mm=(bot - top) * mmpx,
                z=(bot - np.arange(len(od))) * mmpx, od=od)


def tubes(path=FRAME):
    """The four tubes of the frame, left to right, with IPS labels attached."""
    img = cv2.imread(path)
    if img is None:
        raise SystemExit("cannot read " + path)
    rgb = img[..., ::-1].astype(np.float64)
    out = []
    for n, (x0, x1) in enumerate(find_tubes(rgb)):
        t = _column(rgb, x0, x1)
        if t is None:
            continue
        t["ips"] = IPS[n]
        t["label"] = "%d\\%%" % IPS[n]
        out.append(t)
    return out


def profile(t, trim=TRIM, sigma_px=SIGMA_PX_MM, sigma_hp=SIGMA_HP_MM):
    """Detrended axial density of one tube: (z in mm from the bottom, delta OD)."""
    sys.path.insert(0, HERE)
    from wavelib import smooth
    z, a, mmpx = t["z"], t["od"], t["mmpx"]
    o = np.argsort(z); z, a = z[o], a[o]
    m = (z >= trim[0]) & (z <= t["column_mm"] - trim[1])
    s = smooth(a[m], mmpx, sigma_px)
    return z[m], s - smooth(s, mmpx, sigma_hp)


def centroid(t, band=BAND):
    """Power-weighted mean spacing over the band window, and the band power.

    The spectrum of the banded column carries several comparable peaks near 1.9
    and 3.1 mm, so the position of the tallest one flips between exposures while
    the centroid does not; the centroid is what is quoted.
    """
    sys.path.insert(0, HERE)
    from wavelib import spectrum
    z, d = profile(t)
    lam, P = spectrum(z, d, band=band, norm="none")
    k = 1.0 / lam
    tz = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    kbar = tz(P * k, k) / tz(P, k)
    sd = np.sqrt(tz(P * (k - kbar) ** 2, k) / tz(P, k))
    return dict(lam=1.0 / kbar, width_k=sd, power=float(tz(P, k)),
                lam_peak=float(lam[np.argmax(P)]))


def strip(path=None, top_mm=6.0, bot_mm=4.0, mm_per_px=0.030, gap_mm=4.0):
    """Render the four tubes side by side on one common millimetre scale.

    Each tube is resampled to `mm_per_px` so that the panel can be measured with
    a ruler; they are aligned on the bottom of the blood column and the window
    runs from `bot_mm` below it to `top_mm` above the meniscus, so the whole
    column and both interfaces are inside the frame.
    """
    ts = tubes()
    span = max(t["column_mm"] for t in ts) + top_mm + bot_mm
    h = int(round(span / mm_per_px))
    gap = int(round(gap_mm / mm_per_px))
    tiles = []
    for t in ts:
        im, mmpx, id_px = t["image"], t["mmpx"], t["id_px"]
        w = int(round(1.16 * id_px * mmpx / mm_per_px))
        s = mmpx / mm_per_px
        big = cv2.resize(im, (int(im.shape[1] * s), int(im.shape[0] * s)),
                         interpolation=cv2.INTER_AREA)
        xc = int(t["x_centre"] * s); yb = int(t["bot"] * s)
        y1 = yb + int(bot_mm / mm_per_px); y0 = y1 - h
        x0, x1 = xc - w // 2, xc + w // 2
        pad_t, pad_l = max(0, -y0), max(0, -x0)
        pad_b = max(0, y1 - big.shape[0]); pad_r = max(0, x1 - big.shape[1])
        big = np.pad(big, ((pad_t, pad_b), (pad_l, pad_r), (0, 0)),
                     mode="edge") if (pad_t or pad_b or pad_l or pad_r) else big
        tiles.append(big[y0 + pad_t:y1 + pad_t, x0 + pad_l:x1 + pad_l])
    H = max(t.shape[0] for t in tiles)
    sep = np.full((H, gap, 3), 255.0)
    panes = []
    for t in tiles:
        t = np.pad(t, ((0, H - t.shape[0]), (0, 0), (0, 0)), mode="edge")
        panes += [t, sep]
    out = np.concatenate(panes[:-1], axis=1)
    if path:
        cv2.imwrite(path, np.clip(out, 0, 255).astype(np.uint8)[..., ::-1])
    return out, mm_per_px


if __name__ == "__main__":
    out = os.path.join(DATA, "exp_tubes_hires.png")
    im, s = strip(out)
    print("wrote %s  %dx%d at %.3f mm/px" % (out, im.shape[1], im.shape[0], s))
    for t in tubes():
        c = centroid(t)
        print("IPS %-3d bore %5.1f px  %.1f um/px  tilt %+.2f deg  column %5.2f mm"
              "  Lambda %.2f mm  peak %.2f  power %.2e"
              % (t["ips"], t["id_px"], t["mmpx"] * 1e3, t["tilt"], t["column_mm"],
                 c["lam"], c["lam_peak"], c["power"]))
