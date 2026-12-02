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
"""The production end states, and the single classifier used on them everywhere.

`ELL_PROD` is the calibrated stiffness length of the paper: it is fixed by the
measured band spacing through Lambda* = 2 pi sqrt(2) ell, and every run reported
in the main text carries it.

Classification.  A band-pass fraction taken on the raw end state cannot be used
across a range of ell: the odd central stencils of the conservative scheme have a
null at the two-cell mode, so that mode receives no mu k^4 damping, and where the
physical mode is weak it carries most of the variance.  Every profile is therefore
first passed through the three-point filter, then classified by the relative
modulation of the detrended interior,

    M = rms[ psi - cubic ] / <psi>,   interior 30 to 70 % of the column.

On the stored CUDA runs at ell = 270.6 um this reproduces the published
band/no-band classification for all fifteen conditions, with the non-banding
states at 2.9 to 6.7 % and the banding ones at 26 to 75 %.
"""
import os
from paths import ROOT, DATA, DERIVED, OUT  # noqa: F401
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ELL_PROD = 270.6e-6               # m, the production calibration of the published runs
PROD_DIR = os.path.join(DATA, "bandmap")
THR = 0.15                          # modulation threshold, sits in an empty gap
DX_FINE = 1.041412353515625e-6


def nyq(p, n=3):
    """Remove the two-cell mode the odd central stencils leave undamped."""
    k = np.array([1., 2., 1.]); k /= k.sum(); q = np.asarray(p, float).copy()
    for _ in range(n):
        q = np.convolve(np.pad(q, 1, mode="edge"), k, mode="same")[1:-1]
    return q


def interior(p, lo=0.30, hi=0.70):
    p = nyq(p); n = len(p)
    return p[int(lo * n):int(hi * n)]


def modulation(p):
    a = interior(p); x = np.arange(len(a))
    return float((a - np.polyval(np.polyfit(x, a, 3), x)).std() / max(a.mean(), 1e-12))


def spacing(p, IZ_mm):
    """Dominant wavelength of the detrended interior, in the same units as IZ_mm."""
    a = interior(p); L = len(a); x = np.arange(L) * IZ_mm
    a = a - np.polyval(np.polyfit(x, a, 3), x)
    F = np.abs(np.fft.rfft((a - a.mean()) * np.hanning(L), 16 * L)) ** 2
    k = np.fft.rfftfreq(16 * L, IZ_mm)
    s = (k > 5.0 / (L * IZ_mm)) & (k < 1 / 0.4)
    return float(1 / k[s][np.argmax(F[s])])


def load(path=None):
    """End states of the fifteen conditions at the production ell.

    By default the stored runs of the band map; pass an .npz written by
    run_xiscan.py to read one arm of the stiffness-length scan instead.
    Returns (names, psi[C, N], IZ_mm).
    """
    if path is None:
        import glob, re
        fs = sorted(glob.glob(os.path.join(PROD_DIR, "Hct*_IPS*.dat")))
        names = [os.path.basename(f)[:-4] for f in fs]
        psi = np.array([np.loadtxt(f).ravel() for f in fs])
    else:
        d = np.load(path)
        psi, names = d["psi"], [str(x) for x in d["name"]]
    N = psi.shape[1]
    IZ_mm = DX_FINE * (255 * 256) / (N - 1) * 1e3
    return names, psi, IZ_mm
