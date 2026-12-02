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
"""Estimators for the band spacing of a one-dimensional column profile.

Two independent routes are provided and compared throughout:

  peak_spacing()      real space -- median gap between successive maxima
  fft_spacing()       reciprocal space -- position of the dominant peak of the
                      power spectrum of the detrended profile

Both act on the same detrended profile so that they are comparable.  Detrending
is a low-order polynomial over the analysis window, the same operation the band
score of the Methods already performs; a running-mean high pass is offered as an
alternative and is shown in the robustness table.
"""
import numpy as np

__all__ = ["detrend", "fft_spacing", "peak_spacing", "spectrum", "smooth",
           "search_band", "band_power_fraction"]


def smooth(a, dz, sigma_mm):
    """Gaussian smoothing with a kernel specified in physical units."""
    if sigma_mm <= 0:
        return np.asarray(a, float)
    a = np.asarray(a, float)
    s = sigma_mm / abs(dz)
    h = int(3 * s)
    x = np.arange(-h, h + 1)
    g = np.exp(-0.5 * (x / s) ** 2)
    g /= g.sum()
    # pad with the edge value: a zero-padded "same" convolution would taper the
    # profile to zero over 3 sigma at each end and inject a spurious long-wave
    # component far larger than the bands.
    return np.convolve(np.pad(a, h, "edge"), g, "valid")


def detrend(z, a, deg=3, highpass_mm=None, boxcar=False):
    """Remove the large-scale envelope.

    Polynomial by default.  `highpass_mm` instead subtracts a Gaussian-smoothed
    baseline of that width; a Gaussian is used rather than a running mean because
    the boxcar transfer function has side lobes at multiples of its own width,
    which put a spurious peak into the spectrum right where the column envelope
    already sits.  Pass boxcar=True to reproduce the running-mean version.
    """
    a = np.asarray(a, float)
    if highpass_mm is not None:
        dz = abs(float(np.median(np.diff(z))))
        if boxcar:
            w = int(round(highpass_mm / dz)) | 1
            return a - np.convolve(np.pad(a, w, "edge"), np.ones(w) / w, "same")[w:-w]
        return a - smooth(a, dz, highpass_mm)
    return a - np.polyval(np.polyfit(z, a, deg), z)


def search_band(z, lam_min=1.0, min_cycles=5.0):
    """The window of wavelengths a profile of this length can actually resolve.

    A periodicity asserted from fewer than `min_cycles` repeats inside the
    analysis window is not a measurement, so the upper limit is span/min_cycles.
    The lower limit is a physical floor, not a sampling one.
    """
    return (lam_min, float(z.max() - z.min()) / min_cycles)


def spectrum(z, a, pad=16, band=None, norm="max"):
    """Hann-windowed, zero-padded power spectrum of an already detrended profile.

    Returns (wavelength_mm, power_normalised) restricted to `band` (by default
    the resolvable window of search_band), the power normalised to its maximum
    inside it.  Zero padding only interpolates the spectrum; the resolution
    stays the Rayleigh limit Lambda^2 / L.
    """
    if band is None:
        band = search_band(z)
    a = np.asarray(a, float)
    a = a - a.mean()
    dz = abs(float(np.median(np.diff(z))))
    n = len(a)
    P = np.abs(np.fft.rfft(a * np.hanning(n), pad * n)) ** 2
    k = np.fft.rfftfreq(pad * n, dz)
    s = (k > 1.0 / band[1]) & (k < 1.0 / band[0])
    Ps = P[s]
    if norm == "max":
        Ps = Ps / Ps.max()
    elif norm == "unit":
        Ps = Ps / Ps.sum()
    return 1.0 / k[s], Ps


def fft_spacing(z, a, pad=16, band=None):
    """Dominant spectral wavelength, its half-power interval and the Rayleigh limit."""
    lam, P = spectrum(z, a, pad, band)
    i = int(np.argmax(P))
    # half-power width of THIS peak: walk outwards until the power first drops
    # below one half, so that an unrelated feature elsewhere in the band cannot
    # be absorbed into the quoted interval.
    lo_i = i
    while lo_i > 0 and P[lo_i - 1] >= 0.5:
        lo_i -= 1
    hi_i = i
    while hi_i < len(P) - 1 and P[hi_i + 1] >= 0.5:
        hi_i += 1
    span = float(z.max() - z.min())
    return dict(lam=float(lam[i]), lo=float(min(lam[lo_i], lam[hi_i])),
                hi=float(max(lam[lo_i], lam[hi_i])),
                span=span, cycles=span / lam[i], rayleigh=lam[i] ** 2 / span,
                contrast=float(np.std(a)))


def peak_spacing(z, a, min_sep_mm=1.2, prominence=0.3):
    """Median gap between successive maxima of the detrended profile.

    `prominence` is in units of the standard deviation of the profile; maxima
    closer than `min_sep_mm` are merged, keeping the taller.
    """
    a = np.asarray(a, float)
    dz = abs(float(np.median(np.diff(z))))
    sep = max(1, int(min_sep_mm / dz))
    thr = prominence * a.std()
    cand = [i for i in range(1, len(a) - 1)
            if a[i] > a[i - 1] and a[i] >= a[i + 1] and a[i] > thr]
    keep = []
    for i in cand:
        if not keep or i - keep[-1] > sep:
            keep.append(i)
        elif a[i] > a[keep[-1]]:
            keep[-1] = i
    if len(keep) < 3:
        return dict(lam=float("nan"), mean=float("nan"), n=len(keep),
                    z=z[keep] if keep else np.array([]), gaps=np.array([]))
    gaps = np.diff(np.asarray(keep)) * dz
    return dict(lam=float(np.median(gaps)), mean=float(gaps.mean()),
                n=len(keep), z=z[keep], gaps=gaps)


def band_power_fraction(z, a, lo=2.0, hi=5.0, **kw):
    """Fraction of the resolvable spectral power carried between `lo` and `hi` mm.

    A banded column concentrates its power in the band-forming window; an
    unbanded one spreads it over the column envelope.  This is the detection
    statistic that goes with the wavelength estimate.
    """
    lam, P = spectrum(z, a, **kw)
    m = (lam >= lo) & (lam <= hi)
    return float(P[m].sum() / P.sum())


def centroid_spacing(z, a, band=(1.5, 5.0), **kw):
    """Power-weighted mean spacing over `band`, and its r.m.s. spread.

    The dominant peak is the right estimator for a monochromatic pattern.  When
    the spectrum carries several comparable peaks -- as a band train whose spacing
    drifts along the column does -- the peak reports the tallest of them and not
    what the column is doing on average.  The mean is taken over the wavenumber,
    where the power is defined, and converted back to a length.
    """
    lam, P = spectrum(z, a, band=band, **kw)
    k = 1.0 / lam
    kc = float(np.average(k, weights=P))
    ks = float(np.sqrt(np.average((k - kc) ** 2, weights=P)))
    return dict(lam=1.0 / kc, lo=1.0 / (kc + ks), hi=1.0 / (kc - ks))
