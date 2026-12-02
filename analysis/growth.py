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
"""Linear growth rate of the band model, main Eq. (growth), in the solver's units.

    sigma(k) = beta psi0 ( |nu| k^2 - |mu| k^4 ) - sigma_buoy,   mu = ell^2 nu,
    nu = K_NU * E_int  (bulkdiv_bank convention of conditions.py),

with the constants used by report_numbers.py, so that the threshold
E_th(ell) = sigma_buoy ell^2 / (beta psi0 K_NU / 4) reproduces the 22.1 aJ of the
text at ell = 270 um.
"""
import numpy as np
from conditions import K_NU

H_BETA, H_ALPHA = 7.4e23, 2e-5          # 2 pi/(zeta V) and aV/zeta of the solver
G_GRAD = 8.0 / 0.06                      # kg m^-4, prepared gradient
SIG_BUOY = H_ALPHA * G_GRAD              # s^-1
PSI0 = 0.030
ELL = 270e-6                             # m, production stiffness length


def sigma(k, E_aJ, ell=ELL):
    """Growth rate (s^-1) at wavenumber k (m^-1) for a drive E_int in aJ."""
    nu = K_NU * E_aJ * 1e-18
    return H_BETA * PSI0 * (nu * k ** 2 - ell ** 2 * nu * k ** 4) - SIG_BUOY


def parts(k, E_aJ, ell=ELL):
    """(drive, stiffness) terms of sigma, without the buoyant offset."""
    nu = K_NU * E_aJ * 1e-18
    return H_BETA * PSI0 * nu * k ** 2, -H_BETA * PSI0 * ell ** 2 * nu * k ** 4


def k_star(ell=ELL):
    return 1.0 / (np.sqrt(2.0) * ell)


def E_threshold(ell=ELL):
    return SIG_BUOY * ell ** 2 / (H_BETA * PSI0 * K_NU * 1e-18 / 4.0)
