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
"""Every number the manuscript quotes about the runs, in one place.

Run after a change of calibration so that the text can be checked against the
files rather than against memory.
"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from conditions import table, K_NU
from endstates import load, modulation, spacing, THR, ELL_PROD

H_BETA, H_ALPHA = 7.4e23, 2e-5
G_GRAD = 8.0 / 0.06
SIG_BUOY = H_ALPHA * G_GRAD
PSI0 = 0.030
LAM_EXP = 3.012
E_BUOY = 2000 * 9.81 * 9e-17 * 4.0 * (3 * 9e-17 / (4 * np.pi)) ** (1 / 3) * 1e18
kk = H_BETA * PSI0 * K_NU * 1e-18 / 4.0
E_th = lambda l: SIG_BUOY * l ** 2 / kk

E = {r["name"]: r["E_int"] for r in table()}
names, PSI, IZ = load()
rows = sorted(((E[n], modulation(p), n, p) for n, p in zip(names, PSI)))

print("production ell = %.1f um   ->  Lambda* = %.3f mm,  E_th = %.1f aJ"
      % (ELL_PROD * 1e6, 2 * np.pi * np.sqrt(2) * ELL_PROD * 1e3, E_th(ELL_PROD)))
print("E_buoy = %.1f aJ ;  Lambda_exp = %.3f mm\n" % (E_BUOY, LAM_EXP))

print("%-16s %7s %9s %8s  %s" % ("condition", "E_int", "modul.", "Lam(mm)", "banded"))
for e, m, n, p in rows:
    print("%-16s %7.1f %8.1f%% %8.2f  %s"
          % (n, e, m * 100, spacing(p, IZ), "YES" if m > THR else "no"))

nb = [e for e, m, _, _ in rows if m <= THR]
bd = [e for e, m, _, _ in rows if m > THR]
print("\nsolver: %d/%d band; window %.1f to %.1f aJ  (analytic threshold %.1f aJ)"
      % (len(bd), len(rows), max(nb), min(bd), E_th(ELL_PROD)))
print("strongest condition: modulation %.1f%%, spacing %.2f mm"
      % (rows[-1][1] * 100, spacing(rows[-1][3], IZ)))

exp_nb = [E[n] for n in names if int(n[-3:]) < 60]
exp_bd = [E[n] for n in names if int(n[-3:]) >= 60]
print("\nexperimental grouping (IPS < 60 vs >= 60): %.1f-%.1f aJ  vs  %.1f-%.1f aJ"
      % (min(exp_nb), max(exp_nb), min(exp_bd), max(exp_bd)))
print("E_buoy = %.1f aJ lies in the gap: %s" % (E_BUOY, max(exp_nb) < E_BUOY < min(exp_bd)))
print("agreement of the solver with the experimental grouping: %d/%d"
      % (sum((m > THR) == (int(n[-3:]) >= 60) for _, m, n, _ in rows), len(rows)))

r_edge = 0.634
print("\norientation: E_any = %.1f aJ, E_ax = %.1f aJ, ratio %.2f (ell-free)"
      % (E_th(ELL_PROD), E_th(ELL_PROD) / (1 - r_edge ** 2), 1 / (1 - r_edge ** 2)))
print("  conditions above E_any: %d ; above E_ax: %d"
      % (sum(e > E_th(ELL_PROD) for e, _, _, _ in rows),
         sum(e > E_th(ELL_PROD) / (1 - r_edge ** 2) for e, _, _, _ in rows)))
