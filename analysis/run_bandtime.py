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
"""When does the pattern appear?  Band score against time for all fifteen conditions.

The experiment of Ref. [maurer2025band] is spun for 60 min, so the time at which
the model reaches the band threshold is a prediction that can be checked, and one
that nothing in the calibration was allowed to touch: the stiffness length was set
by a length, and the drive by two microscale measurements.

Same production configuration as the band map and as run_column.py: N = 256,
dt = 5 ms, T = 5400 s, psi0 = 0.03, alpha = 2e-5, ell = 270.6 um.  Only the
snapshots differ, kept every T/600 so that M(t) can be formed.

Writes bandtime.npz (M(t) for every condition) and bandtime.csv.
"""
import os, sys, csv, time
from paths import ROOT, DATA, DERIVED, OUT  # noqa: F401
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from solver_torch import Sim, SYSL, GRADL, PL, RC, RL       # noqa: E402
from conditions import table                                 # noqa: E402
from endstates import ELL_PROD, THR, nyq                     # noqa: E402
from grlib import KEEP, EXCLUDE_HCT                          # noqa: E402

N, PSI0, DT, ALPHA = 256, 0.03, 0.005, 2e-5
T_END = 5400.0
NT = int(round(T_END / DT))
NPSI = 601
T_SPIN = 3600.0                    # the centrifugation time of the experiment


def modulation(p):
    a = nyq(p); n = len(a); a = a[int(0.30 * n):int(0.70 * n)]
    x = np.arange(len(a))
    return float((a - np.polyval(np.polyfit(x, a, 3), x)).std() / max(a.mean(), 1e-12))


def main():
    rows = {r["name"]: r for r in table()}
    names = ["Hct%03d_IPS%03d" % (h, i) for (h, i) in sorted(KEEP, key=lambda x: (x[1], x[0]))]
    conds = [rows[n] for n in names]
    nu = [c["nu"] for c in conds]
    mu = [n * ELL_PROD ** 2 for n in nu]
    print("%d conditions at ell = %.1f um" % (len(conds), ELL_PROD * 1e6), flush=True)

    sim = Sim(nu, mu, N=N, psi0=PSI0, dt=DT, alpha=ALPHA)
    stride = max(1, NT // (NPSI - 1))
    M, ts, t0 = [], [], time.time()
    for k in range(NT + 1):
        if k % stride == 0:
            psi = sim.psi()
            M.append([modulation(psi[j]) for j in range(len(conds))])
            ts.append(k * DT)
        if k == NT:
            break
        sim.step()
        if k % 200_000 == 0 and k:
            el = time.time() - t0
            print("  %9d/%d  %6.0fs  eta %6.0fs" % (k, NT, el, el / k * (NT - k)), flush=True)
    M = np.array(M); ts = np.array(ts)

    out = []
    print("\n%-16s %8s %10s %10s %12s" % ("condition", "E (aJ)", "M(60min)", "M(90min)", "t(M=15%)"))
    for j, c in enumerate(conds):
        cr = np.flatnonzero(M[:, j] > THR)
        tc = float(ts[cr[0]]) if len(cr) else np.nan
        m60 = float(M[np.argmin(abs(ts - T_SPIN)), j]); m90 = float(M[-1, j])
        print("%-16s %8.1f %9.1f%% %9.1f%% %12s"
              % (c["name"], c["E_int"], m60 * 100, m90 * 100,
                 ("%.0f min" % (tc / 60)) if np.isfinite(tc) else "never"))
        out.append(dict(name=c["name"], E_int_aJ=round(float(c["E_int"]), 1),
                        M_60min_pct=round(m60 * 100, 2), M_90min_pct=round(m90 * 100, 2),
                        t_cross_min=round(tc / 60, 1) if np.isfinite(tc) else "",
                        banded_at_60min=int(m60 > THR), banded_at_90min=int(m90 > THR)))

    tc = np.array([o["t_cross_min"] for o in out if o["t_cross_min"] != ""], float)
    print("\ncrossings: %d/%d conditions, %.0f to %.0f min (median %.0f)"
          % (len(tc), len(out), tc.min(), tc.max(), np.median(tc)))
    print("banded by the 60 min spin of the experiment: %d/%d"
          % (sum(o["banded_at_60min"] for o in out), len(out)))
    np.savez_compressed(os.path.join(DERIVED, "bandtime.npz"), M=M, t=ts,
                        name=np.array(names), E=np.array([c["E_int"] for c in conds]),
                        ell=ELL_PROD)
    with open(os.path.join(DERIVED, "bandtime.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
    print("wrote bandtime.npz, bandtime.csv  (%.0fs)" % (time.time() - t0))


if __name__ == "__main__":
    main()
