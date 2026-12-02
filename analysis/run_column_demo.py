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
"""A demonstration run for Figure 1: what the model solves, on a generic system.

This is deliberately not one of the fifteen measured conditions.  Figure 1 exists
to define the objects the paper uses -- phi(z, rho_c), its marginal psi(z, t), the
end-state profile and the rendered tube -- and it should do so on a system that
carries none of the paper's results, in the spirit of the demonstration in
Ref. [maurer2025band].  The drive is therefore set to a round multiple of the
strongest measured one so that the pattern appears within the first quarter of
an hour, and the stiffness length to a round value distinct from the calibrated
one.

Several drives are integrated in one batch (the solver's cost per step is the
same for one condition as for fifteen) and each is saved; model_demo.py takes
the one whose onset is closest to the target.  The onset is set by the sorting
transient as much as by the linear rate -- a column must spread before the
cohesive flux has anything to act on -- so it is found by scanning, not
predicted.

Grid, gradient, loading, time step and acceleration are the production
configuration, so that the solver shown is the solver used.  Writes
fig1_demo.npz with one entry per drive.
"""
import os, sys, time
from paths import ROOT, DATA, DERIVED, OUT  # noqa: F401
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from solver_torch import Sim, SYSL, GRADL, PL, RC, RL      # noqa: E402
from endstates import nyq, THR                              # noqa: E402

NU_STRONGEST = -9.656e-32                    # the strongest measured drive (Hct 15 / IPS 80)
NU_DEMO = [NU_STRONGEST * f for f in (4.0, 6.0, 10.0)]
ELL_DEMO = 300.0e-6                          # round; Lambda* = 2 pi sqrt2 ell = 2.67 mm
N, PSI0, DT, ALPHA = 256, 0.03, 0.005, 2e-5
T_END = 2400.0
NT = int(round(T_END / DT))
NPSI = 601
PHI_TIMES = [0.0, 300.0, 900.0, T_END]


def modulation(p):
    a = nyq(p); n = len(a); a = a[int(0.30 * n):int(0.70 * n)]
    x = np.arange(len(a))
    return float((a - np.polyval(np.polyfit(x, a, 3), x)).std() / max(a.mean(), 1e-12))


def main():
    nu = list(NU_DEMO); mu = [n * ELL_DEMO ** 2 for n in nu]
    print("demo drives: %s x strongest; ell = %.0f um, Lambda* = %.2f mm"
          % ([round(n / NU_STRONGEST, 1) for n in nu], ELL_DEMO * 1e6,
             2 * np.pi * np.sqrt(2) * ELL_DEMO * 1e3), flush=True)
    sim = Sim(nu, mu, N=N, psi0=PSI0, dt=DT, alpha=ALPHA)
    stride = max(1, NT // (NPSI - 1))
    psi_t, t_psi, phi_snaps, t_phi, M = [], [], [], [], []
    want = sorted(PHI_TIMES); t0 = time.time()
    for k in range(NT + 1):
        t = k * DT
        if want and t >= want[0] - 1e-9:
            want.pop(0)
            phi_snaps.append(sim.phi.detach().cpu().numpy().copy()); t_phi.append(t)
        if k % stride == 0:
            p = sim.psi(); psi_t.append(p.copy()); t_psi.append(t)
            M.append([modulation(p[j]) for j in range(len(nu))])
        if k == NT:
            break
        sim.step()
        if k % 100_000 == 0 and k:
            el = time.time() - t0
            print("  %8d/%d  %5.0fs  eta %5.0fs" % (k, NT, el, el / k * (NT - k)), flush=True)
    M = np.array(M); t_psi = np.array(t_psi)
    for j, n in enumerate(nu):
        cr = np.flatnonzero(M[:, j] > THR)
        g = lambda mm: 100 * M[np.argmin(abs(t_psi - mm * 60)), j]
        print("drive %4.1fx: threshold at %s; M at 10/15/20/30/40 min = %.1f/%.1f/%.1f/%.1f/%.1f %%"
              % (n / NU_STRONGEST, ("%.0f min" % (t_psi[cr[0]] / 60)) if len(cr) else "never",
                 g(10), g(15), g(20), g(30), g(40)))
    out = os.path.join(DERIVED, "fig1_demo.npz")
    np.savez_compressed(
        out, psi_t=np.array(psi_t), t_psi=t_psi, M=M,
        phi=np.array(phi_snaps), t_phi=np.array(t_phi),
        z=np.arange(N) * sim.IZ, R=sim.R.detach().cpu().numpy(),
        percoll=sim.percoll.detach().cpu().numpy(), p_eff=sim.p_eff.detach().cpu().numpy(),
        nu=np.array(nu), mu=np.array(mu), factor=np.array([n / NU_STRONGEST for n in nu]),
        meta=np.array([ELL_DEMO, N, PSI0, DT, T_END, ALPHA, SYSL, GRADL, PL, RC, RL]))
    print("wrote %s  (%.0fs)" % (out, time.time() - t0))


if __name__ == "__main__":
    main()
