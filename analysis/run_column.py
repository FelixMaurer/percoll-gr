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
"""Data for Figure 1: what the model solves, across the depletant series.

Four conditions from the same hematocrit-20 series that Fig. 5(a) uses, chosen to
straddle the onset: IPS 25, 40, 60 and 80 %.  Nothing here is a new run type --
these are four of the fifteen conditions of the band map, integrated with the
snapshots kept so that the time course and the two-dimensional field can be
shown, rather than only the end state.

Saved for each: phi(z, rho_c) at a few times, and the kymograph
psi(z, t) = int phi drho.  Grid, gradient, loading, time step and acceleration
follow the production configuration of the band map.
"""
import os, sys, time
from paths import ROOT, DATA, DERIVED, OUT  # noqa: F401
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from solver_torch import Sim, SYSL, GRADL, PL, RC, RL      # noqa: E402
from conditions import table, K_NU                          # noqa: E402

IPS_SHOWN = [25, 40, 60, 80]
HCT = 20
XI = 270.6e-6                     # the production calibration; see endstates.ELL_PROD
N, PSI0, DT, ALPHA = 256, 0.03, 0.005, 2e-5
T_END = 5400.0
NT = int(round(T_END / DT))
NPSI = 601
PHI_TIMES = [0.0, 300.0, 1800.0, 5400.0]


def main():
    rows = {r["name"]: r for r in table()}
    conds = [rows["Hct%03d_IPS%03d" % (HCT, i)] for i in IPS_SHOWN]
    nu = [c["nu"] for c in conds]
    mu = [n * XI ** 2 for n in nu]
    print("conditions:", ", ".join("%s (E=%.1f aJ)" % (c["name"], c["E_int"]) for c in conds),
          flush=True)

    sim = Sim(nu, mu, N=N, psi0=PSI0, dt=DT, alpha=ALPHA)
    stride = max(1, NT // (NPSI - 1))
    psi_t, t_psi, phi_snaps, t_phi = [], [], [], []
    want = sorted(PHI_TIMES)
    t0 = time.time()
    for k in range(NT + 1):
        t = k * DT
        if want and t >= want[0] - 1e-9:
            want.pop(0)
            phi_snaps.append(sim.phi.detach().cpu().numpy().copy())
            t_phi.append(t)
        if k % stride == 0:
            psi_t.append(sim.psi().copy())
            t_psi.append(t)
        if k == NT:
            break
        sim.step()
        if k % 200_000 == 0:
            el = time.time() - t0
            print("  %9d/%d  %6.0fs  eta %6.0fs" % (k, NT, el, el / max(k, 1) * (NT - k)),
                  flush=True)
    out = os.path.join(DERIVED, "fig1_data.npz")
    np.savez_compressed(
        out,
        psi_t=np.array(psi_t), t_psi=np.array(t_psi),
        phi=np.array(phi_snaps), t_phi=np.array(t_phi),
        z=np.arange(N) * sim.IZ, R=sim.R.detach().cpu().numpy(),
        percoll=sim.percoll.detach().cpu().numpy(),
        p_eff=sim.p_eff.detach().cpu().numpy(),
        ips=np.array(IPS_SHOWN), hct=np.int64(HCT),
        E_int=np.array([c["E_int"] for c in conds]),
        nu=np.array(nu), mu=np.array(mu),
        meta=np.array([XI, N, PSI0, DT, T_END, ALPHA, SYSL, GRADL, PL, RC, RL]),
    )
    print("wrote %s  (%.0fs)" % (out, time.time() - t0))


if __name__ == "__main__":
    main()
