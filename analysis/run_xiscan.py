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
"""Onset of banding against the calibrated stiffness length (data for SI Fig. S9).

Only mu changes between arms: mu = nu * xi^2; everything else is the production
configuration (N = 256, dt = 5 ms, T = 5400 s, psi = 0.03, alpha = 2e-5, PL = 8 g/l).
Writes data/derived/xiscan_scores.json.
"""
import os, sys, time, json
from paths import ROOT, DATA, DERIVED, OUT  # noqa: F401
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from solver_torch import Sim
from conditions import table

XI_UM = [float(x) for x in (sys.argv[1].split(",") if len(sys.argv) > 1
                            else ["270.6", "363.0"])]
NT = int(sys.argv[2]) if len(sys.argv) > 2 else 1_080_000


def band_score(p):
    n = len(p); a = p[int(0.30*n):int(0.70*n)]; L = len(a)
    if a.max() < 1e-12: return 0.0
    x = np.arange(L); a = a - np.polyval(np.polyfit(x, a, 3), x)
    F = np.fft.rfft(a); k = np.arange(len(F))
    lam = np.where(k > 0, L/np.maximum(k, 1), 1e9)
    Fb = F.copy(); Fb[~((lam <= 40) & (lam >= 5))] = 0
    return float(np.fft.irfft(Fb, L).std()/max(a.std(), 1e-9))


rows = table()
nu, mu, tag = [], [], []
for xi in XI_UM:
    for r in rows:
        nu.append(r["nu"]); mu.append(r["nu"]*(xi*1e-6)**2); tag.append((xi, r["name"]))
print(f"device {torch.cuda.get_device_name(0)}   batch {len(nu)}   steps {NT:,}", flush=True)
t0 = time.time()
sim = Sim(nu, mu, N=256, psi0=0.03, dt=0.005, alpha=2e-5)
for k in range(NT):
    sim.step()
    if k % 100_000 == 0:
        el = time.time()-t0
        print(f"  {k:>9,}/{NT:,}  {el:6.0f}s  eta {el/max(k,1)*(NT-k):6.0f}s", flush=True)
psi = sim.psi()
print(f"finished in {time.time()-t0:.0f}s", flush=True)

np.savez_compressed(os.environ.get("XISCAN_OUT", "xiscan_psi.npz"), psi=psi,
                    xi_um=np.array([t[0] for t in tag]),
                    name=np.array([t[1] for t in tag]))
print(f"\n{'xi (um)':>8} {'condition':>16} {'E_int':>7} {'score':>7}  band")
res = {}
for (xi, nm), p, r in zip(tag, psi, rows*len(XI_UM)):
    s = band_score(p); res.setdefault(xi, []).append((nm, r["E_int"], s))
    print(f"{xi:8.1f} {nm:>16} {r['E_int']:7.1f} {s:7.3f}  {'YES' if s>0.15 else 'no'}")
print("\nonset window per xi (largest non-banding E_int, smallest banding E_int)")
for xi, v in res.items():
    nb = [e for _, e, s in v if s <= 0.15]; b = [e for _, e, s in v if s > 0.15]
    print(f"  xi = {xi:6.1f} um :  {len(b)}/{len(v)} band   "
          f"window {max(nb) if nb else float('nan'):6.1f} - {min(b) if b else float('nan'):6.1f} aJ"
          f"   lowest banding IPS {min([int(n[-3:]) for n,_,s in v if s>0.15], default=None)}")
json.dump({str(k): v for k, v in res.items()}, open(os.path.join(DERIVED, "xiscan_scores.json"), "w"), indent=1)
