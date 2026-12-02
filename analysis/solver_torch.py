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
"""PyTorch port of the CUDA band-pattern solver (Taylor mode, linear gradient).

The original solver of Ref. maurer2025band is written in CUDA C.  This module is a
transcription to PyTorch, so that the same arithmetic runs on a CPU or on any GPU
supported by torch, without a CUDA toolkit.

This is a transcription, not a reimplementation: every constant, index bound and
stencil below is taken from the C source.  Correctness was established by
reproducing the published runs.

Source map (files of the CUDA code)
-----------------------------------
  src/definitions.h            grid constants, GRID_PTS scaling, wing lengths
  src/constants.cu             alpha, beta, dx_fine, R range, PSI
  src/cuda_kernel_linear.cu    CuKernelGrad (linear percoll), CuKernelWing
  src/cuda_kernel.cu           CuKernelTayl, CuKernelComputeFlux, CuKernelUpdatePhi
  src/functions.cu             initPhi, runSim loop order

Conditions are batched along dim 0 and integrated simultaneously; they are
independent, so this is purely a throughput device and changes no arithmetic.

Array layout: phi[c, j, i] with j the intrinsic-density bin and i the z index.
In the C code phi is flat with index i + N*j, i.e. i fastest, which is exactly
this layout row-major.  psi[c, i] = sum_j phi[c, j, i]  (CuKernelInte).
"""
import numpy as np
import torch

# ----- constants, from definitions.h / constants.cu -------------------------
DX_FINE = 1.041412353515625e-6
BASE_GRID_INTERVALS = 255.0
BASE_SUBDIV = 256.0
SYSL = BASE_GRID_INTERVALS * BASE_SUBDIV * DX_FINE     # physical tube length [m]
GRADL = 0.06                                            # gradient length [m]
P0 = 1100.0                                             # central Percoll density
RC, RL = 1100.0, 30.0                                   # RBC density centre / range
RMU, RSIGMA = 1100.0, 4.0                               # initial Gaussian in density
PL = 8.0                                                # linear gradient amplitude
BETA = 7.4e23                                           # interaction prefactor


def grid_pts(x, N):
    """GRID_PTS(x) from definitions.h: coarse-grid distance rescaled to N."""
    scale = (float(N) - 1.0) / BASE_GRID_INTERVALS
    return int(x * scale + 0.5)


class Sim:
    def __init__(self, nu, mu, N=256, psi0=0.03, dt=0.005, alpha=2e-5,
                 isf=1.0, device="cuda", dtype=torch.float64):
        self.N, self.dt, self.alpha = N, dt, alpha
        self.dev, self.dtype = torch.device(device), dtype
        nu = np.atleast_1d(np.asarray(nu, float)) * isf
        mu = np.atleast_1d(np.asarray(mu, float)) * isf
        self.C = nu.size

        self.subdiv = BASE_GRID_INTERVALS * BASE_SUBDIV / (N - 1.0)
        self.IZ = DX_FINE * self.subdiv
        self.zshift = (SYSL - GRADL) / 2.0

        self.wingL = grid_pts(30.0, N)
        self.edgeExtraZ = grid_pts(2.0, N)
        self.linearWingX1 = grid_pts(20.0, N)
        self.linearEdgeClamp = grid_pts(13.0, N)
        self.taylMargin = grid_pts(8.0, N)

        t = lambda a: torch.as_tensor(a, dtype=dtype, device=self.dev)
        self.nu, self.mu = t(nu).view(-1, 1), t(mu).view(-1, 1)

        # intrinsic-density bins, R[j] = RC - RL/2 + RL*j/(N-1)
        j = np.arange(N)
        self.R = t(RC - RL / 2.0 + RL * j / (N - 1.0))

        self._build_gradient()
        self._init_phi(psi0)

        # v(i,j) = -alpha*(R[j] + p_eff[i] - P0) - beta*I[i] is separable in j and i.
        # A[j] is constant in time; only the i-part changes as I evolves.
        self.A = (-self.alpha * self.R).view(1, N, 1)          # [1,N,1]
        self.base_B = -self.alpha * (self.p_eff - P0)          # [N]

    # ---- CuKernelGrad + CuKernelWing (linear gradient) --------------------
    def _build_gradient(self):
        N, IZ = self.N, self.IZ
        i = np.arange(N)
        percoll = (IZ * i - self.zshift - GRADL / 2.0) / (GRADL / 2.0) * PL / 2.0

        w, x1 = self.wingL, self.linearWingX1
        r3 = percoll[w] - percoll[w - 1]
        r2 = percoll[w]
        r1 = r2 - 10.0
        if percoll[int(x1)] < r1:
            r1 = percoll[int(x1)]
        x2 = float(w)
        a = (r1 - r2 + r3 * (x2 - x1)) / ((x1 - x2) ** 2)
        b = r3 - 2 * a * x2
        c = r2 - r3 * x2 + x2 * x2 * a

        gw = np.zeros(N)
        lo = i <= w
        gw[lo] = a * i[lo] ** 2 + b * i[lo] + c
        hi = i >= N - 1 - w
        k = (N - 1 - i[hi]).astype(float)
        gw[hi] = -(a * k ** 2 + b * k + c)
        # end clamps: hold the parabola value at the clamp index (the C code reads
        # gradWing at that index after it has been written by the same warp)
        ec = self.linearEdgeClamp
        v_lo = a * ec ** 2 + b * ec + c
        gw[i <= ec] = v_lo
        gw[i >= N - 1 - ec] = -v_lo

        # CuKernelComputeFlux selects percoll in the interior, gradWing in the wings
        interior = (i > w) & (i < N - 1 - w)
        p_eff = np.where(interior, percoll, gw)
        tt = lambda x: torch.as_tensor(x, dtype=self.dtype, device=self.dev)
        self.percoll, self.gradWing, self.p_eff = tt(percoll), tt(gw), tt(p_eff)

    # ---- initPhi ----------------------------------------------------------
    def _init_phi(self, psi0):
        N = self.N
        edgeZ = self.wingL + self.edgeExtraZ
        edgeR = self.wingL
        Rj = (RC - RL / 2.0 + RL * np.arange(N) / (N - 1.0))
        f = np.exp(-((Rj - RMU) ** 2) / (2.0 * RSIGMA ** 2))[:, None] * np.ones((1, N))
        i = np.arange(N)[None, :]
        j = np.arange(N)[:, None]
        f[(i < edgeZ) | (i > N - 1 - edgeZ) | (j < edgeR) | (j > N - 1 - edgeR)] = 0.0
        f = f / f.sum() * psi0 * (N - 2 * edgeZ)
        self.phi = torch.as_tensor(f, dtype=self.dtype, device=self.dev
                                   ).unsqueeze(0).repeat(self.C, 1, 1).contiguous()

    # ---- one time step: Inte -> Tayl -> ComputeFlux -> UpdatePhi ----------
    def step(self):
        N, IZ, m = self.N, self.IZ, self.taylMargin
        psi = self.phi.sum(dim=1)                                   # CuKernelInte

        I = torch.zeros_like(psi)                                   # CuKernelTayl
        s = slice(m, N - m)
        p = psi
        I[:, s] = (self.nu * (-p[:, m + 2:N - m + 2] + 8 * p[:, m + 1:N - m + 1]
                              + p[:, m - 2:N - m - 2] - 8 * p[:, m - 1:N - m - 1]) / (12 * IZ)
                   + self.mu * (p[:, m + 2:N - m + 2] - 2 * p[:, m + 1:N - m + 1]
                                + 2 * p[:, m - 1:N - m - 1] - p[:, m - 2:N - m - 2]) / (2 * IZ ** 3))

        B = self.base_B.view(1, -1) - BETA * I                      # [C,N]
        Bf = 0.5 * (B[:, :-1] + B[:, 1:])                           # face i+1/2
        v_face = self.A + Bf.unsqueeze(1)                           # [C,N,N-1]

        phi_up = torch.where(v_face > 0, self.phi[:, :, :-1], self.phi[:, :, 1:])
        J = torch.zeros_like(self.phi)
        J[:, :, :-1] = v_face * phi_up                              # J[:,N-1]=0

        flux_in = torch.zeros_like(J)
        flux_in[:, :, 1:] = J[:, :, :-1]
        self.phi = torch.clamp(self.phi + self.dt * (flux_in - J) / IZ, min=0.0)

    def run(self, nsteps, progress_every=0):
        for k in range(nsteps):
            self.step()
            if progress_every and k % progress_every == 0:
                print(f"    step {k}/{nsteps}", flush=True)
        return self.psi()

    def psi(self):
        return self.phi.sum(dim=1).detach().cpu().numpy()
