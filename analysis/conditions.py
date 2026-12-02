# Code for the paper
#   "Characterizing the Percoll-induced interaction potential of red blood cells
#    from micro- to macro-scale"
#   F. Maurer, K. Korneev, C. Haessig, L. Kaestner, C. Wagner, E. Koos,
#   M. P. Lettinga, A. Darras (submitted to PNAS)
#
# Copyright (c) 2026 Felix Maurer
# Licensed under the MIT License, see LICENSE.
# SPDX-License-Identifier: MIT
"""The fifteen analysed conditions: (hct, ips, n_c) with W_tw from the tweezer law.

n_c values are the first-shell coordinations of the confocal g(r) referred to
phi_gel = 0.30.  W_tw follows the two-parameter linear law of the tweezer
measurements, converted to an energy by the constant effective well width
ell = 1.1341 um.
"""
W_TW = lambda ips: 1.1341 * (0.123 * ips - 1.849)          # aJ

# (hct, ips, n_c)
COND = [
    (20, 25, 3.640), (25, 25, 3.230),
    (20, 35, 4.261), (25, 35, 4.266),
    (20, 40, 4.010), (25, 40, 3.170),
    (20, 50, 3.160), (25, 50, 3.310),
    (15, 60, 6.265), (18, 60, 4.630), (20, 60, 5.670), (25, 60, 4.490),
    (15, 80, 6.695), (20, 80, 4.227),
    (18, 87, 5.800),
]

K_NU = 1.591505e-15        # nu = -K_NU * E_int  (E_int in J); bulkdiv_bank convention

def table():
    out = []
    for h, i, nc in COND:
        w = W_TW(i); E = nc * w
        out.append(dict(hct=h, ips=i, n_c=nc, W_tw=w, E_int=E,
                        name=f"Hct{h:03d}_IPS{i:03d}", nu=-K_NU * E * 1e-18))
    return out

if __name__ == "__main__":
    print(f"{'condition':>16} {'n_c':>6} {'W_tw':>6} {'E_int':>7} {'nu':>12}")
    for r in table():
        print(f"{r['name']:>16} {r['n_c']:6.3f} {r['W_tw']:6.2f} {r['E_int']:7.1f} {r['nu']:12.4e}")
