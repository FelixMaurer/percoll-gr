#!/bin/bash
# Code for the paper
#   "Characterizing the Percoll-induced interaction potential of red blood cells
#    from micro- to macro-scale"
#   F. Maurer, K. Korneev, C. Haessig, L. Kaestner, C. Wagner, E. Koos,
#   M. P. Lettinga, A. Darras (submitted to PNAS)
#
# Copyright (c) 2026 Felix Maurer
# Licensed under the MIT License, see LICENSE.
# SPDX-License-Identifier: MIT
#
# Rebuild every figure of the main text and the SI Appendix into figures/ (PDF + PNG preview).
# fig5_bands.py runs first because it writes data/derived/fig2_spacing.npz for Fig. 2.
set -e
cd "$(dirname "$0")/analysis"
for f in fig5_bands fig1_system fig2_methods fig3_micro fig4_growth fig6_statemap \
         figS1_boltzmann figS2_hnc figS3_axial figS4_chainnet figS5_moment \
         figS7_orientation figS9_xiscan figS10_tweezer_setup figS11_dilute \
         figS12_spectra figS13_width; do
  echo "== $f"
  python3 "$f.py" > /dev/null
done
ls ../figures
