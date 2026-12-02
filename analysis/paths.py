# Code for the paper
#   "Characterizing the Percoll-induced interaction potential of red blood cells
#    from micro- to macro-scale"
#   F. Maurer, K. Korneev, C. Haessig, L. Kaestner, C. Wagner, E. Koos,
#   M. P. Lettinga, A. Darras (submitted to PNAS)
#
# Copyright (c) 2026 Felix Maurer
# Licensed under the MIT License, see LICENSE.
# SPDX-License-Identifier: MIT
"""Folder layout of the repository, shared by all scripts."""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")            # measured and processed input data
DERIVED = os.path.join(DATA, "derived")      # cached results of the simulations and analyses
OUT = os.path.join(ROOT, "figures")          # figure output (PDF, with a PNG preview)
os.makedirs(OUT, exist_ok=True)
