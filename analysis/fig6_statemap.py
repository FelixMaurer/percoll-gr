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
"""Figure 6: where the samples sit in the state map of RBC suspensions.

(a) the state map of RBC suspensions at rest (statemap.py) with the regions of the band
    samples and of the confocal samples marked as dashed boxes;
(b) the band data in the plane of hematocrit and IPS (statemap_panels.py): IPS series at
    3 %, hematocrit series at IPS 76 %, predicted onset (shaded), schematic threshold.
Writes figures/figure_6_map.pdf.
"""
import os, sys
from paths import ROOT, DATA, DERIVED, OUT  # noqa: F401
import numpy as np
import matplotlib; matplotlib.use("Agg")
from matplotlib.patches import Rectangle
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import figstyle as fs
import statemap as SM
import statemap_panels as BC

HERE = os.path.dirname(os.path.abspath(__file__))
PT = fs.PT
C_BOX = "0.15"


def mark(ax, x0, y0, x1, y1, text, tx, ty, ha="left", va="bottom", rot=0):
    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec=C_BOX, lw=0.9,
                           ls=(0, (3, 1.6)), zorder=10))
    ax.text(tx, ty, text, fontsize=PT["small"], ha=ha, va=va, color=C_BOX, zorder=11, rotation=rot)


def main():
    fs.set_style()
    W_IN, H_IN = fs.TEXTWIDTH, 2.25

    def draw(fig):
        hA = 2.04; wA = hA * SM.XS
        ax_a = fig.add_axes([0.30 / W_IN, 0.18 / H_IN, wA / W_IN, hA / H_IN])
        SM.draw(ax_a)
        # confocal samples: hematocrit 15-25 %, spanning networks (box above the threshold)
        x0, y0, x1, y1 = SM.confocal_box()
        mark(ax_a, x0, y0, x1, y1, "confocal samples", x0 + 0.01, y0 - 0.012, ha="left", va="top")
        x_b = 0.30 + wA + 0.62
        ax_b = fig.add_axes([x_b / W_IN, 0.18 / H_IN, (W_IN - x_b - 0.05) / W_IN, hA / H_IN])
        BC.draw_on(ax_b)
        return {"a": [ax_a], "b": [ax_b]}, dict(rows=[["a", "b"]])

    fs.build(draw, os.path.join(OUT, "figure_6_map.pdf"), print_width_in=fs.TEXTWIDTH, height_in=H_IN)


if __name__ == "__main__":
    main()

