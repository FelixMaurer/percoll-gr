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
"""Figure 1: the system across scales.

One row, a chain of zooms from the tube down to the pair:
  (a) a banded tube (photograph, straightened and calibrated on the 16 mm bore),
      cropped to the suspension column;
  (b) the confocal network and its pair distribution g(r), first shell shaded;
  (c) the doublet that the optical tweezers pull apart.
Writes figures/figure_1_intro.pdf.
"""
import os, sys
from paths import ROOT, DATA, DERIVED, OUT  # noqa: F401
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.image as mpimg
from matplotlib.patches import Rectangle, Polygon
from matplotlib.lines import Line2D
from matplotlib.transforms import Bbox
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import figstyle as fs
from grlib import HERE, DATA, load_gr, first_peak
from model_demo import ASSETS, GR_COND, _img, _fxy, _seg

PT = fs.PT
PHOTO = os.path.join(DATA, "experiment_column.npz")
CROP_TOP = 0.27                 # fraction of the photograph above the suspension column (glass, supernatant)


def wedge_right(fig, ax_src, box, frame, color="0.25"):
    """box on ax_src (data coords, image y down) opening to the right onto `frame`
    (x0, y0, x1, y1, figure fraction): rays from the box's right corners to the frame's left
    corners bound a lightly shaded wedge; box and frame are drawn."""
    x0, y0, w, h = box
    pts = [_fxy(fig, ax_src, x, y) for x, y in ((x0, y0), (x0 + w, y0), (x0, y0 + h), (x0 + w, y0 + h))]
    xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
    bx0, bx1, by0, by1 = min(xs), max(xs), min(ys), max(ys)
    fx0, fy0, fx1, fy1 = frame
    fig.add_artist(Rectangle((bx0, by0), bx1 - bx0, by1 - by0, fill=False, ec=color, lw=0.9,
                             transform=fig.transFigure, zorder=8))
    fig.add_artist(Polygon([(bx1, by1), (fx0, fy1), (fx0, fy0), (bx1, by0)], closed=True,
                           transform=fig.transFigure, facecolor=color, alpha=0.13, lw=0, zorder=6))
    for a, b in (((bx1, by1), (fx0, fy1)), ((bx1, by0), (fx0, fy0))):
        fig.add_artist(Line2D([a[0], b[0]], [a[1], b[1]], color=color, lw=0.7,
                              transform=fig.transFigure, zorder=7))
    fig.add_artist(Rectangle((fx0, fy0), fx1 - fx0, fy1 - fy0, fill=False, ec=color, lw=0.9,
                             transform=fig.transFigure, zorder=1))


def main():
    fs.set_style()
    UM = r"\textmu m"
    ph = np.load(PHOTO)
    img = ph["image"]; mmpx = float(ph["mm_per_px"])
    img = img[int(CROP_TOP * img.shape[0]):]
    im_n = mpimg.imread(os.path.join(ASSETS, "network.png"))[:, :-2]
    im_d = mpimg.imread(os.path.join(ASSETS, "doublet.png"))
    G = load_gr()
    key = next(k for k in G if k[1:] == GR_COND and k[0].lower().startswith("undir"))
    r, _, gr = G[key]; _, rr = first_peak(r, gr); l0 = int(np.argmax(gr > 0))

    W_IN, H_IN = fs.TEXTWIDTH, 2.30

    def fx(x):
        return x / W_IN

    def fy(y):
        return y / H_IN

    def draw(fig):
        Hp, Wp = img.shape[:2]
        hA = 2.20; wA = hA * Wp / Hp
        ax_a = fig.add_axes([fx(0.02), fy(0.05), fx(wA), fy(hA)])
        # (b) frame: g(r) on the left, rendering on the right
        xb0 = 0.02 + wA + 0.42
        hN = 1.84; wN = hN * im_n.shape[1] / im_n.shape[0]
        ax_g = fig.add_axes([fx(xb0 + 0.40), fy(0.62), fx(1.00), fy(1.30)])
        ax_n = fig.add_axes([fx(xb0 + 1.78), fy(0.18), fx(wN), fy(hN)])
        # (c) doublet
        hD = 1.30; wD = hD * im_d.shape[1] / im_d.shape[0]
        ax_d = fig.add_axes([fx(W_IN - 0.02 - wD), fy(0.60), fx(wD), fy(hD)])

        ax_a.imshow(img, interpolation="lanczos"); ax_a.set_xticks([]); ax_a.set_yticks([])
        for s in ax_a.spines.values():
            s.set_visible(False)
        x0b = 0.06 * Wp; ybar = 0.975 * Hp
        ax_a.plot([x0b, x0b + 10.0 / mmpx], [ybar, ybar], color="k", lw=1.4, solid_capstyle="butt")
        ax_a.text(x0b + 5.0 / mmpx, ybar - 0.012 * Hp, "10 mm", ha="center", va="bottom", fontsize=PT["small"])

        _img(ax_n, im_n); ax_n.set_title("network", pad=4)
        ax_n.text(0.847, 0.045, "10 " + UM, transform=ax_n.transAxes, ha="center", va="bottom",
                  fontsize=PT["small"])
        ax_g.plot(r, gr, color="#3b2f8f", lw=1.1)
        ax_g.fill_between(r[l0:rr + 1], 0.0, gr[l0:rr + 1], color="#3b2f8f", alpha=0.22, lw=0)
        ax_g.axhline(1.0, color="0.5", ls="--", lw=0.6)
        ax_g.set_xlim(0, 8); ax_g.set_ylim(0, gr.max() * 1.08)
        ax_g.set_xticks([0, 2, 4, 6, 8]); ax_g.set_yticks([0, 20, 40, 60])
        ax_g.set_xlabel(r"$r$ (" + UM + ")"); ax_g.set_ylabel(r"$g(r)$", labelpad=2.5)
        _img(ax_d, im_d); ax_d.set_title("doublet", pad=4)

        fig.canvas.draw(); rd = fig.canvas.get_renderer(); inv = fig.transFigure.inverted()
        pad = 0.006
        gtb = inv.transform(ax_g.get_tightbbox(rd).get_points())
        nb = ax_n.get_position()
        ntb = inv.transform(ax_n.get_tightbbox(rd).get_points())
        frame_b = (gtb[0, 0] - 2 * pad, fy(0.05), nb.x1 + pad, ntb[1, 1] + pad)
        db = ax_d.get_position(); dtb = inv.transform(ax_d.get_tightbbox(rd).get_points())
        frame_c = (db.x0 - pad, db.y0 - pad, db.x1 + pad, dtb[1, 1] + pad)
        # tube box -> frame (b); network box -> frame (c)
        wedge_right(fig, ax_a, (0.30 * Wp, 0.40 * Hp, 0.40 * Wp, 0.06 * Hp), frame_b)
        Hn, Wn = im_n.shape[:2]
        wedge_right(fig, ax_n, (0.30 * Wn, 0.52 * Hn, 0.17 * Wn, 0.14 * Hn), frame_c)
        # rendering -> g(r): arrow pointing left, at mid-height of the g(r) axes
        gb = ax_g.get_position()
        ym = gb.y0 + 0.62 * gb.height
        _seg(fig, [(nb.x0 + 0.012, ym), (gb.x1 + 0.012, ym)], head=True, color="0.25", lw=0.9)
        fb = Bbox(fig.transFigure.transform([[frame_b[0], frame_b[1]], [frame_b[2], frame_b[3]]]))
        fc = Bbox(fig.transFigure.transform([[frame_c[0], frame_c[1]], [frame_c[2], frame_c[3]]]))
        panels = {"a": [ax_a], "b": [ax_g, ax_n, fb], "c": [ax_d, fc]}
        return panels, dict(rows=[["a", "b", "c"]])

    fs.build(draw, os.path.join(OUT, "figure_1_intro.pdf"), print_width_in=fs.TEXTWIDTH, height_in=H_IN)


if __name__ == "__main__":
    main()

