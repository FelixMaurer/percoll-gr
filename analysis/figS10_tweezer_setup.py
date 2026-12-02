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
"""SI Figure S10: the optical-tweezer setup.

The source is a raster drawing (data/tweezer_setup_src.png).  Every label region is
painted over with the colour it sits on, the inset is replaced by the photo strip of
Fig. 3(a), and all labels are redrawn in the document font.  The drawing itself is
not changed.  Writes figures/figureS_tweezer_setup.pdf.
"""
import os, sys, shutil
from paths import ROOT, DATA, DERIVED, OUT  # noqa: F401
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from scipy.ndimage import binary_dilation, label, find_objects
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import figstyle as fs
from grlib import HERE, DATA
from tweezer_panels import clean_photo, X0

PT = fs.PT
SRC = os.path.join(DATA, "tweezer_setup_src.png")
OUT = os.path.join(OUT, "figureS_tweezer_setup.pdf")
if not os.path.exists(SRC):                    # keep the original drawing as the source
    shutil.copy(OUT, SRC)

# label regions (image pixels, x0 y0 x1 y1) and the text redrawn at their centre
LABELS = {
    "title_left":  ((60, 0, 1905, 172), r"Scheme of the experiment", "title"),
    "title_right": ((2215, 0, 3070, 172), r"Microscope", "title"),
    "LED":         ((2495, 344, 2640, 413), r"LED", "annot"),
    "Sample":      ((2755, 1160, 3190, 1292), r"Sample", "annot"),
    "SLM":         ((1540, 1296, 1832, 1426), r"SLM", "annot"),
    "Beam":        ((685, 1559, 1140, 1632), r"Beam expander", "annot"),   # clear of the dotted frame
    "NdYAG":       ((154, 1756, 580, 1894), "Nd:YAG laser\n1064\\,nm", "annot"),
    "Telescope":   ((440, 2230, 704, 2297), r"Telescope", "annot"),
    "Objlens":     ((2356, 1868, 2772, 1942), r"Objective lens", "annot"),
    "NA":          ((2332, 2044, 2794, 2110), r"$60\times$, NA\,=\,1.40", "annot"),
    "Dichroic":    ((2796, 2400, 3084, 2544), "Dichroic\nmirror", "annot"),
    "Mirror":      ((2816, 3096, 3044, 3184), r"Mirror", "annot"),
    "Camera":      ((1056, 3262, 1374, 3344), r"Camera", "annot"),
}
# labels redrawn away from the centre of the box they were cleaned from (image pixels):
# 'Beam expander' sat on the large lens and the frame of its dotted box; it now sits above the box
MOVE = {"Beam": (906, 1500)}
INSET = (62, 190, 1928, 684)          # interior of the dotted inset frame
WIDTH = 0.78                          # fraction of the text width at which LaTeX includes it


def cleaned():
    im = mpimg.imread(SRC)[..., :3].copy()
    for key, ((x0, y0, x1, y1), _, _) in LABELS.items():
        box = im[y0:y1, x0:x1]
        if key.startswith("title"):          # the title strip holds text only
            box[:] = 1.0
            continue
        q = (box * 20).round().reshape(-1, 3)
        vals, cnt = np.unique(q, axis=0, return_counts=True)
        mode = vals[np.argmax(cnt)]
        inmode = (np.round(box * 20) == mode).all(-1)
        dom = np.median(box[inmode], axis=0)                   # exact colour the text sits on
        dev = np.sqrt(((box - dom) ** 2).sum(-1)) > 0.10       # anything not the ground colour
        bluish = (box[..., 2] - box[..., 0]) > 0.16           # lens and mirror bodies stay
        lab, n = label(dev & ~bluish)
        glyph = np.zeros_like(dev)
        for k, sl in enumerate(find_objects(lab), start=1):
            ys, xs = sl
            # a glyph lies inside the box; drawing lines and edges run through its border
            if ys.start == 0 or xs.start == 0 or ys.stop == box.shape[0] or xs.stop == box.shape[1]:
                continue
            glyph |= lab == k
        # the dark-red lettering of 'Beam expander' touches a lens outline; it is
        # recognised by its colour, which no drawn part shares
        darkred = (box[..., 0] - box[..., 1] > 0.12) & (box.mean(-1) < 0.5) & (box[..., 2] < 0.3)
        glyph |= darkred
        glyph = binary_dilation(glyph, iterations=3) & ~bluish
        box[glyph] = dom
    x0, y0, x1, y1 = INSET
    im[y0:y1, x0:x1] = 1.0
    return im


def main():
    fs.set_style()
    im = cleaned(); H, W = im.shape[:2]
    photo = clean_photo(); Hp, Wp = photo.shape[:2]
    px0, px1 = INSET[0] + 10, INSET[2] - 10
    s = (px1 - px0) / Wp
    py0 = 300; py1 = py0 + Hp * s
    X = lambda x: px0 + (x - X0) * s              # composite x -> image x
    Y = lambda y: py0 + y * s                     # crop y -> image y

    def draw(fig):
        ax = fig.add_axes([0, 0, 1, 1])
        ax.imshow(im, interpolation="lanczos")
        ax.imshow(photo, extent=[px0, px1, py1, py0], interpolation="lanczos", zorder=2)
        ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.axis("off")
        for key, ((x0, y0, x1, y1), txt, kind) in LABELS.items():
            xc, yc = MOVE.get(key, (0.5 * (x0 + x1), 0.5 * (y0 + y1)))
            ax.text(xc, yc, txt, ha="center", va="center",
                    fontsize=PT[kind], linespacing=1.1, zorder=5)
        # inset annotations, as in Fig. 2(a)
        yb = py0 - 22
        for (a, b, lab) in ((177, 367, r"$L_0$"), (733, 973, r"$L$"), (997, 1058, r"$\Delta x$")):
            ax.annotate("", xy=(X(a), yb), xytext=(X(b), yb),
                        arrowprops=dict(arrowstyle="|-|", lw=0.6, color="k", mutation_scale=1.8,
                                        shrinkA=0, shrinkB=0), zorder=6)
            ax.text(0.5 * (X(a) + X(b)), yb - 10, lab, ha="center", va="bottom",
                    fontsize=PT["annot"], zorder=6)
        for x in (997, 1058):
            ax.plot([X(x)] * 2, [yb, Y(50)], color="k", lw=0.35, ls=(0, (2, 1.5)), zorder=6)
        ya = py1 + 28
        ax.annotate("", xy=(px1, ya), xytext=(px0 + 190, ya),
                    arrowprops=dict(arrowstyle="-|>", lw=0.6, color="k", mutation_scale=5,
                                    shrinkA=0, shrinkB=0), zorder=6)
        ax.text(px0, ya, "time", ha="left", va="center", fontsize=PT["annot"], zorder=6)
        yl = py1 + 100
        ax.plot([px0 + 900], [yl], marker="x", ms=4, mew=1.1, color="#e8262a", zorder=6)
        ax.text(px0 + 940, yl, "fixed trap", ha="left", va="center", fontsize=PT["annot"], zorder=6)
        ax.plot([px0 + 1380], [yl], marker="x", ms=4, mew=1.1, color="#1fbf2f", zorder=6)
        ax.text(px0 + 1420, yl, "moving trap", ha="left", va="center", fontsize=PT["annot"], zorder=6)
        # 5 um scale bar, calibrated on the 3 um bead (as in Fig. 3a of the main text); set in the
        # clear bottom-left corner of the strip, where its label cannot touch the moving-trap cross
        bl = 5.0 * (52.5 / 3.0) * s
        xb0 = px0 + 14 * s; xb1 = xb0 + bl; ybb = Y(Hp - 16)
        ax.plot([xb0, xb1], [ybb, ybb], color="k", lw=1.2, solid_capstyle="butt", zorder=6)
        ax.text(0.5 * (xb0 + xb1), ybb - 6 * s, r"5 \textmu m", ha="center", va="bottom",
                fontsize=PT["small"], zorder=6)
        return {}, {}

    fs.build(draw, OUT, print_width_in=WIDTH * fs.TEXTWIDTH, height_in=WIDTH * fs.TEXTWIDTH * H / W)


if __name__ == "__main__":
    main()
