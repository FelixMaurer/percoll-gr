# Code for the paper
#   "Characterizing the Percoll-induced interaction potential of red blood cells
#    from micro- to macro-scale"
#   F. Maurer, K. Korneev, C. Haessig, L. Kaestner, C. Wagner, E. Koos,
#   M. P. Lettinga, A. Darras (submitted to PNAS)
#
# Copyright (c) 2026 Felix Maurer
# Licensed under the MIT License, see LICENSE.
# SPDX-License-Identifier: MIT
# -*- coding: utf-8 -*-
"""Common figure style of the paper.

Rules every figure satisfies:
  * text in print is at most the body text size of the paper and uses the document
    font (Computer Modern through usetex);
  * panel labels are the top-most and left-most element of their panel; labels of
    panels side by side share one height, labels of panels on top of each other share
    one x;
  * no text overlaps another text, and no text runs into a neighbouring panel.

The figure is saved with a tight bounding box and its canvas width is iterated until
the saved width equals the width at which LaTeX includes it (``print_width_in``), so
that font sizes in the figure are the font sizes in print.  ``audit`` checks the rules.
"""
import itertools, json, os
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.transforms import Bbox

TEXTWIDTH = 505.7 / 72.27        # PNAS (pnas-new) \textwidth, 17.8 cm, in
COLUMNWIDTH = 246.1 / 72.27      # PNAS \columnwidth, in
BODY_PT = 7.0

PT = dict(panel=7.0, label=7.0, title=7.0, tick=7.0, legend=7.0, annot=7.0, small=7.0)


def set_style():
    mpl.rcParams.update({
        "text.usetex": True,
        "text.latex.preamble": r"\usepackage{amsmath}\usepackage{upgreek}"
                               r"\usepackage{textcomp}\usepackage[T1]{fontenc}",
        "font.family": "serif",
        "font.serif": ["Computer Modern Roman"],
        "font.size": PT["label"],
        "axes.labelsize": PT["label"],
        "axes.titlesize": PT["title"],
        "xtick.labelsize": PT["tick"],
        "ytick.labelsize": PT["tick"],
        "legend.fontsize": PT["legend"],
        "legend.frameon": False,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.minor.width": 0.4, "ytick.minor.width": 0.4,
        "xtick.major.size": 2.8, "ytick.major.size": 2.8,
        "xtick.minor.size": 1.6, "ytick.minor.size": 1.6,
        "xtick.major.pad": 2.0, "ytick.major.pad": 2.0,
        "axes.labelpad": 2.5,
        "axes.titlepad": 3.0,
        "lines.linewidth": 1.0,
        "lines.markersize": 3.5,
        "legend.handlelength": 1.6,
        "legend.borderaxespad": 0.3,
        "legend.labelspacing": 0.3,
        "axes.grid": False,
        "savefig.dpi": 400,
        "figure.dpi": 100,
    })


def um():
    """Upright micro for usetex labels."""
    return r"\textmu"


# --------------------------------------------------------------------- geometry
def _renderer(fig):
    fig.canvas.draw()
    return fig.canvas.get_renderer()


def _undrawn_ticklabels(fig):
    """tick labels matplotlib keeps but does not draw (ticks outside the view)"""
    hidden = set()
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            if not axis.get_visible():          # e.g. the shared x axis of a twinx
                for tk in list(axis.majorTicks) + list(axis.minorTicks):
                    hidden.update((id(tk.label1), id(tk.label2)))
                continue
            try:
                drawn = axis._update_ticks()
            except Exception:
                continue
            keep = {id(l) for tk in drawn for l in (tk.label1, tk.label2)}
            for tk in list(axis.majorTicks) + list(axis.minorTicks):
                for l in (tk.label1, tk.label2):
                    if id(l) not in keep:
                        hidden.add(id(l))
    return hidden


def _visible_texts(fig):
    out = []
    hidden = _undrawn_ticklabels(fig)
    for t in fig.findobj(mpl.text.Text):
        if id(t) in hidden:
            continue
        if not t.get_visible() or not t.get_text().strip():
            continue
        if t.axes is not None and not t.axes.get_visible():
            continue
        if t.axes is not None and not t.axes.axison and t not in t.axes.texts:
            continue                      # tick/axis labels of axes switched off are never drawn
        out.append(t)
    return out


def panel_bbox(members, r):
    """Union of the tight bounding boxes of the artists making up a panel."""
    boxes = []
    for m in members:
        if isinstance(m, Bbox):
            boxes.append(m); continue
        bb = m.get_tightbbox(r)
        if bb is not None and bb.width > 0:
            boxes.append(bb)
    return Bbox.union(boxes)


def _label_bbox(t, r):
    return t.get_window_extent(r)


def _setpix(fig, t, x, y):
    """position a figure-fraction text by display (pixel) coordinates"""
    t.set_position(tuple(fig.transFigure.inverted().transform((x, y))))


def _getpix(fig, t):
    return tuple(fig.transFigure.transform(t.get_position()))


def place_labels(fig, panels, rows=(), cols=(), pad_pt=1.0):
    """Place bold panel labels at the top-left corner of each panel's bounding
    box; lift above the box when the corner is occupied; then align rows (same
    top) and columns (same left)."""
    r = _renderer(fig)
    px = fig.dpi / 72.0
    labels, boxes = {}, {}
    for key, members in panels.items():
        boxes[key] = panel_bbox(members, r)
        labels[key] = fig.text(0, 0, r"\textbf{%s}" % key.upper(), fontsize=PT["panel"],
                               ha="left", va="top", transform=fig.transFigure, zorder=50)
    r = _renderer(fig)
    # occupants: every visible text and every axes patch of the panel
    for key, t in labels.items():
        bb = boxes[key]
        _setpix(fig, t, bb.x0, bb.y1); t.set_va("top")
        r = _renderer(fig)
        lb0 = _label_bbox(t, r)
        m_ = 2.5 * px                                   # a label must not even touch a neighbour
        lb = Bbox.from_extents(lb0.x0 - m_, lb0.y0 - m_, lb0.x1 + m_, lb0.y1 + m_)
        occupied = False
        for other in _visible_texts(fig):
            if other is t or other in labels.values():
                continue
            ob = other.get_window_extent(r)
            if lb.overlaps(ob) and ob.width > 0:
                occupied = True; break
        if not occupied:
            for m in panels[key]:
                if isinstance(m, mpl.axes.Axes) and m.get_visible():
                    ab = m.get_window_extent(r)
                    if lb.overlaps(ab):
                        occupied = True; break
        if occupied:
            _setpix(fig, t, bb.x0, bb.y1 + pad_pt * px); t.set_va("bottom")
    r = _renderer(fig)
    # alignment: rows share the top edge, columns share the left edge
    tops = {k: _label_bbox(t, r).y1 for k, t in labels.items()}
    lefts = {k: _label_bbox(t, r).x0 for k, t in labels.items()}
    for row in rows:
        y = max(tops[k] for k in row)
        for k in row:
            labels[k].set_va("top"); _setpix(fig, labels[k], _getpix(fig, labels[k])[0], y)
    for col in cols:
        x = min(lefts[k] for k in col)
        for k in col:
            lb = _label_bbox(labels[k], r)
            _setpix(fig, labels[k], _getpix(fig, labels[k])[0] + (x - lb.x0), _getpix(fig, labels[k])[1])
    return labels


# ---------------------------------------------------------------------- audit
def audit(fig, scale=1.0, ignore=(), min_pt=6.9):
    """Return a list of problems: print font above BODY_PT or below min_pt,
    overlapping texts, texts entering a foreign axes."""
    r = _renderer(fig)
    texts = [t for t in _visible_texts(fig) if t not in ignore]
    probs = []
    for t in texts:
        p = t.get_fontsize() * scale
        if p > BODY_PT + 0.05:
            probs.append("font %.1f pt > %.0f pt: %r" % (p, BODY_PT, t.get_text()[:40]))
        if p < min_pt - 0.05:
            probs.append("font %.1f pt < %.0f pt: %r" % (p, min_pt, t.get_text()[:40]))
    ext = []
    for t in texts:
        bb = t.get_window_extent(r)
        # shrink by 0.5 pt on each side so touching boxes do not count
        s = 0.5 * fig.dpi / 72.0
        ext.append((t, Bbox.from_extents(bb.x0 + s, bb.y0 + s, bb.x1 - s, bb.y1 - s)))
    for (t1, b1), (t2, b2) in itertools.combinations(ext, 2):
        if b1.width <= 0 or b2.width <= 0:
            continue
        if b1.overlaps(b2):
            probs.append("text overlap: %r <-> %r" % (t1.get_text()[:30], t2.get_text()[:30]))
    axes = [a for a in fig.axes if a.get_visible() and a.axison]

    def related(h, a):
        """same axes, twins, or one contains the other (overlay / inset)."""
        if h is None:
            return False
        if a is h:
            return True
        try:
            if h in a._twinned_axes.get_siblings(a):
                return True
        except Exception:
            pass
        hb, ab = h.get_window_extent(r), a.get_window_extent(r)
        return hb.fully_overlaps(ab) or ab.fully_overlaps(hb) or             (hb.overlaps(ab) and Bbox.intersection(hb, ab).width * Bbox.intersection(hb, ab).height
             > 0.8 * min(hb.width * hb.height, ab.width * ab.height))

    for t, b in ext:
        for a in axes:
            if related(t.axes, a):
                continue
            if b.overlaps(a.get_window_extent(r)):
                probs.append("text %r enters axes %s" % (t.get_text()[:30], a.get_label() or hex(id(a))[-5:]))
    return probs


# ---------------------------------------------------------------------- build
def build(draw, out, print_width_in=TEXTWIDTH, height_in=4.0, pad_in=0.02,
          iters=4, audit_ignore=None, report=True):
    """Draw with `draw(fig)` -> (panels, align) and save so that the saved width
    equals `print_width_in`.  Returns the audit problems."""
    w = print_width_in
    h = height_in
    for it in range(iters):
        fig = plt.figure(figsize=(w, h))
        res = draw(fig)
        panels, align = res if isinstance(res, tuple) else (res, {})
        labels = place_labels(fig, panels, **align) if panels else {}
        r = _renderer(fig)
        bb = fig.get_tightbbox(r)
        saved_w = bb.width + 2 * pad_in
        ratio = print_width_in / saved_w
        if abs(ratio - 1) < 0.004 or it == iters - 1:
            break
        w *= ratio; h *= ratio
        plt.close(fig)
    fig.savefig(out, bbox_inches="tight", pad_inches=pad_in)
    if out.endswith(".pdf"):
        fig.savefig(out[:-4] + ".png", bbox_inches="tight", pad_inches=pad_in)
    scale = ratio
    ign = list(audit_ignore(fig)) if callable(audit_ignore) else []
    probs = audit(fig, scale=scale, ignore=ign)
    info = dict(out=os.path.basename(out), canvas_in=[round(w, 3), round(h, 3)],
                saved_width_in=round(saved_w, 3), print_width_in=round(print_width_in, 3),
                scale=round(scale, 4), problems=probs)
    if report:
        print(json.dumps(info, indent=1))
    plt.close(fig)
    return probs
