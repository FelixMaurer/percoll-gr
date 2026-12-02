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
"""Shared drawing helpers for the model demonstration (used by fig2_methods.py).

Loads the demonstration run of run_column_demo.py and provides the colour map and
panels for varphi(z, rho), psi(z, t) and the end-state profile.
"""
import os, sys, json
from paths import ROOT, DATA, DERIVED, OUT  # noqa: F401
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.image as mpimg
from matplotlib.patches import Rectangle, FancyArrowPatch
from matplotlib.lines import Line2D
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import figstyle as fs
from grlib import HERE, DATA, load_gr, first_peak
from endstates import nyq, modulation

ASSETS = os.path.join(DATA, "schematic")
GR_COND = (20, 60)          # hematocrit, IPS of the g(r) drawn in (b)
RED = "#b22222"
PT = fs.PT

CH = np.array([[145.7586, 134.7227, 130.9048], [-130.4334, -124.1164, -101.2598],
               [0.4656, -0.4106, -0.4582], [0.7014, 0.3524, 0.4840], [2.4949, 2.2571, 5.9188]])


def _cm(b, x):
    xc = np.asarray(x).astype(complex); t = (xc - b[2]) / b[3]
    return np.real(b[0] + b[1] * t / (1 + t ** b[4]) ** (1 / b[4]))


def psi_to_rgb(psi_pct):
    lg = np.log10(np.maximum(np.asarray(psi_pct, float), 1e-6) / 2.22)
    return np.clip(np.stack([_cm(CH[:, i], lg) for i in range(3)], -1), 0, 255) / 255.0


def red_cmap(pmin, pmax, n=512):
    pmin = max(float(pmin), 0.01); pmax = max(float(pmax), pmin * 1.001)
    return mcolors.ListedColormap(psi_to_rgb(np.linspace(pmin, pmax, n)))


# ------------------------------------------------------------------ assets
def tubes_clean():
    """tubes.png with the baked-in omega and Lambda (glyphs and arrow) made
    transparent; they are redrawn as text in the document font."""
    out = os.path.join(ASSETS, "tubes_clean.png")
    im = mpimg.imread(os.path.join(ASSETS, "tubes.png")).copy()      # RGBA, float
    im[198:270, 512:612, 3] = 0.0            # omega glyph (the rotation circle starts at y~272)
    im[522:756, 1126:, 3] = 0.0              # Lambda arrow and glyph, right of the banded tube
    plt.imsave(out, im)
    return im


def _img(ax, im):
    ax.imshow(im, interpolation="lanczos"); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def _fxy(fig, ax, x, y):
    return fig.transFigure.inverted().transform(ax.transData.transform((x, y)))


def zoom_cone(fig, ax_src, box, ax_dst, color="0.3", skip=None):
    """box on ax_src (data coords); its two left corners open onto the right edge
    of ax_dst, which is framed: 'ax_dst is a magnified view of this box'."""
    x0, y0, w, h = box
    ax_src.add_patch(Rectangle((x0, y0), w, h, fill=False, ec=color, lw=0.9, zorder=5))
    bb = ax_dst.get_position()
    c1, c2 = _fxy(fig, ax_src, x0, y0), _fxy(fig, ax_src, x0, y0 + h)
    top, bot = (c1, c2) if c1[1] > c2[1] else (c2, c1)
    for (sx, sy), (dx, dy) in ((top, (bb.x1, bb.y1)), (bot, (bb.x1, bb.y0))):
        pieces = [((dx, dy), (sx, sy))]
        if skip is not None:                 # interrupt the line where it passes a plot
            xa, xb = skip
            f = lambda x: dy + (sy - dy) * (x - dx) / (sx - dx)
            pieces = [((dx, dy), (xa, f(xa))), ((xb, f(xb)), (sx, sy))]
        for (p0, p1) in pieces:
            fig.add_artist(Line2D([p0[0], p1[0]], [p0[1], p1[1]], color=color, lw=0.6,
                                  ls=(0, (3, 2)), transform=fig.transFigure, zorder=-1))
    fig.add_artist(Rectangle((bb.x0, bb.y0), bb.width, bb.height, fill=False, ec=color,
                             lw=0.8, transform=fig.transFigure, zorder=1))


def zoom_wedge(fig, ax_src, box, frame, color="0.25"):
    """box on ax_src (data coords) opening onto `frame` = (x0, y0, x1, y1) in figure
    fraction: the frame is drawn, and the two rays from the box's left corners to
    the frame's right corners bound a lightly shaded wedge."""
    from matplotlib.patches import Polygon
    x0, y0, w, h = box
    c1, c2 = _fxy(fig, ax_src, x0, y0), _fxy(fig, ax_src, x0, y0 + h)
    c3, c4 = _fxy(fig, ax_src, x0 + w, y0), _fxy(fig, ax_src, x0 + w, y0 + h)
    top, bot = (c1, c2) if c1[1] > c2[1] else (c2, c1)
    fx0, fy0, fx1, fy1 = frame
    # the source box is drawn on top of the wedge, in figure coordinates
    bx0, by0 = min(c1[0], c3[0]), min(c1[1], c2[1]); bx1, by1 = max(c1[0], c3[0]), max(c1[1], c2[1])
    fig.add_artist(Rectangle((bx0, by0), bx1 - bx0, by1 - by0, fill=False, ec=color, lw=0.9,
                             transform=fig.transFigure, zorder=8))
    fig.add_artist(Polygon([top, (fx1, fy1), (fx1, fy0), bot], closed=True, transform=fig.transFigure,
                           facecolor=color, alpha=0.13, lw=0, zorder=6))
    for a, b in ((top, (fx1, fy1)), (bot, (fx1, fy0))):
        fig.add_artist(Line2D([a[0], b[0]], [a[1], b[1]], color=color, lw=0.7,
                              transform=fig.transFigure, zorder=7))
    fig.add_artist(Rectangle((fx0, fy0), fx1 - fx0, fy1 - fy0, fill=False, ec=color, lw=0.9,
                             transform=fig.transFigure, zorder=1))


def _seg(fig, pts, head=False, color=RED, lw=1.3):
    """polyline in figure fraction; arrowhead on the last segment if head."""
    xs, ys = zip(*pts)
    if head:
        if len(pts) > 2:
            fig.add_artist(Line2D(xs[:-1], ys[:-1], color=color, lw=lw, solid_capstyle="butt",
                                  transform=fig.transFigure, zorder=6))
        fig.add_artist(FancyArrowPatch(pts[-2], pts[-1], transform=fig.transFigure,
                                       arrowstyle="-|>", mutation_scale=9, lw=lw,
                                       color=color, zorder=6, shrinkA=0, shrinkB=0))
    else:
        fig.add_artist(Line2D(xs, ys, color=color, lw=lw, solid_capstyle="butt",
                              transform=fig.transFigure, zorder=6))


# ------------------------------------------------------------------ data
def load_demo():
    d = np.load(os.environ.get("FIG1_DATA", os.path.join(DERIVED, "fig1_demo.npz")))
    t_psi = d["t_psi"]
    M = d["M"] if d["M"].ndim == 2 else d["M"][:, None]
    tb = []
    for j in range(M.shape[1]):
        cr = np.flatnonzero(M[:, j] > 0.15)
        tb.append(t_psi[cr[0]] / 60 if len(cr) else np.inf)
    j = int(np.argmin([abs(t - 15.0) for t in tb]))
    P = np.stack([nyq(d["psi_t"][k, j] * 100.0) for k in range(d["psi_t"].shape[0])])
    return dict(d=d, j=j, t_band=tb[j], t_psi=t_psi, phi=d["phi"][:, j], t_phi=d["t_phi"],
                z=d["z"] * 100.0, R=d["R"], P=P, ell=float(d["meta"][0]), nu=float(d["nu"][j]),
                factor=float(d["factor"][j]) if "factor" in d.files else np.nan)


def main():
    fs.set_style()
    UM, PCT = r"\textmu m", r"\%"
    D = load_demo()
    z, R, P, t_psi, phi, t_phi = D["z"], D["R"], D["P"], D["t_psi"], D["phi"], D["t_phi"]
    zmax = float(z[-1])
    im_t = tubes_clean()
    im_n = mpimg.imread(os.path.join(ASSETS, "network.png"))
    im_d = mpimg.imread(os.path.join(ASSETS, "doublet.png"))
    G = load_gr()
    key = next(k for k in G if k[1:] == GR_COND and k[0].lower().startswith("undir"))
    r, _, gr = G[key]
    _, rr = first_peak(r, gr)
    l0 = int(np.argmax(gr > 0))                       # n_c integrates from contact
    vmax = float(P.max()); blood = red_cmap(0.01, vmax)
    want = [min(range(len(t_phi)), key=lambda k: abs(t_phi[k] - T)) for T in (300.0, t_phi[-1])]
    zmid = (z > 0.20 * zmax) & (z < 0.80 * zmax)
    F = np.stack([phi[k] * 100 for k in want])[:, zmid, :]
    vmax_a = float(np.percentile(F[F > 0], 99.0))

    def draw(fig):
        W_, H_ = fig.get_size_inches()
        # --------------------------------------------------------- geometry
        top = fig.add_gridspec(1, 7, width_ratios=[1.00, 0.06, 1.05, 0.36, 1.00, 0.34, 1.12],
                               left=0.035, right=0.985, top=0.965, bottom=0.655, wspace=0.0)
        ax_a = fig.add_subplot(top[0]); ax_b = fig.add_subplot(top[2])
        ax_g = fig.add_subplot(top[4]); ax_c = fig.add_subplot(top[6])
        bot = fig.add_gridspec(1, 8, width_ratios=[0.045, 0.20, 0.62, 0.62, 0.10, 1.35, 0.95, 0.045],
                               left=0.075, right=0.93, top=0.46, bottom=0.08, wspace=0.0)
        cb_phi = fig.add_subplot(bot[0])
        d1 = fig.add_subplot(bot[2]); d2 = fig.add_subplot(bot[3], sharey=d1)
        ax_e = fig.add_subplot(bot[5], sharey=d1); ax_f = fig.add_subplot(bot[6], sharey=d1)
        cb_psi = fig.add_subplot(bot[7])
        # the psi colour bar needs its own gap, the others sit side by side
        pe, pf, pc = ax_e.get_position(), ax_f.get_position(), cb_psi.get_position()
        gap = 0.012
        ax_e.set_position([pe.x0, pe.y0, pe.width - gap, pe.height])
        ax_f.set_position([pf.x0 + 0.030, pf.y0, pf.width - 0.030 - 0.026, pf.height])
        cb_psi.set_position([pc.x0 - 0.012, pc.y0, pc.width, pc.height])
        p1, p2 = d1.get_position(), d2.get_position()
        d2.set_position([p1.x1 + 0.006, p2.y0, p2.width - 0.006, p2.height])

        # --------------------------------------------------------- (a) doublet
        _img(ax_a, im_d); ax_a.set_title("doublet", pad=8); ax_a.set_anchor("N")
        # --------------------------------------------------------- (b) network + g(r)
        _img(ax_b, im_n); ax_b.set_title("network", pad=8); ax_b.set_anchor("N")
        Hn, Wn = im_n.shape[:2]
        ax_b.text(0.845, 0.075, "10 " + UM, transform=ax_b.transAxes, ha="center", va="bottom",
                  fontsize=PT["small"])
        ax_g.plot(r, gr, color="#3b2f8f", lw=1.1)
        ax_g.fill_between(r[l0:rr + 1], 0.0, gr[l0:rr + 1], color="#3b2f8f", alpha=0.22, lw=0)
        ax_g.axhline(1.0, color="0.5", ls="--", lw=0.6)
        ax_g.set_xlim(0, 8); ax_g.set_ylim(0, gr.max() * 1.08)
        ax_g.set_xticks([0, 2, 4, 6, 8]); ax_g.set_yticks([0, 20, 40, 60])
        ax_g.set_xlabel(r"$r$ (" + UM + ")"); ax_g.set_ylabel(r"$g(r)$", labelpad=1)
        ax_g.set_facecolor("white")
        # --------------------------------------------------------- (c) tubes
        _img(ax_c, im_t); ax_c.set_title("tube", pad=8); ax_c.set_anchor("N")
        ax_c.set_xlim(0, im_t.shape[1] + 60)
        ax_c.text(560, 262, r"$\omega$", ha="center", va="bottom", fontsize=PT["label"])
        yb1, yb2, xl = 539.0, 739.0, 1175.0            # band centres and dimension line
        for yy in (yb1, yb2):
            ax_c.plot([1110, 1215], [yy, yy], color="k", lw=0.6)
        ax_c.annotate("", xy=(xl, yb1), xytext=(xl, yb2), annotation_clip=False,
                      arrowprops=dict(arrowstyle="<|-|>", color="k", lw=0.7, shrinkA=0, shrinkB=0,
                                      mutation_scale=5))
        ax_c.text(1235, 0.5 * (yb1 + yb2), r"$\Lambda$", ha="left", va="center",
                  fontsize=PT["label"])

        # --------------------------------------------------------- (d) varphi
        ext = [R[0], R[-1], z[0], z[-1]]
        for n, (k, ax) in enumerate(zip(want, (d1, d2))):
            ax.imshow(phi[k].T * 100, aspect="auto", origin="lower", cmap=blood,
                      vmin=0, vmax=vmax_a, extent=ext)
            ax.set_xticks([1090, 1110])
            ax.text(0.07, 0.975, r"$t=%.0f$ min" % (t_phi[k] / 60), transform=ax.transAxes,
                    fontsize=PT["small"], va="top", ha="left", color="0.1")
        d1.set_ylabel(r"$z$ (cm)")
        plt.setp(d2.get_yticklabels(), visible=False)
        d1.set_ylim(z[0], z[-1])
        # one x label centred under the pair
        pp = d1.get_position(); qq = d2.get_position()
        d1.set_xlabel(r"$\rho$ (kg\,m$^{-3}$)")
        d1.xaxis.set_label_coords((qq.x1 - pp.x0) / (2 * pp.width), -0.115)
        d1.set_title(r"$\varphi(z,\rho)$", x=(qq.x1 - pp.x0) / (2 * pp.width), pad=4)
        # --------------------------------------------------------- (e) psi(z, t)
        ax_e.imshow(P.T, aspect="auto", origin="lower", cmap=blood, vmin=0, vmax=vmax,
                    extent=[t_psi[0] / 60, t_psi[-1] / 60, z[0], z[-1]])
        ax_e.set_xlabel(r"$t$ (min)")
        plt.setp(ax_e.get_yticklabels(), visible=False)
        ax_e.set_title(r"$\psi(z,t)=\int\varphi(z,\rho)\,\mathrm{d}\rho$", pad=4)
        # --------------------------------------------------------- (f) end profile
        pend = P[-1]
        ax_f.plot(pend, z, lw=0.7, color="firebrick")
        ax_f.set_xlim(0, float(pend.max()) * 1.06)
        ax_f.set_xlabel(r"$\psi$ (" + PCT + ")")
        plt.setp(ax_f.get_yticklabels(), visible=False)
        ax_f.set_title(r"$\psi(z,t_{\mathrm{end}})$", pad=4)
        inner = (z > 0.40 * zmax) & (z < 0.62 * zmax)
        zi = z[inner]; pi_ = pend[inner]
        a = pi_ - np.polyval(np.polyfit(zi, pi_, 3), zi)
        pk = [i for i in range(1, len(a) - 1) if a[i] > a[i - 1] and a[i] >= a[i + 1] and a[i] > 0]
        jp = len(pk) // 2; z0, z1 = zi[pk[jp]], zi[pk[jp + 1]]
        xpk = max(pi_[pk[jp]], pi_[pk[jp + 1]])
        xe0, xe1 = xpk + 0.4, xpk + 3.6                  # extension lines from the peaks
        for zz, ip in ((z0, pk[jp]), (z1, pk[jp + 1])):
            ax_f.plot([pi_[ip] + 0.3, xe1], [zz, zz], color="k", lw=0.5)
        xd = xpk + 2.6                                   # dimension: arrows from outside
        L = z1 - z0
        ax_f.annotate("", xy=(xd, z1), xytext=(xd, z1 + 1.9 * L),
                      arrowprops=dict(arrowstyle="-|>", color="k", lw=0.6, mutation_scale=5,
                                      shrinkA=0, shrinkB=0))
        ax_f.annotate("", xy=(xd, z0), xytext=(xd, z0 - 1.9 * L),
                      arrowprops=dict(arrowstyle="-|>", color="k", lw=0.6, mutation_scale=5,
                                      shrinkA=0, shrinkB=0))
        ax_f.text(xe1 + 0.6, 0.5 * (z0 + z1), r"$\Lambda$", ha="left", va="center",
                  fontsize=PT["label"])
        # --------------------------------------------------------- colour bars
        sm = plt.cm.ScalarMappable(cmap=blood, norm=plt.Normalize(0, vmax))
        cb = fig.colorbar(sm, cax=cb_psi); cb.set_label(r"$\psi$ (" + PCT + ")", labelpad=2)
        sm2 = plt.cm.ScalarMappable(cmap=blood, norm=plt.Normalize(0, vmax_a * 100))
        cb2 = fig.colorbar(sm2, cax=cb_phi)
        cb_phi.yaxis.set_ticks_position("left"); cb_phi.yaxis.set_label_position("left")
        cb2.set_label(r"$\varphi$ ($10^{-2}$\," + PCT + ")", labelpad=1)

        # --------------------------------------------------------- zooms and arrows
        fig.canvas.draw()
        r_ = fig.canvas.get_renderer()
        inv = fig.transFigure.inverted()
        bb_n = ax_b.get_position()                    # drawn image box (aspect applied)
        gp = ax_g.get_position()
        # g(r) inside the vertical extent of the network image: room below for its x label
        ax_g.set_position([gp.x0, bb_n.y0 + 0.30 * bb_n.height, gp.width, 0.62 * bb_n.height])
        fig.canvas.draw()
        gtb = inv.transform(ax_g.get_tightbbox(r_).get_points())
        pad = 0.006
        frame_b = (bb_n.x0 - pad, min(bb_n.y0, gtb[0, 1]) - pad, gtb[1, 0] + pad, bb_n.y1 + pad)
        Ht, Wt = im_t.shape[:2]
        zoom_wedge(fig, ax_c, (0.06 * Wt, 0.40 * Ht, 0.14 * Wt, 0.12 * Ht), frame_b)
        ba = ax_a.get_position()
        zoom_wedge(fig, ax_b, (0.30 * Wn, 0.52 * Hn, 0.17 * Wn, 0.14 * Hn),
                   (ba.x0, ba.y0, ba.x1, ba.y1))
        bb_g, bb_a = ax_g.get_position(), ba
        gl = inv.transform(ax_g.yaxis.label.get_window_extent(r_).get_points())
        # network -> g(r): into the free space left of the g(r) ylabel, at mid height
        ym = bb_g.y0 + 0.62 * bb_g.height
        _seg(fig, [(bb_n.x1 + 0.004, ym), (gl[0, 0] - 0.004, ym)], head=True, color="0.25", lw=0.9)
        # the rail under the schematic: force (a) and g(r) (b) join, nu, mu -> Lambda
        xl_ = np.array([[0, frame_b[1]], [0, frame_b[1]]])
        y_rail = frame_b[1] - 0.045
        xa = bb_a.x0 + 0.5 * bb_a.width
        xg = bb_g.x0 + 0.5 * bb_g.width
        xL, yL = _fxy(fig, ax_c, xl, yb2)
        _seg(fig, [(xa, bb_a.y0 - 0.004), (xa, y_rail), (xg, y_rail)])
        _seg(fig, [(xg, xl_[0, 1] - 0.006), (xg, y_rail)])
        _seg(fig, [(xg, y_rail), (xL, y_rail), (xL, yL - 0.012)], head=True)
        fig.text(0.5 * (xg + xL), y_rail + 0.008, r"$\nu,\ \mu$", ha="center", va="bottom",
                 color=RED, fontsize=PT["label"])
        from matplotlib.transforms import Bbox
        fb = Bbox(fig.transFigure.transform([[frame_b[0], frame_b[1]], [frame_b[2], frame_b[3]]]))
        panels = {"a": [ax_a], "b": [ax_b, ax_g, fb], "c": [ax_c],
                  "d": [cb_phi, d1, d2], "e": [ax_e], "f": [ax_f, cb_psi]}
        return panels, dict(rows=[["a", "b", "c"], ["d", "e", "f"]], cols=[["a", "d"]])

    out = os.environ.get("FIG1_OUT", os.path.join(OUT, "figure_1_system.pdf"))
    fs.build(draw, out, print_width_in=fs.TEXTWIDTH, height_in=4.55)
    json.dump(dict(factor=D["factor"], nu=D["nu"], ell_um=D["ell"] * 1e6, t_band_min=float(D["t_band"]),
                   t_end_min=float(t_psi[-1] / 60), t_phi_late_min=float(t_phi[want[1]] / 60)),
              open(os.path.join(DERIVED, "fig1_demo_choice.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
