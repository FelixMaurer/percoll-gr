# Code for the paper
#   "Characterizing the Percoll-induced interaction potential of red blood cells
#    from micro- to macro-scale"
#   F. Maurer, K. Korneev, C. Haessig, L. Kaestner, C. Wagner, E. Koos,
#   M. P. Lettinga, A. Darras (submitted to PNAS)
#
# Copyright (c) 2026 Felix Maurer
# Licensed under the MIT License, see LICENSE.
# SPDX-License-Identifier: MIT
"""Shared loading / first-shell utilities and a common figure style for the paper figures.
"""
import os, csv
from paths import ROOT, DATA, DERIVED, OUT  # noqa: F401
from collections import defaultdict
import numpy as np

# ---- consistent look across every figure (serif + Computer-Modern math to match RevTeX) ----
FS = dict(base=15.5, label=16, tick=14.5, legend=14, panel=17)   # prints 7-10 pt over canvas widths 11-15.4 in

def set_style():
    import matplotlib as mpl
    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": ["CMU Serif", "DejaVu Serif", "Times New Roman", "STIXGeneral"],
        "mathtext.fontset": "cm",
        "font.size": FS["base"], "axes.titlesize": FS["panel"], "axes.labelsize": FS["label"],
        "xtick.labelsize": FS["tick"], "ytick.labelsize": FS["tick"], "legend.fontsize": FS["legend"],
        "axes.linewidth": 0.9, "xtick.direction": "out", "ytick.direction": "out",
        "legend.frameon": False, "figure.dpi": 150,
    })

def panel_label(ax, s, dx=-42, dy=6):
    """Sans-serif bold panel letter aligned to the top-left corner of the panel."""
    ax.annotate(s, xy=(0.0, 1.0), xycoords="axes fraction",
                xytext=(dx, dy), textcoords="offset points",
                fontsize=FS["panel"], fontweight="bold", family="sans-serif",
                va="bottom", ha="left", annotation_clip=False)

HERE = os.path.dirname(os.path.abspath(__file__))

EXCLUDE_HCT = (30,)
# Conditions whose DIRECTED source file is unusable.  RBC_015_IPS_80_gr_directed_data.xlsx
# carries 100 r_mean values but only 9 g_r_mean values, all at r <= 1.7 um, i.e. inside the
# steric hole and short of the first coordination shell.  The matching UNDIRECTED file is
# complete, so this condition stays in the n_c / E_int / band-map analysis and is dropped
# only from the directed chain-versus-network decomposition.
EXCLUDE_DIRECTED = {(15, 80)}          # <-- the 30% hematocrit g(r) series is an outlier: excluded everywhere
KEEP = [(15,60),(15,80),(18,60),(18,87),(20,25),(20,35),(20,40),(20,50),(20,60),(20,80),
        (25,25),(25,35),(25,40),(25,50),(25,60)]   # + 5 conditions from the June 2026 g(r) set
IPS_LIST = [25,35,40,50,60,80,87]
HCT_LIST = [15,18,20,25]
HCT_LS   = {15:"-.", 18:"-", 20:"--", 25:":"}
KB, TEMP = 1.380649e-23, 310.0
KBT_AJ = KB*TEMP*1e18                      # 0.00428 aJ
PHI_GEL = 0.30                             # gel (confocal) volume fraction
V_CELL  = 90.0                             # single-cell volume, um^3 (90 fL)

def load_gr():
    G = defaultdict(list)
    for d in csv.DictReader(open(os.path.join(DATA,"all_gr_curves_extended.csv"))):
        if int(d["hct"]) in EXCLUDE_HCT: continue
        G[(d["type"],int(d["hct"]),int(d["ips"]))].append(
            (float(d["r_um"]), float(d["g_raw"]), float(d["g_norm"])))
    out={}
    for k,v in G.items():
        a=np.array(sorted(v)); out[k]=(a[:,0],a[:,1],a[:,2])
    return out

def load_wtw():
    W={}
    for r in csv.DictReader(open(os.path.join(DATA,"nu_legitimate_firstorder_extended.csv"))):
        if int(r["hct"]) in EXCLUDE_HCT: continue
        W[(int(r["hct"]),int(r["ips"]))]=dict(n_c=float(r["n_c"]), W=float(r["W_tw_aJ"]),
                                              E=float(r["E_int_aJ"]), nu=float(r["nu_FO_firstorder"]))
    return W

def first_peak(r,g):
    """(left, right) index of the first coordination shell of an undirected curve."""
    im=int(np.argmax(g)); l=im
    while l>0 and g[l-1]<g[l] and g[l-1]>0.05*g[im]: l-=1
    rr=im
    while rr<len(g)-1 and g[rr+1]<=g[rr]: rr+=1
    return l,rr

def directed_3d(G,h,i,convention="axial2"):
    """g_par->3D(r) = C * g_par(r) / r^2, C set by one of two conventions.

    convention='axial2'  (default): fix C so the directed first shell holds exactly
        n_axial = 2 neighbours (one per face of the biconcave disc -- the saturated-rouleau
        upper bound), C = 2 V / (4 pi phi_gel * int_peak g_par dr).  Geometric, self-contained.
    convention='firstshell' (retained for the SI provenance panel): match the directed
        first-shell integral to the undirected coordination -- tautological (forces nu_dir==nu_undir).

    Either way the raw directed curve (g_raw) is used; the unreliable axial-tail normalisation
    (g_norm) is never used.  The peak window (lo,hi) is taken from the undirected curve.
    """
    ru,_,gu = G[("undirected",h,i)]
    rd,gdraw,_ = G[("directed",h,i)]
    l,rr = first_peak(ru,gu); lo,hi = ru[l],ru[rr]
    md=(rd>=lo)&(rd<=hi)
    Ipar = np.trapezoid(gdraw[md], rd[md])
    if convention=="firstshell":
        mu=(ru>=lo)&(ru<=hi)
        C = np.trapezoid(gu[mu]*ru[mu]**2, ru[mu]) / Ipar
    else:                                             # axial2
        C = 2.0*V_CELL / (4.0*np.pi*PHI_GEL*Ipar)
    return rd, C*gdraw/np.maximum(rd,1e-9)**2, (lo,hi)

def n_shell(r, g3d, lo, hi):
    """first-shell coordination of a 3D-equivalent curve, n = 4 pi (phi_gel/V) int_peak g r^2 dr."""
    m=(r>=lo)&(r<=hi)
    return 4.0*np.pi*(PHI_GEL/V_CELL)*np.trapezoid(g3d[m]*r[m]**2, r[m])

def force_shape():
    """Universal tweezer potential shape s(r): U_tw(r) = W_tw * s(r), min = -1 at r0."""
    F=sorted([(float(x["r_um"]),float(x["U_aJ"])) for x in
              csv.DictReader(open(os.path.join(DATA,"panelA_pmf_curves.csv")))
              if x["series"]=="force" and int(round(float(x["IPS"])))==50])
    sh=float(next(r["force_shift_um"] for r in csv.DictReader(open(os.path.join(DATA,"panelA_pmf_meta.csv")))
                  if int(round(float(r["IPS"])))==50))
    r=np.array([a[0] for a in F])-sh; s=np.array([a[1] for a in F])/4.882954
    return r, s, r[int(np.argmin(s))]
