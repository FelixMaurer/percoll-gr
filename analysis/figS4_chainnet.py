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
"""SI Figure S4: the chain-only drive falls short; the cross-linked network carries the onset.

(a) E_int = n_c W_tw/phi_bulk (all first-shell contacts) and E_chain = 2 W_tw/phi_bulk
    (axial contacts only) against the buoyant trap and the simulated onset window;
(b) coordination per condition split into axial (n_axial = 2) and lateral contacts.
Writes figures/figureS_chainnet.pdf.
"""
import os, sys, csv
from paths import ROOT, DATA, DERIVED, OUT  # noqa: F401
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.cm as cm
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, NullFormatter, NullLocator
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import figstyle as fs
from grlib import HERE, DATA, load_wtw, KEEP, HCT_LIST, EXCLUDE_DIRECTED

PT = fs.PT

PHI_GEL=0.30
# sigma = equivalent-sphere RADIUS of a cell of volume V_C (the previous 5.6e-6 was the
# diameter).  E_int carries no volume-fraction divisor -- see build_figure_composite.py.
A_G, V_C, SIG_RHO = 2000*9.81, 9e-17, 4.0
SIGMA = (3.0*V_C/(4.0*np.pi))**(1.0/3.0)       # 2.78e-6 m
E_BUOY = A_G*V_C*SIG_RHO*SIGMA*1e18            # aJ

def main():
    fs.set_style()
    W=load_wtw(); cmap=cm.viridis; norm=plt.Normalize(20,87); mk={15:"D",18:"o",20:"s",25:"^"}
    Et={k:W[k]["n_c"]*W[k]["W"] for k in KEEP}           # full first-shell
    Ec={k:2.0*W[k]["W"] for k in KEEP}                   # chain only (n_axial=2)
    nb=max(v for k,v in Et.items() if k[1]<60); bd=min(v for k,v in Et.items() if k[1]>=60)
    ii=sorted({i for _,i in KEEP})
    dec={(int(r["hct"]),int(r["ips"])):r for r in csv.DictReader(open(os.path.join(DATA,"coordination_decomposition.csv")))}
    order=[k for k in sorted(KEEP,key=lambda x:(x[1],x[0])) if k in dec]; xe=np.arange(len(order))
    n_c=np.array([W[k]["n_c"] for k in order]); n_ax=np.full(len(order),2.0); n_lat=n_c-2.0
    pmean=np.mean([float(dec[k]["occupancy_p"]) for k in order]); Nmean=1.0/(1.0-pmean)

    def draw(fig):
        gs=fig.add_gridspec(1,2,width_ratios=[1.0,1.35],left=0.07,right=0.995,top=0.97,bottom=0.17,wspace=0.27)
        axd=fig.add_subplot(gs[0]); axr=fig.add_subplot(gs[1])

        # (a) two competing binding energies vs the buoyant trap + onset window
        axd.axhspan(nb,bd,color="green",alpha=.13)
        axd.axhline(E_BUOY,color="k",ls="--",lw=0.8)
        axd.plot(ii,[Ec[[k for k in KEEP if k[1]==i][0]] for i in ii],":",color="0.45",lw=0.9,zorder=1)
        for (h,i) in KEEP:
            axd.plot(i,Et[(h,i)],mk[h],ms=4.5,mfc=cmap(norm(i)),mec="k",mew=0.5,zorder=3)
            axd.plot(i,Ec[(h,i)],mk[h],ms=4,mfc="none",mec="0.4",mew=0.6,zorder=2)
        axd.set_yscale("log"); axd.set_xlabel(r"IPS (\%)"); axd.set_ylabel(r"energy (aJ)", labelpad=1)
        axd.set_xlim(20,92); axd.set_xticks([30,40,50,60,70,80,90])
        axd.set_ylim(2.5,75)
        axd.yaxis.set_major_locator(FixedLocator([3,5,10,20,50]))
        axd.yaxis.set_major_formatter(matplotlib.ticker.FixedFormatter(["3","5","10","20","50"]))
        axd.yaxis.set_minor_formatter(NullFormatter())
        axd.legend(handles=[Line2D([0],[0],marker="o",mfc="0.5",mec="k",mew=0.5,ls="none",ms=4.5,label=r"$E_\mathrm{int}$"),
                            Line2D([0],[0],marker="o",mfc="none",mec="0.4",mew=0.6,ls="none",ms=4,label=r"$E_\mathrm{chain}$"),
                            Line2D([0],[0],color="k",ls="--",lw=0.8,label=r"$E_\mathrm{buoy}$")],
                   loc="lower right", handletextpad=0.4)

        # (b) coordination decomposition: axial (chain) vs lateral/staggered
        axr.bar(xe,n_ax,color="#3b6ea5",label=r"axial (chain)")
        axr.bar(xe,n_lat,bottom=n_ax,color="#e08a2e",label=r"lateral / staggered")
        # two-row condition key under each bar: hematocrit (top row) and IPS (bottom row); the row
        # names are set once at the left instead of the cryptic "H20/I25" codes
        axr.set_xticks(xe); axr.set_xticklabels([f"{h}\n{i}" for h,i in order],fontsize=PT["small"])
        axr.tick_params(axis="x", length=0, pad=2.5)
        # same two-line layout as the tick labels, so the rows line up exactly
        axr.annotate("Hct (\\%)\nIPS (\\%)", xy=(0,0), xycoords="axes fraction", xytext=(-10, -2.5),
                     textcoords="offset points", ha="right", va="top", multialignment="right",
                     fontsize=PT["small"])
        axr.set_xlim(-0.6,len(order)-0.4)
        axr.set_ylabel(r"$n_\mathrm{gel}$", labelpad=1); axr.set_ylim(0,8.5); axr.set_yticks([0,2,4,6,8])
        axr.legend(loc="upper left", handlelength=1.4)
        pass   # the axial fraction and the chain length are quoted in the caption
        return {"a":[axd],"b":[axr]}, dict(rows=[["a","b"]])

    out=os.path.join(OUT, "figureS_chainnet.pdf")
    fs.build(draw, out, print_width_in=fs.TEXTWIDTH, height_in=2.6)
    print("wrote",os.path.abspath(out))

if __name__=="__main__": main()
