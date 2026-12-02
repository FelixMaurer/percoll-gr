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
"""SI Figure S2: the cohesive drive is the strong-adhesion limit of the HNC kernel.

(a) u_HNC = -W[g-1-ln g] and its strong-coupling limit -W g for a representative condition;
(b) nu_HNC/nu_coh for every condition against the first-peak height, with the
    asymptote (g-1-ln g)/g.
Writes figures/figureS1_hnc.pdf.
"""
import os, sys, numpy as np
from paths import ROOT, DATA, DERIVED, OUT  # noqa: F401
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.cm as cm
from matplotlib.lines import Line2D
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import figstyle as fs
from grlib import HERE, load_gr, load_wtw, first_peak, KEEP, IPS_LIST, HCT_LIST

PT = fs.PT
UM = r"\textmu m"


def main():
    fs.set_style()
    G=load_gr(); W=load_wtw(); cmap=cm.viridis; norm=plt.Normalize(20,87)
    mk={15:"D",18:"o",20:"s",25:"^"}
    gm=[]; rt=[]

    def draw(fig):
        gm.clear(); rt.clear()
        gs=fig.add_gridspec(1,2,left=0.08,right=0.995,top=0.97,bottom=0.25,wspace=0.26)
        A=fig.add_subplot(gs[0]); B=fig.add_subplot(gs[1])
        r,_,g=G[("undirected",18,87)]; g=np.maximum(g,1e-6); l,rr=first_peak(r,g); Wt=W[(18,87)]["W"]
        ok=g>0.05                                  # outside the steric exclusion hole (where -ln g diverges)
        A.plot(r[ok],-Wt*(g[ok]-1-np.log(g[ok])),"-",color="tab:blue",lw=1.3,
               label=r"HNC closure")
        A.plot(r[ok],-Wt*g[ok],"--",color="tab:red",lw=1.3,
               label=r"strong-adhesion limit")
        A.axvspan(r[l],r[rr],color="0.5",alpha=.18)
        A.set_xlim(1.2,8); A.set_xlabel(r"$r$ ("+UM+")"); A.set_ylabel(r"interaction $u(r)$ (aJ)", labelpad=1)
        A.text(r[rr]+0.12, 0.40, "first\nshell", transform=A.get_xaxis_transform(),
               ha="left", va="center", fontsize=PT["annot"], color="0.4")
        A.legend(loc="lower right")
        for (h,i) in KEEP:
            r,_,g=G[("undirected",h,i)]; g=np.maximum(g,1e-6); l,rr=first_peak(r,g); m=slice(l,rr+1)
            rM,gM=r[m],g[m]
            Sh=np.trapezoid(rM**2*(gM-1-np.log(gM)),rM); Sc=np.trapezoid(rM**2*gM,rM)
            gm.append(gM.max()); rt.append(Sh/Sc)
            B.plot(gM.max(), Sh/Sc, mk[h], ms=5, mfc=cmap(norm(i)), mec="k", mew=0.5, zorder=3)
        x=np.linspace(15,70,200); B.plot(x,(x-1-np.log(x))/x,"k-",lw=1.0)
        B.axhline(1,ls=":",color="0.5")
        B.set_xlabel(r"first-peak height $g_\mathrm{max}$"); B.set_ylabel(r"$\nu_\mathrm{HNC}/\nu_\mathrm{coh}$", labelpad=1)
        B.set_ylim(0.4,1.05); B.set_xlim(15,70); B.set_yticks([0.4,0.6,0.8,1.0])
        hs=[Line2D([0],[0],marker="o",ls="none",mfc=cmap(norm(i)),mec="k",mew=0.5,ms=4.5,label=f"IPS {i}\\%") for i in IPS_LIST]
        hs+=[Line2D([0],[0],marker=mk[h],ls="none",mfc="0.85",mec="k",mew=0.5,ms=4.5,label=f"Hct {h}\\%") for h in HCT_LIST]
        B.legend(handles=[Line2D([0],[0],color="k",lw=1.0,label=r"ratio of the two at the contact peak")],
                 loc="lower right")
        # two centred rows: IPS (color) above, hematocrit (marker) below
        fig.legend(handles=hs[:len(IPS_LIST)], loc="lower center", bbox_to_anchor=(0.5,0.058), ncol=len(IPS_LIST),
                   frameon=False, columnspacing=1.4, handletextpad=0.3, borderaxespad=0)
        fig.legend(handles=hs[len(IPS_LIST):], loc="lower center", bbox_to_anchor=(0.5,0.0), ncol=len(HCT_LIST),
                   frameon=False, columnspacing=1.4, handletextpad=0.3, borderaxespad=0)
        return {"a":[A],"b":[B]}, dict(rows=[["a","b"]])

    out=os.path.join(OUT, "figureS1_hnc.pdf")
    fs.build(draw, out, print_width_in=0.92*fs.TEXTWIDTH, height_in=2.8)
    print("wrote",os.path.abspath(out))
    print("ratio mean=%.2f range=[%.2f,%.2f]  g_max=%.0f..%.0f"%(np.mean(rt),min(rt),max(rt),min(gm),max(gm)))

if __name__=="__main__": main()
