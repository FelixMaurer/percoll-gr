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
"""SI Figure S3: directed pair correlation along the stacking axis.

(a) directed g_par(r) with the first three shell areas shaded;
(b) shell-area ratios A2/A1, A3/A2 per condition, giving the axial occupancy p and the
    stack length <N>;
(c) structural depth ln g_max against bond depth (athermal check).
Writes figures/figureS3_axial.pdf.
"""
import os, sys, numpy as np
from paths import ROOT, DATA, DERIVED, OUT  # noqa: F401
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.cm as cm
from matplotlib.lines import Line2D
from scipy.signal import find_peaks
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import figstyle as fs
from grlib import HERE, load_gr, load_wtw, KEEP

PT = fs.PT
UM = r"\textmu m"

def shell_bounds(r, g, nshell=3):
    """Bounds of the first `nshell` coordination shells: the minima flanking each peak.

    Every inner bound is the argmin between two consecutive detected peaks.  The outer
    bound of the last shell uses the same rule against the next detected peak when one
    exists (peaks are kept out to r<9 for this purpose), and falls back to a fixed
    forward window only if no further peak is found.
    """
    base=np.mean(g[r>9.0]); y=g-base
    pk,_=find_peaks(y, prominence=0.25*max(y.max(),1e-9), distance=6)
    pk=[p for p in pk if r[p]<9.0]                 # extra peaks kept for bound-finding only
    if len(pk)<2: return None
    use=pk[:nshell]                                # shells actually integrated
    l=use[0]
    while l>0 and y[l]>0: l-=1                     # inner edge of shell 1 = baseline crossing
                                                   # (walking to the local min instead lands
                                                   #  inside the steric hole, where g=0)
    bnds=[l]
    for t,a in enumerate(use):
        b=pk[t+1] if t+1<len(pk) else min(a+14,len(y)-1)
        bnds.append(a+int(np.argmin(y[a:b+1])))
    A=[_pos_area(r[bnds[t]:bnds[t+1]+1], y[bnds[t]:bnds[t+1]+1]) for t in range(len(bnds)-1)]
    return bnds, use, base, A

def _pos_area(rs, ys):
    """Integral of the positive part of y, with linearly interpolated baseline crossings.

    Clipping the samples to zero first and then applying the trapezoid rule would assign a
    little area to the sub-baseline end of a segment; interpolating the crossing makes the
    number agree exactly with the shaded region drawn in panel (a).
    """
    tot=0.0
    for j in range(len(rs)-1):
        y0,y1=ys[j],ys[j+1]; dr=rs[j+1]-rs[j]
        if   y0>=0 and y1>=0: tot+=0.5*(y0+y1)*dr
        elif y0<0  and y1<0 : continue
        elif y0<0           : f=y1/(y1-y0); tot+=0.5*y1*(f*dr)   # rising through the baseline
        else                : f=y0/(y0-y1); tot+=0.5*y0*(f*dr)   # falling through it
    return tot

def main():
    fs.set_style()
    G=load_gr(); W=load_wtw(); cmap=cm.viridis; norm=plt.Normalize(20,87)
    MK={15:"D",18:"o",20:"s",25:"^"}
    h,i=20,60; r,g,_=G[("directed",h,i)]; bnds,pk,base,areas=shell_bounds(r,g)
    a21=[];a32=[];ips=[]
    for (hh,ii) in sorted(KEEP,key=lambda x:x[1]):
        rr,gg,_=G[("directed",hh,ii)]; sb=shell_bounds(rr,gg)
        if sb and sb[3][0]>0:
            ar=sb[3]; a21.append(ar[1]/ar[0]); ips.append(ii)
            a32.append(ar[2]/ar[1] if len(ar)>=3 and ar[1]>0 else np.nan)
    a21=np.array(a21); a32=np.array(a32); p=float(np.nanmean(a21))
    dep={}
    for (hh,ii) in KEEP:
        rr,_,gg=G[("undirected",hh,ii)]; dep[(hh,ii)]=float(np.log(np.max(gg)))
    dmean=np.mean(list(dep.values())); dmax=max(dep.values())

    def draw(fig):
        gs=fig.add_gridspec(1,3,width_ratios=[1,1,1.12],left=0.055,right=0.94,top=0.97,bottom=0.155,
                            wspace=0.30)
        gc=gs[2].subgridspec(1,2,width_ratios=[1,0.05],wspace=0.07)
        A=fig.add_subplot(gs[0]); B=fig.add_subplot(gs[1]); C=fig.add_subplot(gc[0]); cax=fig.add_subplot(gc[1])

        # (a) one raw directed curve with the three shell areas shaded
        A.plot(r,g,"-",color="0.2",lw=0.9); A.axhline(base,ls=":",color="0.5",lw=0.6)
        # mark the shell partition explicitly: the splits sit at the minima between peaks, which
        # fall in the flat inter-shell floor, so without these the colour changes look arbitrary
        for b in bnds:
            A.axvline(r[b], ymax=0.79, color="0.65", ls=(0,(3,3)), lw=0.5, zorder=0)   # stop below the label
        for t,c in enumerate(["#3b6ea5","#e08a2e","#4f9d69"]):
            m=(np.arange(len(r))>=bnds[t])&(np.arange(len(r))<=bnds[t+1])
            # Shade only above the far-field baseline, matching the integral exactly.
            # interpolate=True is essential: without it the mask steps at whole samples, so the
            # fill starts at the first point above the baseline and visibly clips the steep inner
            # flank of the first peak.
            A.fill_between(r[m], base, g[m], where=g[m]>=base, interpolate=True, color=c,
                           alpha=0.5, label=r"$A_%d$"%(t+1))
        A.set_xlim(1.2,7.5); A.set_ylim(0, g[list(pk)].max()*1.18)
        A.set_xlabel(r"$r$ ("+UM+")"); A.set_ylabel(r"raw $g_\parallel(r)$", labelpad=1)
        A.legend(loc="center right", bbox_to_anchor=(1.0,0.50), handlelength=1.2)
        A.text(0.97,0.97,f"Hct {h}\\%, IPS {i}\\%\n"+r"$A_2/A_1=%.2f$"%(areas[1]/areas[0]),
               transform=A.transAxes,ha="right",va="top",fontsize=PT["annot"])

        # (b) shell-area ratios per condition
        B.scatter(ips,a21,c="#3b6ea5",marker="o",s=12,label=r"$A_2/A_1$")
        B.scatter(ips,a32,c="#e08a2e",marker="s",s=12,label=r"$A_3/A_2$")
        B.axhline(np.nanmean(a21),color="#3b6ea5",ls="--",lw=0.7)
        B.set_ylim(0,1.2); B.set_xlabel(r"IPS (\%)"); B.set_ylabel("shell-area ratio", labelpad=1)
        B.set_yticks([0,0.2,0.4,0.6,0.8,1.0,1.2]); B.set_xticks([40,60,80])
        B.legend(loc="upper right", handletextpad=0.2)
        B.text(0.04,0.05,r"$p\approx%.2f$,  $\langle N\rangle\approx%.1f$ cells"%(p,1/(1-p)),
               transform=B.transAxes,fontsize=PT["annot"],color="0.2")

        # (c) structural depth ln g_max vs bond depth (athermal check)
        for (hh,ii) in KEEP:
            C.plot(W[(hh,ii)]["W"], dep[(hh,ii)], MK[hh], ms=4.5, mfc=cmap(norm(ii)), mec="k", mew=0.5)
        C.axhline(dmean, color="tab:red", lw=1.0)
        C.set_xlim(0.6,11.4); C.set_ylim(0, dmax*1.45); C.set_yticks([0,1,2,3,4,5]); C.set_xticks([2,4,6,8,10])
        C.set_xlabel(r"bond depth $W_\mathrm{tw}$ (aJ)"); C.set_ylabel(r"$\ln g_\mathrm{max}$ ($k_BT$)", labelpad=1)
        C.text(0.04,0.96,r"$\ln g_\mathrm{max}\simeq%.1f$"%dmean+r", $W_\mathrm{tw}$ varies $7\times$",
               transform=C.transAxes,va="top",fontsize=PT["annot"],color="0.2")
        # this panel is the only one keyed by both IPS (colour) and hematocrit (marker shape), and
        # it is read on its own page -- give it a self-contained key rather than relying on Fig. 3
        C.legend(handles=[Line2D([0],[0],marker=MK[hh],color="none",mfc="0.75",mec="k",mew=0.5,ms=4.5,
                                 label=f"Hct {hh}\\%") for hh in sorted(MK)],
                 loc="lower right", ncol=2, columnspacing=0.8, handletextpad=0.2)
        sm=cm.ScalarMappable(cmap=cmap,norm=norm); sm.set_array([])
        cb=fig.colorbar(sm,cax=cax,ticks=[20,40,60,80]); cb.set_label(r"IPS (\%)", labelpad=2)
        return {"a":[A],"b":[B],"c":[C,cax]}, dict(rows=[["a","b","c"]])

    out=os.path.join(OUT, "figureS3_axial.pdf")
    fs.build(draw, out, print_width_in=fs.TEXTWIDTH, height_in=2.35)
    print("wrote",os.path.abspath(out))
    # values quoted in the SI text -- check these against the manuscript after rebuilding
    print("A2/A1 mean=%.3f sd=%.3f (n=%d)"%(np.nanmean(a21),np.nanstd(a21),len(a21)))
    print("A3/A2 mean=%.3f sd=%.3f"%(np.nanmean(a32),np.nanstd(a32)))
    print("p=%.3f  <N>=1/(1-p)=%.2f  2p=%.2f"%(p,1/(1-p),2*p))
    print("panel (a) H%d/I%d shell bounds r="%(h,i),[round(float(r[b]),2) for b in bnds],
          " areas=",[round(float(x),3) for x in areas])

if __name__=="__main__": main()
