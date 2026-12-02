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
"""SI Figure S1: pair potential and the Boltzmann relation.

(a) tweezer potential U_tw(r) with the Boltzmann-inverted structure -eps ln g(r)
    rescaled to the same well depth: the shapes agree;
(b) -U_tw(r) against ln g(r) over the outward flank of the first shell;
(c) the fitted eps against the bond depth W_tw;
(d) the structural well depth k_BT ln g_max against W_tw.
Writes figures/figure_3_boltzmann.pdf (and figureS_boltzmann_depth.pdf).
"""
import os, sys, numpy as np
from paths import ROOT, DATA, DERIVED, OUT  # noqa: F401
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.cm as cm
from matplotlib.lines import Line2D
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import figstyle as fs
from grlib import HERE, load_gr, load_wtw, force_shape, first_peak, KEEP, IPS_LIST, HCT_LIST, HCT_LS, KBT_AJ

PT = fs.PT
UM = r"\textmu m"


def epsilons():
    G=load_gr(); W=load_wtw(); rF,sF,r0=force_shape(); out=[]
    for (h,i) in KEEP:
        r,_,g = G[("undirected",h,i)]; g=np.maximum(g,1e-6)
        ip=int(np.argmax(g)); rp=r[ip]; gmax=g[ip]; Wt=W[(h,i)]["W"]
        _,rr=first_peak(r,g); rmax=r[rr]                              # outward edge of the FIRST shell
        u=np.interp(r, rF+(rp-r0), sF*Wt, left=sF[0]*Wt, right=0.0)   # force min registered on the g peak
        m=(r>=rp)&(r<=rmax)&(np.log(g)>0.15)&(u<-1e-4)
        lg=np.log(g[m]); uu=-u[m]
        eps=float(lg@uu/(lg@lg))
        out.append(dict(h=h,i=i,W=Wt,gmax=gmax,eps=eps,r=r,g=g,u=u,m=m,rp=rp))
    return out


def main():
    fs.set_style()
    E=epsilons(); rF,sF,r0=force_shape()
    cmap=cm.viridis; norm=plt.Normalize(20,87); MK={15:"D",18:"o",20:"s",25:"^"}
    Wv=np.array([e["W"] for e in E]); ev=np.array([e["eps"] for e in E])
    s=float(Wv@ev/(Wv@Wv))
    dof=len(Wv)-1; resid=ev-s*Wv; var_s=(float(resid@resid)/dof)/float(Wv@Wv)
    tcrit={6:2.447,7:2.365,8:2.306,9:2.262,10:2.228,11:2.201,12:2.179,13:2.160,14:2.145}.get(dof,1.96)
    rcorr=np.corrcoef(Wv,ev)[0,1]

    def draw(fig):
        gs=fig.add_gridspec(1,3,left=0.06,right=0.995,top=0.97,bottom=0.245,wspace=0.30)
        A=fig.add_subplot(gs[0]); B=fig.add_subplot(gs[1]); C=fig.add_subplot(gs[2])

        # (a) potential shapes
        for e in E:
            col=cmap(norm(e["i"])); ls=HCT_LS[e["h"]]; rr=rF+(e["rp"]-r0)
            A.plot(rr, sF*e["W"], ls, color=col, lw=1.0)
            m=e["m"]; A.plot(e["r"][m], -e["eps"]*np.log(e["g"][m]), "o", mfc="none", mec=col, ms=2.6, mew=0.6)
        A.axhline(0,color="0.7",lw=.6); A.set_xlim(1.7,3.7); A.set_ylim(-11.0,1.2); A.set_yticks([-10,-8,-6,-4,-2,0])
        A.set_xlabel(r"$r$ ("+UM+")"); A.set_ylabel(r"$U(r)$ (aJ)", labelpad=1)
        A.legend(handles=[Line2D([0],[0],color="k",lw=1.0,label=r"tweezer well"),
                          Line2D([0],[0],marker="o",mfc="none",mec="k",ls="none",ms=3.5,mew=0.6,
                                 label=r"Boltzmann inversion of $g(r)$")],
                 loc="lower right", handlelength=1.4)

        # (b) Boltzmann test
        for e in E:
            col=cmap(norm(e["i"])); m=e["m"]; lg=np.log(e["g"][m])
            B.plot(lg, -e["u"][m], "o", mfc="none", mec=col, ms=2.4, mew=0.6)
            x=np.linspace(0,lg.max()*1.05,10); B.plot(x, e["eps"]*x, "-", color=col, lw=0.7)
        x=np.linspace(0,4.4,10); B.plot(x, KBT_AJ*x, "k-", lw=1.4)
        B.set_xlim(0,4.4); B.set_ylim(-0.3,10.8); B.set_yticks([0,2,4,6,8,10])
        B.set_xlabel(r"$\ln g(r)$"); B.set_ylabel(r"$-U(r)$ (aJ)", labelpad=1)
        B.text(4.3, 0.35, r"thermal, $\epsilon=k_BT$", ha="right", va="bottom", fontsize=PT["annot"])

        # (c) eps vs W_tw
        for e in E: C.plot(e["W"], e["eps"], MK[e["h"]], ms=5, mfc=cmap(norm(e["i"])), mec="k", mew=0.5)
        xx=np.linspace(0.0,11,120); yhat=s*xx; half=tcrit*np.sqrt(xx**2*var_s)
        C.fill_between(xx, yhat-half, yhat+half, color="tab:red", alpha=0.16, lw=0, label=r"95\% CI")
        C.plot(xx, yhat, "-", color="tab:red", lw=1.0,
               label="linear fit")
        C.set_ylim(0,3.0); C.set_xlim(0.6,11.4); C.set_xticks([2,4,6,8,10])
        C.set_xlabel(r"bond depth $W_\mathrm{tw}$ (aJ)"); C.set_ylabel(r"fitted $\epsilon$ (aJ)", labelpad=1)
        C.legend(loc="lower right")
        pass   # the fitted ratio and the correlation are quoted in the caption, not in the figure

        hcol=[Line2D([0],[0],color=cmap(norm(i)),lw=1.6,label=f"IPS {i}\\%") for i in IPS_LIST]
        hsty=[Line2D([0],[0],color="0.35",ls=HCT_LS[h],lw=1.0,marker=MK[h],ms=3.5,mfc="0.8",mec="k",mew=0.5,
                     label=f"Hct {h}\\%") for h in HCT_LIST]
        # two centred rows: IPS (color) above, hematocrit (line style / marker) below
        fig.legend(handles=hcol, loc="lower center", ncol=len(hcol), frameon=False,
                   bbox_to_anchor=(0.5,0.052), columnspacing=1.4, handlelength=2.0, borderaxespad=0)
        fig.legend(handles=hsty, loc="lower center", ncol=len(hsty), frameon=False,
                   bbox_to_anchor=(0.5,0.0), columnspacing=1.4, handlelength=2.6, borderaxespad=0)
        return {"a":[A],"b":[B],"c":[C]}, dict(rows=[["a","b","c"]])

    out=os.path.join(OUT, "figure_3_boltzmann.pdf")
    fs.build(draw, out, print_width_in=fs.TEXTWIDTH, height_in=2.75)
    print("wrote",os.path.abspath(out))

    # ---- SI figure: structural depth vs bond depth (moved out of the main figure) ----
    gm=np.array([e["gmax"] for e in E]); Dkt=np.log(gm)

    def draw_d(fig):
        gs=fig.add_gridspec(1,1,left=0.16,right=0.98,top=0.97,bottom=0.16)
        D=fig.add_subplot(gs[0])
        for e,d in zip(E,Dkt): D.plot(e["W"], d, MK[e["h"]], ms=5, mfc=cmap(norm(e["i"])), mec="k", mew=0.5)
        D.axhline(Dkt.mean(), color="tab:red", lw=1.0, label=r"$\ln g_\mathrm{max}\simeq$"+f"{Dkt.mean():.1f}")
        D.set_xlim(0.6,11.4); D.set_ylim(0, Dkt.max()*1.5)
        D.set_xlabel(r"bond depth $W_\mathrm{tw}$ (aJ)"); D.set_ylabel(r"structural depth $\ln g_\mathrm{max}$ ($k_BT$)")
        D.legend(loc="upper right")
        D.text(0.03,0.05,r"$\ln g_\mathrm{max}\simeq3.6$ while $W_\mathrm{tw}$ varies $7\times$",
               transform=D.transAxes, fontsize=PT["annot"])
        return {}, {}
    outd=os.path.join(OUT, "figureS_boltzmann_depth.pdf")
    fs.build(draw_d, outd, print_width_in=fs.COLUMNWIDTH, height_in=2.7)
    print("wrote",outd)
    print("eps = %.3f W_tw ; eps/kBT = %.0f..%.0f ; kBT ln gmax = %.2f kBT (sd %.2f)"%(
        s, ev.min()/KBT_AJ, ev.max()/KBT_AJ, Dkt.mean(), Dkt.std()))

if __name__=="__main__": main()
