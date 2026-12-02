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
"""Chain-versus-network decomposition of the first-shell coordination.

- the directed axial curve integrates to n_axial = 2 (asserted);
- E_chain = 2 W_tw against E_total = n_c W_tw and the simulated onset window;
- shell-area occupancy p = A2/A1 and stack length <N> = 1/(1-p) from the directed curve.
Writes data/coordination_decomposition.csv.
"""
import os, csv, glob, re
from paths import ROOT, DATA, DERIVED, OUT  # noqa: F401
import numpy as np
from grlib import (HERE, DATA, KEEP, EXCLUDE_HCT, EXCLUDE_DIRECTED, PHI_GEL, V_CELL,
                   load_gr, load_wtw, directed_3d, n_shell, first_peak)

A_G, V_C, SIG_RHO = 2000*9.81, 9e-17, 4.0
SIGMA  = (3.0*V_C/(4.0*np.pi))**(1.0/3.0)   # equiv.-sphere RADIUS, 2.78 um (was the diameter)
E_BUOY = A_G*V_C*SIG_RHO*SIGMA*1e18         # aJ, buoyant stabilisation a V sigma_rho sigma
ONSET_LO, ONSET_HI = 16.2, 28.2             # simulated onset window (highest non-banding, lowest banding)

def bandpass_score(p):
    n=len(p); a=p[int(0.30*n):int(0.70*n)]; L=len(a)
    if a.max()<1e-12: return 0.0
    x=np.arange(L); a=a-np.polyval(np.polyfit(x,a,3),x)
    F=np.fft.rfft(a); k=np.arange(len(F)); lam=np.where(k>0,L/np.maximum(k,1),1e9)
    Fb=F.copy(); Fb[~((lam<=40)&(lam>=5))]=0; bp=np.fft.irfft(Fb,L)
    return bp.std()/max(a.std(),1e-9)

def band_scores():
    sc={}
    for f in glob.glob(os.path.join(DATA,"bandmap","Hct*_IPS*.dat")):
        h,i=[int(x) for x in re.findall(r"Hct(\d+)_IPS(\d+)",os.path.basename(f))[0]]
        if h in EXCLUDE_HCT: continue
        sc[(h,i)]=bandpass_score(np.loadtxt(f).ravel())
    return sc

def shell_areas(r, g):
    """areas of the first three shells of the RAW directed curve, above the far-field baseline.
    Shells split at the valleys between prominence-selected peaks (scipy.find_peaks)."""
    from scipy.signal import find_peaks
    base=np.mean(g[r>9.0]); y=g-base
    pk,_=find_peaks(y, prominence=0.25*max(y.max(),1e-9), distance=6)
    pk=[p for p in pk if r[p]<7.0][:3]
    if len(pk)<2: return np.nan,np.nan,np.nan
    l=pk[0]
    while l>0 and y[l-1]<y[l]: l-=1                     # left edge of shell 1
    bnds=[l]+[a+int(np.argmin(y[a:b])) for a,b in zip(pk[:-1],pk[1:])]
    bnds.append(pk[-1]+int(np.argmin(y[pk[-1]:min(pk[-1]+14,len(y))])))
    A=[np.trapezoid(np.clip(y[bnds[t]:bnds[t+1]+1],0,None), r[bnds[t]:bnds[t+1]+1])
       for t in range(len(bnds)-1)]
    A=A+[np.nan]*(3-len(A))
    return A[0],A[1],A[2]

def main():
    G=load_gr(); W=load_wtw(); sc=band_scores()
    rows=[]; A21=[]; A32=[]
    print(f"{'cond':>9} | {'n_axial':>7} {'n_c':>5} {'n_lat':>5} {'f_ax':>5} | "
          f"{'W_tw':>5} {'E_chain':>7} {'E_total':>7} | {'A2/A1':>6} {'band':>5}")
    for (h,i) in sorted(KEEP, key=lambda x:(x[1],x[0])):
        if (h,i) in EXCLUDE_DIRECTED: continue   # unusable directed source file
        rd,g3,(lo,hi)=directed_3d(G,h,i,convention="axial2")
        n_ax=n_shell(rd,g3,lo,hi)                       # must be 2.000
        assert abs(n_ax-2.0)<1e-6, f"axial-2 broken at {(h,i)}: n_ax={n_ax}"
        n_c=W[(h,i)]["n_c"]; w=W[(h,i)]["W"]
        n_lat=n_c-2.0; f_ax=2.0/n_c
        E_chain=2.0*w; E_total=n_c*w
        # occupancy from raw directed shell areas
        rr,graw,_=G[("directed",h,i)]
        A1,A2,A3=shell_areas(rr,graw)
        a21=A2/A1 if A1>0 else np.nan; a32=A3/A2 if A2>0 else np.nan
        if np.isfinite(a21): A21.append(a21)
        if np.isfinite(a32): A32.append(a32)
        p=a21; Nst=1.0/(1.0-p) if (np.isfinite(p) and p<1) else np.nan
        banded=1 if sc.get((h,i),0)>0.15 else 0
        print(f"H{h}/I{i:>3} | {n_ax:7.3f} {n_c:5.2f} {n_lat:5.2f} {f_ax:5.2f} | "
              f"{w:5.2f} {E_chain:7.1f} {E_total:7.1f} | {a21:6.2f} {'YES' if banded else 'no':>5}")
        rows.append(dict(hct=h,ips=i,W_tw_aJ=round(w,3),n_c_total=round(n_c,3),n_axial=2.000,
                         n_lateral=round(n_lat,3),f_axial=round(f_ax,3),A2_over_A1=round(a21,3),
                         occupancy_p=round(p,3),N_stack=round(Nst,3),
                         E_chain_aJ=round(E_chain,1),E_total_aJ=round(E_total,1),
                         band_score=round(sc.get((h,i),0),3),banded_sim=banded))
    A21=np.array(A21)
    print("\n--- aggregate ---")
    print("mean n_c = %.2f ; mean f_axial = %.0f%% ; mean n_lat = %.2f"
          %(np.mean([r['n_c_total'] for r in rows]),100*np.mean([r['f_axial'] for r in rows]),
            np.mean([r['n_lateral'] for r in rows])))
    print("A2/A1 = %.3f +- %.3f ; A3/A2 = %.3f ; occupancy p = %.2f ; <N> = 1/(1-p) = %.2f cells"
          %(A21.mean(),A21.std(),np.mean(A32),A21.mean(),1/(1-A21.mean())))
    inw=sorted({r["ips"] for r in rows if ONSET_LO<=r["E_chain_aJ"]<=ONSET_HI})
    print("E_chain reaches onset window [%.0f,%.0f] at IPS %s"%(ONSET_LO,ONSET_HI,inw))
    out=os.path.join(DATA,"coordination_decomposition.csv")
    with open(out,"w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    print("wrote",out)

if __name__=="__main__": main()
