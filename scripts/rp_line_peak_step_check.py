"""Does the time window or the evolution step move the vacuum meson-line peak?
(referee item R1-19, Dec 2026; small exact check in the gauge-fixed basis)

At N_s = NS the vacuum correlator <J0(x,t) J0(0)> is sampled as in production
(t = 0 ... 6, step 0.5, completed to t < 0, sigma_t = 2, no spatial window) and
the peak of W00_vac(q0, q1) at each allowed momentum is compared with the exact
band energy, for exact evolution and for a second-order split at step 0.1.
The split here is diagonal/hopping (two parts); the production circuit splits
the hopping further into even and odd bonds, so this gives the size and sign
of the step error, not its exact value.

  PYTHONPATH=. .venv/bin/python scripts/rp_line_peak_step_check.py NS OUT.json
"""
import json, os
import numpy as np, sys
if os.path.exists(sys.argv[2]):
    sys.exit('refusing to overwrite ' + sys.argv[2])
res = {}
from htensor import Z2Lattice, analysis
from htensor import gf_engine as gf
NS=int(sys.argv[1]); M0,G2,ETA=0.7,1.1,1.3
lat=Z2Lattice(NS,pbc=True); sp=gf.GFSpace(lat); Hop=gf.GFHamiltonian(sp,M0,G2,ETA)
dim=sp.dim; eye=np.eye(dim,dtype=complex)
Hd=np.stack([Hop.apply(eye[:,j]) for j in range(dim)],axis=1)
EV,V=np.linalg.eigh(Hd)
C0=2*(NS//4); stag=(-1.0)**np.arange(NS); J0=0.5*(stag[:,None]-sp.zs.astype(float))
x=analysis.ring_fold((np.arange(NS)-C0)/2,lat.nx)
th=np.load('data/w00_vac_ns50.npz')['thetas'] if 'thetas' in np.load('data/w00_vac_ns50.npz') else None
vac=V[:,0]
states={'exact':vac}
if th is not None: states['prepared']=gf.gf_vacuum_state(sp,th)
# Trotter step operator (second order, dt): build from pieces by dense expm
import scipy.linalg as sl
def dense(m0,g2,eta):
    H=gf.GFHamiltonian(sp,m0,g2,eta); return np.stack([H.apply(eye[:,j]) for j in range(dim)],axis=1)
Hdg=dense(M0,G2,0.0)
Hhop=dense(0,0,ETA)
def strang(dt):
    Ud=sl.expm(-1j*Hdg*dt/2); Uh=sl.expm(-1j*Hhop*dt); return Ud@Uh@Ud
def corr(st,ts,U=None):
    one=np.vdot(st,J0[C0]*st)
    out=np.empty((len(ts),NS),complex)
    if U is None:
        a=V.conj().T@st; b=V.conj().T@(J0[C0]*st)
        for i,t in enumerate(ts):
            ph=np.exp(-1j*EV*t); bra=V@(ph*a); ket=V@(ph*b)
            out[i]=J0@(bra.conj()*ket)-(J0@(bra.conj()*bra))*one
    else:
        bra=st.copy(); ket=J0[C0]*st; n=int(round((ts[1]-ts[0])/U[1]))
        for i,t in enumerate(ts):
            out[i]=J0@(bra.conj()*ket)-(J0@(bra.conj()*bra))*one
            for _ in range(n): bra=U[0]@bra; ket=U[0]@ket
    return out
qs=2*np.pi*np.arange(1,lat.nx//2+1)/lat.nx
band=gf.gf_band(sp,M0,G2,ETA)
Eb={round(abs(float(np.angle(np.exp(1j*k)))),6):e for k,e in zip(band['k'],band['energy'])}
q0=np.arange(2.0,4.0,0.0005)
ts=np.arange(0,6.01,0.5)
for name,st in states.items():
  for ev,U in (('exact',None),('strang0.1',(strang(0.1),0.1))):
    c=corr(st,ts,U)
    tf,cf=analysis.complete_time(analysis.CorrelatorGrid(ts,x,c))
    pk=[q0[np.argmax(analysis.windowed_ft(tf,x,cf,q0,np.array([q]),2.0,1e6).real[:,0])] for q in qs]
    res[f"{name}_vacuum/{ev}_evolution"] = [dict(q1=float(q), peak=float(p), E=float(Eb[round(q,6)])) for q,p in zip(qs,pk)]
    print(NS,name,ev,[f"q={q:.3f} peak {p:.4f} E {Eb[round(q,6)]:.4f} diff {p-Eb[round(q,6)]:+.4f}" for q,p in zip(qs,pk)])
json.dump(dict(ns=NS, results=res), open(sys.argv[2], 'w'), indent=1)
