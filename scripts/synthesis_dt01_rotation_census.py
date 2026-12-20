import numpy as np, collections, warnings
warnings.filterwarnings("ignore")
from qiskit import transpile
from htensor import Z2Lattice, stateprep, wavepacket, synthesis, trotter, backends
from pygridsynth import gridsynth_gates
M0,G2,ETA=0.7,1.1,1.3
def census(c):
    t = transpile(c, basis_gates=backends._AER_BASIS, optimization_level=1)
    angs=[float(i.operation.params[0]) for i in t.data if i.operation.name in synthesis._ROT]
    nc=[a for a in angs if min(a%(np.pi/2), np.pi/2-a%(np.pi/2))>1e-12]
    return len(angs), nc
TH = stateprep.optimize_vacuum(Z2Lattice(6, pbc=True), M0, G2, ETA, n_layers=2, restarts=2)["thetas"]
z = np.load("data/wp10reg_params_k0.00_L3.npz", allow_pickle=True)
params = wavepacket.params_from_vector(z["vec"], list(z["offsets"]), int(z["L"]))
res={}
for NS,C,T in ((50,24,6.0),(8,3,8.0)):
    lat = Z2Lattice(NS, pbc=True)
    prep = stateprep.vacuum_ansatz(lat, TH); prep.compose(wavepacket.block_circuit(lat, C, params), inplace=True)
    ntot_p, nc_p = census(prep)
    ev = trotter.trotter_circuit(lat, M0, G2, ETA, T, int(round(T/0.1)))
    ntot_e, nc_e = census(ev)
    print(f"NS={NS}: prep nonClifford {len(nc_p)} (total {ntot_p}); evolution to t={T}: nonClifford {len(nc_e)} (total {ntot_e}); sum {len(nc_p)+len(nc_e)}")
    cnt=collections.Counter(np.round(np.abs(nc_e),4)); print("   evolution angles:",dict(cnt))
    N=len(nc_p)+len(nc_e); eps_naive=0.01/N
    print(f"   naive eps for 1%: {eps_naive:.2e}; 3log2(1/eps) = {3*np.log2(1/eps_naive):.1f}")
    if NS==50:
        allc=collections.Counter(np.round(nc_p+nc_e,10))
        for eps in (1e-2,1e-3,eps_naive):
            tot=0; err=0
            for a,n in allc.items():
                s=str(gridsynth_gates(theta=float(a),epsilon=eps)); tot+=n*s.count("T")
                if eps>1e-4:
                    V=synthesis.gridsynth_unitary(float(a),eps); rz=np.diag([np.exp(-0.5j*a),np.exp(0.5j*a)]); err+=n*synthesis._phase_dist(V,rz)
            print(f"   eps {eps:.2e}: total T {tot}, mean T/rot {tot/N:.1f}, sum of realized op errors {err:.1f}")
        for eps in (1e-2,1e-3):
            for a in sorted(cnt):
                V=synthesis.gridsynth_unitary(float(a),eps); Vs=V/np.sqrt(np.linalg.det(V))
                phi=2*np.arccos(np.clip(abs(np.real(np.trace(Vs))/2),-1,1))
                print(f"     eps {eps:g} angle {a}: effective angle {phi:.5f} ({100*(phi/a-1):+.1f}%)")
