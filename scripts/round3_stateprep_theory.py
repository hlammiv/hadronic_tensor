"""Round 3, state-preparation theory (items TD-3, TF-1, TD-5, TD-4, TF-3, 19).

  OMP_NUM_THREADS=4 PYTHONPATH=. .venv/bin/python scripts/round3_stateprep_theory.py [stage ...]

Stages (default: all), each merged into data/round3_stateprep_theory.json:
  trans      TD-3: T2 invariance of the two-layer vacuum ansatz.  Operator
             identities T2 h T2^dag = h on the full qubit space (N_s = 6, 8)
             and state test T2|Omega(theta)> = |Omega(theta)> with the
             manuscript's operator (eq:physical-translation) on the full
             statevector at N_s = 6, 8, 10, random angles; gauge-fixed
             engine at N_s = 12..20.  Also the symmetries the ansatz does
             NOT have (one-staggered-site shift times C, reflections).
  lightcone  TF-1: energy density of the ansatz at random angles versus
             N_s; the volume from which it is exactly N_s independent.
  optim      TF-1: independent re-optimization at N_s = 6, 8, 10, 12 with
             many starts (small-angle and uniform on the torus), analytic
             gradients, all minima kept.
  table      TD-5 / item 19: per-volume calibration table, N_s = 6..20,
             production angles and re-optimized angles.
  zfactor    TD-4: eigenstate decomposition of the vacuum two-current
             correlator in the ansatz state, N_s = 6, 8, 10, 12.
  packet     TF-3: the same decomposition for the wavepacket correlator,
             N_s = 10, 12 (transferred production block).
  zlarge     TD-4: W^00 vacuum correlator, ansatz against exact vacuum, by
             Krylov evolution in the gauge-fixed sector up to N_s = 20.
  bracket    TD-5: two-sided bracket dE^2/<(H-E0)^2> <= 1-F <= dE/Delta
             (post-processing of the table stage).
  drift      TF-1: the production minimum and the global minimum followed
             by Newton iteration at N_s = 6..16; angle differences.
  dephase    TD-4 / TF-3: source-time averaging of the connected correlator
             (vacuum N_s = 8, 10, 12; packets N_s = 10) and the energy
             distribution of the leaked weight.

Only new files are written.  Nothing under htensor/, data/ or scripts/ that
existed before is modified.
"""

import json
import os
import sys
import time

import numpy as np
import scipy.linalg as sla
import scipy.optimize
import scipy.sparse as sp
import scipy.sparse.linalg as spla

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from htensor import Z2Lattice, stateprep
from htensor import hamiltonian as ham
from htensor import currents as cur
from htensor import exact
from htensor import gf_engine as gfe
from htensor.trotter import seam_sign

M0, G2, ETA = 0.7, 1.1, 1.3
OUT = os.environ.get("R3_OUT", "data/round3_stateprep_theory.json")
NPZ = os.environ.get("R3_NPZ", "data/round3_stateprep_theory.npz")
t0 = time.time()
TH_PROD = np.load("data/vac_prod.npz", allow_pickle=True)["thetas"].astype(float)


def log(m):
    print(f"[{time.time() - t0:7.1f}s] {m}", flush=True)


def load_out():
    return json.load(open(OUT)) if os.path.exists(OUT) else {}


def _jd(o):
    if isinstance(o, complex) or isinstance(o, np.complexfloating):
        return [float(o.real), float(o.imag)]
    return float(o)


def save_out(res):
    json.dump(res, open(OUT, "w"), indent=1, default=_jd)


# ====================================================================
# helpers: full-space translation, gauge-fixed dense operators
# ====================================================================
def paper_T2(psi, ns):
    """eq:physical-translation on a full 2 N_s-qubit statevector (qiskit
    little-endian: bit q of the index is qubit q; site n = qubit 2n, link
    (n, n+1) = qubit 2n+1).  C_2 moves qubit q to q+4 (mod 2 N_s); for
    N_s = 0 mod 4 it is followed by -prod_{n=2}^{N_s-1} Z_n."""
    n = 2 * ns
    idx = np.arange(1 << n, dtype=np.int64)
    rot = ((idx << 4) | (idx >> (n - 4))) & ((1 << n) - 1)
    out = np.empty_like(psi)
    out[rot] = psi                       # C_2
    if ns % 4 == 0:
        par = np.zeros(1 << n, dtype=np.int64)
        for s in range(2, ns):
            par ^= (idx >> (2 * s)) & 1
        out = -(1 - 2 * par) * out
    return out


def cyc_only(psi, ns, shift_qubits):
    n = 2 * ns
    idx = np.arange(1 << n, dtype=np.int64)
    rot = ((idx << shift_qubits) | (idx >> (n - shift_qubits))) & ((1 << n) - 1)
    out = np.empty_like(psi)
    out[rot] = psi
    return out


def op_matrix(space, op):
    """Sparse matrix of a gauge-invariant, Q-conserving SparsePauliOp in the
    gauge-fixed sector (same convention as GFSpace.apply)."""
    rows, cols, vals = [], [], []
    j = np.arange(space.dim)
    for (zmask, hflip), phase in space._grouped(op).items():
        if zmask == 0 and hflip == 0:
            col = j
        else:
            col = space._target(zmask, hflip)
        m = (col >= 0) & (np.abs(phase) > 0)
        rows.append(col[m]); cols.append(j[m]); vals.append(phase[m])
    M = sp.coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                      shape=(space.dim, space.dim)).tocsr()
    return M


def gen_matrices(space):
    """Dense real matrices of the four generators (unit coupling) in the
    gauge-fixed sector: h_e, h_o (hop, seam sign included via bond_pairs),
    and the diagonals of h_m, h_g."""
    dim, ns = space.dim, space.ns
    he = np.zeros((dim, dim)); ho = np.zeros((dim, dim))
    for b in range(ns):
        I, J, sh, _ = space.bond_pairs(b)
        tgt = he if b % 2 == 0 else ho
        tgt[I, J] += 0.5 * sh
        tgt[J, I] += 0.5 * sh
    dm = -0.5 * space.stag_z.astype(float)
    dg = 0.5 * space.e_sum.astype(float)
    return he, ho, dm, dg


class DenseAnsatz:
    """Two-(or L-)layer ansatz in the gauge-fixed sector: energy and analytic
    gradient (adjoint sweep).  Hop layers use the engine's pair-rotation
    kernels; H and the generators are sparse; the dense H is diagonalized
    on demand (N_s <= 12)."""

    def __init__(self, ns):
        self.ns = ns
        self.space = gfe.GFSpace(Z2Lattice(ns, pbc=True))
        dim = self.space.dim
        rows = {0: ([], [], []), 1: ([], [], [])}
        for b in range(ns):
            I, J, sh, _ = self.space.bond_pairs(b)
            r = rows[b % 2]
            r[0].extend([I, J]); r[1].extend([J, I]); r[2].extend([0.5 * sh, 0.5 * sh])
        self.he = sp.coo_matrix((np.concatenate(rows[0][2]), (np.concatenate(rows[0][0]),
                                 np.concatenate(rows[0][1]))), shape=(dim, dim)).tocsr()
        self.ho = sp.coo_matrix((np.concatenate(rows[1][2]), (np.concatenate(rows[1][0]),
                                 np.concatenate(rows[1][1]))), shape=(dim, dim)).tocsr()
        self.dm = -0.5 * self.space.stag_z.astype(float)
        self.dg = 0.5 * self.space.e_sum.astype(float)
        self.H = (ETA * (self.he + self.ho) + sp.diags(M0 * self.dm + G2 * self.dg)).tocsr()
        self.ref = self.space.product_state("+")
        self._eig = None

    def eig(self):
        if self._eig is None:
            self._eig = np.linalg.eigh(self.H.toarray())
        return self._eig

    def _hop(self, psi, parity, th):
        for b in range(parity, self.ns, 2):
            self.space.rotate_bond(psi, "hop", b, th)

    def state(self, th):
        th = np.asarray(th, float).reshape(-1, 4)
        psi = self.ref.copy()
        for te, to, tm, tg in th:
            self._hop(psi, 0, te)
            self._hop(psi, 1, to)
            psi *= np.exp(-1j * (tm * self.dm + tg * self.dg))
        return psi

    def energy(self, th):
        psi = self.state(th)
        return float(np.real(np.vdot(psi, self.H @ psi)))

    def energy_grad(self, th):
        """E and dE/dtheta: with |psi_j> the state after factor j and
        |lam_j> = (U_n..U_{j+1})^dag H |psi>, dE/dth_j = 2 Im <lam_j|h_j|psi_j>."""
        th = np.asarray(th, float).reshape(-1, 4)
        psi = self.state(th)
        lam = self.H @ psi
        E = float(np.real(np.vdot(psi, lam)))
        g = np.zeros_like(th)
        for l in range(len(th) - 1, -1, -1):
            te, to, tm, tg = th[l]
            g[l, 3] = 2 * np.imag(np.vdot(lam, self.dg * psi))
            g[l, 2] = 2 * np.imag(np.vdot(lam, self.dm * psi))
            ph = np.exp(1j * (tm * self.dm + tg * self.dg))
            psi = ph * psi; lam = ph * lam
            g[l, 1] = 2 * np.imag(np.vdot(lam, self.ho @ psi))
            self._hop(psi, 1, -to); self._hop(lam, 1, -to)
            g[l, 0] = 2 * np.imag(np.vdot(lam, self.he @ psi))
            self._hop(psi, 0, -te); self._hop(lam, 0, -te)
        return E, g.ravel()


def canon(th):
    """Reduce angles modulo the exact periods of the ansatz in the Q = 0
    physical sector (global phases dropped): 2 pi for theta_e, theta_o,
    theta_g and pi for theta_m; representative in (-period/2, period/2]."""
    th = np.asarray(th, float).reshape(-1, 4).copy()
    per = np.array([2 * np.pi, 2 * np.pi, np.pi, 2 * np.pi])
    th = th - per * np.round(th / per)
    return th.ravel()


# ====================================================================
# stage: trans (TD-3)
# ====================================================================
def stage_trans(res):
    out = {"operator_identities": {}, "state_tests": {}, "gf_tests": {}, "broken": {}}
    rng = np.random.default_rng(20261001)

    # (i) operator identities on the full qubit space, N_s = 6, 8
    for ns in (6, 8):
        lat = Z2Lattice(ns, pbc=True)
        n = 2 * ns
        dimf = 1 << n
        # T2 as a sparse signed permutation
        idx = np.arange(dimf, dtype=np.int64)
        rot = ((idx << 4) | (idx >> (n - 4))) & (dimf - 1)
        sgn = np.ones(dimf)
        if ns % 4 == 0:
            par = np.zeros(dimf, dtype=np.int64)
            for s in range(2, ns):
                par ^= (rot >> (2 * s)) & 1      # Z string acts after C_2
            sgn = -(1.0 - 2.0 * par)
        T = sp.coo_matrix((sgn, (rot, idx)), shape=(dimf, dimf)).tocsr()
        C = sp.coo_matrix((np.ones(dimf), (rot, idx)), shape=(dimf, dimf)).tocsr()
        gens = {
            "h_g": exact.to_sparse(ham.gauge_term(lat, 1.0)),
            "h_m": exact.to_sparse(ham.mass_term(lat, 1.0)),
        }
        # the circuit's hop generators: bulk three-qubit term on every bond,
        # seam bond with the c-number sign (trotter._hop_layer), NOT the
        # Jordan-Wigner string form
        from htensor.pauli import pauli_sum
        for parity, name in ((0, "h_e"), (1, "h_o")):
            terms = []
            for b in lat.bonds:
                if b % 2 != parity:
                    continue
                s = seam_sign(lat) if lat.is_seam(b) else 1
                qa, qb, ql = lat.site_qubit(b), lat.site_qubit(b + 1), lat.link_qubit(b)
                terms.append(({qa: "X", qb: "X", ql: "Z"}, s / 4))
                terms.append(({qa: "Y", qb: "Y", ql: "Z"}, s / 4))
            gens[name] = exact.to_sparse(pauli_sum(n, terms))
        row = {}
        for name, h in gens.items():
            d = T @ h @ T.conj().T - h
            dC = C @ h @ C.conj().T - h
            row[name] = dict(norm_T2_h_T2dag_minus_h=float(abs(d).max()) if d.nnz else 0.0,
                             norm_C2_h_C2dag_minus_h=float(abs(dC).max()) if dC.nnz else 0.0)
        # reference state
        ref = np.asarray(stateprep.ansatz_state(lat, np.zeros(8)))
        row["reference"] = dict(T2_eigen_residual=float(np.abs(T @ ref - ref).max()),
                                C2_residual=float(np.abs(C @ ref - ref).max()),
                                overlap_T2=complex(np.vdot(ref, T @ ref)).real)
        row["T2_unitary"] = float(abs(T @ T.conj().T - sp.identity(dimf)).max())
        out["operator_identities"][ns] = row
        log(f"ns={ns}: operator identities " + ", ".join(
            f"{k}: T2 {v['norm_T2_h_T2dag_minus_h']:.1e} (C2 alone {v['norm_C2_h_C2dag_minus_h']:.1e})"
            for k, v in row.items() if k.startswith("h_")) +
            f"; ref T2 residual {row['reference']['T2_eigen_residual']:.1e}")

    # (ii) state tests, the manuscript's T2 on the full statevector
    for ns in (6, 8, 10):
        lat = Z2Lattice(ns, pbc=True)
        rows = []
        sets = [("production", TH_PROD)]
        for i in range(6):
            sets.append((f"random2L_{i}", rng.uniform(-np.pi, np.pi, 8)))
        sets.append(("random3L", rng.uniform(-np.pi, np.pi, 12)))
        sets.append(("random1L", rng.uniform(-np.pi, np.pi, 4)))
        if ns == 10:
            sets = sets[:4] + sets[-2:]
        for name, th in sets:
            psi = np.asarray(stateprep.ansatz_state(lat, th))
            tpsi = paper_T2(psi, ns)
            ov = complex(np.vdot(psi, tpsi))
            r = float(np.linalg.norm(tpsi - psi))
            c2 = cyc_only(psi, ns, 4)
            r_c2 = float(np.linalg.norm(c2 - psi))
            s1 = cyc_only(psi, ns, 2)            # one-staggered-site cyclic shift
            rows.append(dict(name=name, thetas=list(map(float, th)), norm_T2psi_minus_psi=r,
                             overlap_re=ov.real, overlap_im=ov.imag,
                             norm_C2psi_minus_psi=r_c2,
                             abs_overlap_one_site_shift=float(abs(np.vdot(psi, s1)))))
            log(f"ns={ns} {name}: ||T2 psi - psi|| = {r:.2e}, <psi|T2|psi> = {ov.real:.15f}"
                f"{ov.imag:+.1e}i; bare C2: {r_c2:.2e}")
        out["state_tests"][ns] = rows

    # (iii) gauge-fixed engine, N_s = 12..20, production and random angles
    for ns in (12, 14, 16, 18, 20):
        sp_ = gfe.GFSpace(Z2Lattice(ns, pbc=True))
        rows = []
        for name, th in [("production", TH_PROD), ("random2L", rng.uniform(-np.pi, np.pi, 8))]:
            psi = gfe.gf_vacuum_state(sp_, th, "+")
            r = float(np.linalg.norm(sp_.translate(psi) - psi))
            rows.append(dict(name=name, thetas=list(map(float, th)), norm_T2psi_minus_psi=r))
            log(f"ns={ns} gf {name}: ||T2 psi - psi|| = {r:.2e}")
        out["gf_tests"][ns] = rows
        del sp_

    # (iv) symmetries the ansatz does not have: resolve the leaked weight of
    # the production state by T2 momentum and by H-eigenstate at N_s = 12
    for ns in (8, 12):
        A = DenseAnsatz(ns)
        w, V = A.eig()
        psi = A.state(TH_PROD)
        c = V.T @ psi
        p = np.abs(c) ** 2
        t, phi = A.space.translation()
        # T2 eigenvalue of each non-degenerate eigenvector
        k_of = []
        order = np.argsort(-p)[:12]
        rows = []
        for i in order:
            v = V[:, i]
            tv = np.empty_like(v); tv[t] = phi * v
            rows.append(dict(level=int(i), gap=float(w[i] - w[0]), weight=float(p[i]),
                             T2_expect=float(np.vdot(v, tv).real)))
        out["broken"][ns] = dict(top_components=rows,
                                 link_sigma_x=list(map(float, A.space.efield_profile(psi))),
                                 link_sigma_x_exact=list(map(float, A.space.efield_profile(V[:, 0]))))
        log(f"ns={ns}: largest eigen-components of the production state: " +
            "; ".join(f"gap {r['gap']:.4f} w {r['weight']:.2e} T2 {r['T2_expect']:+.3f}" for r in rows[:8]))
        ex = out["broken"][ns]["link_sigma_x"]
        log(f"ns={ns}: <sigma^x> even links {ex[0]:.7f}, odd links {ex[1]:.7f} (exact "
            f"{out['broken'][ns]['link_sigma_x_exact'][0]:.7f})")
    res["trans"] = out


# ====================================================================
# stage: lightcone (TF-1)
# ====================================================================
def stage_lightcone(res):
    rng = np.random.default_rng(7)
    sets = [("production", TH_PROD)] + [(f"random_{i}", rng.uniform(-np.pi, np.pi, 8)) for i in range(6)]
    sets += [(f"random3L_{i}", rng.uniform(-np.pi, np.pi, 12)) for i in range(2)]
    sets += [(f"random1L_{i}", rng.uniform(-np.pi, np.pi, 4)) for i in range(2)]
    vols = (4, 6, 8, 10, 12, 14, 16, 18)
    dens = {name: {} for name, _ in sets}
    parts = {name: {} for name, _ in sets}
    for ns in vols:
        sp_ = gfe.GFSpace(Z2Lattice(ns, pbc=True))
        H = gfe.GFHamiltonian(sp_, M0, G2, ETA)
        for name, th in sets:
            psi = gfe.gf_vacuum_state(sp_, th, "+")
            e, _ = H.energy_stats(psi)
            dens[name][ns] = e / ns
            # separate pieces: electric, mass, hop per site
            p = np.abs(psi) ** 2
            el = float((G2 / 2) * (sp_.e_sum.astype(float) @ p)) / ns
            ms = float(-(M0 / 2) * (sp_.stag_z.astype(float) @ p)) / ns
            parts[name][ns] = dict(electric=el, mass=ms, hop=e / ns - el - ms)
        del sp_, H
    out = {"sets": {name: list(map(float, th)) for name, th in sets}, "density": dens,
           "parts": parts, "diff_from_ns18": {}}
    for name, _ in sets:
        d = {ns: dens[name][ns] - dens[name][18] for ns in vols}
        out["diff_from_ns18"][name] = d
        log(f"{name}: e_N - e_18: " + " ".join(f"{ns}:{d[ns]:+.1e}" for ns in vols))
    for name in ("random_0", "random3L_0", "random1L_0"):
        for key in ("electric", "mass", "hop"):
            log(f"   {name} {key}: " + " ".join(
                f"{ns}:{parts[name][ns][key] - parts[name][18][key]:+.1e}" for ns in vols))
    res["lightcone"] = out


# ====================================================================
# stage: optim (TF-1)
# ====================================================================
def stage_optim(res, vols=(6, 8, 10, 12)):
    n_starts = {6: (300, 1500), 8: (300, 1500), 10: (300, 1500), 12: (200, 800)}
    out = res.get("optim", {})
    for ns in vols:
        A = DenseAnsatz(ns)
        w, V = A.eig()
        e0 = float(w[0]); v0 = V[:, 0]
        fg = A.energy_grad
        rng = np.random.default_rng(1000 + ns)
        n_small, n_unif = n_starts[ns]
        starts = [("production_start_seed7_%d" % i, s) for i, s in enumerate(
            [0.15 * np.random.default_rng(7).standard_normal(8)])]
        starts += [("small", 0.15 * rng.standard_normal(8)) for _ in range(n_small)]
        starts += [("uniform", rng.uniform(-np.pi, np.pi, 8)) for _ in range(n_unif)]
        rows = []
        tt = time.time()
        for kind, s in starts:
            r = scipy.optimize.minimize(fg, s, jac=True, method="BFGS",
                                        options={"gtol": 1e-9, "maxiter": 2000})
            psi = A.state(r.x)
            F = float(abs(np.vdot(v0, psi)) ** 2)
            rows.append((kind, float(r.fun), F, r.x.copy(), float(np.abs(r.jac).max()), int(r.nit)))
        log(f"ns={ns}: {len(rows)} starts optimized in {time.time() - tt:.0f}s")
        E = np.array([r[1] for r in rows]); Fs = np.array([r[2] for r in rows])
        kinds = np.array([r[0] for r in rows])
        # distinct converged energies
        conv = np.array([r[4] < 1e-6 for r in rows])
        levels = []
        for e in np.sort(np.unique(np.round(E[conv], 7))):
            m = conv & (np.abs(E - e) < 2e-7)
            if not m.any():
                continue
            levels.append(dict(energy=float(E[m].min()), deficit_per_site=float((E[m].min() - e0) / ns),
                               count=int(m.sum()),
                               count_small=int((m & (kinds != "uniform")).sum()),
                               count_uniform=int((m & (kinds == "uniform")).sum()),
                               fidelity_min=float(Fs[m].min()), fidelity_max=float(Fs[m].max())))
        # merge duplicates created by rounding
        merged = []
        for lv in levels:
            if merged and abs(lv["energy"] - merged[-1]["energy"]) < 2e-7:
                continue
            merged.append(lv)
        levels = merged
        ibest = int(np.argmin(E))
        # polish the best and the continuation of the production angles
        def polish(x):
            r = scipy.optimize.minimize(fg, x, jac=True, method="BFGS",
                                        options={"gtol": 1e-12, "maxiter": 5000})
            r2 = scipy.optimize.minimize(fg, r.x, jac=True, method="L-BFGS-B",
                                         options={"ftol": 1e-16, "gtol": 1e-13, "maxiter": 5000})
            x = r2.x if r2.fun <= r.fun else r.x
            e, g = fg(x)
            return x, e, float(np.abs(g).max())
        xb, eb, gb = polish(rows[ibest][3])
        xp, ep, gp = polish(TH_PROD)
        e_prod = A.energy(TH_PROD)
        Fb = float(abs(np.vdot(v0, A.state(xb))) ** 2)
        Fp = float(abs(np.vdot(v0, A.state(xp))) ** 2)
        Fprod = float(abs(np.vdot(v0, A.state(TH_PROD))) ** 2)
        # Hessian at the continued production minimum (central differences of
        # the analytic gradient)
        hstep = 1e-5
        Hs = np.zeros((8, 8))
        for i in range(8):
            d = np.zeros(8); d[i] = hstep
            Hs[:, i] = (fg(xp + d)[1] - fg(xp - d)[1]) / (2 * hstep)
        Hs = 0.5 * (Hs + Hs.T)
        hev = np.linalg.eigvalsh(Hs)
        gap1 = float(w[1] - w[0])
        row = dict(ns=ns, dim=int(A.space.dim), E0=e0, n_small=n_small + 1, n_uniform=n_unif,
                   n_converged=int(conv.sum()), levels=levels,
                   global_best=dict(energy=eb, deficit_per_site=(eb - e0) / ns, fidelity=Fb,
                                    thetas=list(map(float, xb)), thetas_canon=list(map(float, canon(xb))),
                                    grad_inf=gb, from_kind=str(kinds[ibest])),
                   production_continued=dict(energy=ep, deficit_per_site=(ep - e0) / ns, fidelity=Fp,
                                             thetas=list(map(float, xp)), grad_inf=gp,
                                             dtheta_from_production=list(map(float, xp - TH_PROD)),
                                             hessian_eigenvalues=list(map(float, hev))),
                   production_angles=dict(energy=e_prod, deficit_per_site=(e_prod - e0) / ns,
                                          fidelity=Fprod, thetas=list(map(float, TH_PROD))),
                   frac_small_reaching_best=float(np.mean(np.abs(E[kinds != "uniform"] - E.min()) < 1e-6)),
                   frac_uniform_reaching_best=float(np.mean(np.abs(E[kinds == "uniform"] - E.min()) < 1e-6)),
                   all_energies=list(map(float, E)), all_fidelities=list(map(float, Fs)),
                   all_kinds=list(map(str, kinds)))
        out[str(ns)] = row
        log(f"ns={ns}: E0 {e0:.10f}; best of all starts {eb:.10f} (deficit/site {(eb - e0) / ns:.4e}, "
            f"F {Fb:.8f}, |g| {gb:.1e}); production continued {ep:.10f} (deficit/site "
            f"{(ep - e0) / ns:.4e}, F {Fp:.8f}); production angles as stored {e_prod:.10f} "
            f"(deficit/site {(e_prod - e0) / ns:.4e}, F {Fprod:.8f})")
        log(f"   distinct minima (energy, deficit/site, count small/uniform, F range):")
        for lv in levels[:12]:
            log(f"     {lv['energy']:.8f}  {lv['deficit_per_site']:.4e}  {lv['count_small']:4d}/{lv['count_uniform']:4d}"
                f"  F {lv['fidelity_min']:.6f}..{lv['fidelity_max']:.6f}")
        log(f"   production continued thetas {np.round(xp, 6)}; Hessian eigenvalues {np.round(hev, 5)}")
        log(f"   best thetas (canonical) {np.round(canon(xb), 6)}")
        res["optim"] = out
        save_out(res)
    res["optim"] = out



# ====================================================================
# stage: table (TD-5, item 19)
# ====================================================================
def k0_sector(space, H):
    """(H_k=0 csr real, to_sector) with to_sector(psi) the coordinates of a
    T2-invariant gf vector in the orthonormal k = 0 Bloch basis."""
    Hk, R, idx = gfe._sector_hamiltonian(space, H, 0.0)
    assert abs(Hk.imag).max() < 1e-12
    _, _, _, ell, _ = space.orbits()
    scale = np.sqrt(ell[R].astype(float))
    return Hk.real.tocsr(), (lambda psi: psi[R] * scale)


def stage_table(res):
    opt = res.get("optim", {})
    th8 = np.array(opt["8"]["global_best"]["thetas"]) if "8" in opt else None
    thp8 = np.array(opt["8"]["production_continued"]["thetas"]) if "8" in opt else None
    rows = {}
    for ns in (6, 8, 10, 12, 14, 16, 18, 20):
        tt = time.time()
        sp_ = gfe.GFSpace(Z2Lattice(ns, pbc=True))
        H = gfe.GFHamiltonian(sp_, M0, G2, ETA)
        Hk, tosec = k0_sector(sp_, H)
        nk = Hk.shape[0]
        nlev = 8
        if nk <= 3000:
            w, v = np.linalg.eigh(Hk.toarray())
        else:
            w, v = spla.eigsh(Hk, k=nlev, which="SA", tol=1e-13, ncv=60)
            o = np.argsort(w); w, v = w[o], v[:, o]
        e0 = float(w[0])
        gaps = w[:nlev] - e0
        row = dict(ns=ns, dim=int(sp_.dim), dim_k0=int(nk), E0=e0,
                   gaps_k0=list(map(float, gaps)))
        fn = f"data/deep_levels_ns{ns}.npz"
        if os.path.exists(fn):
            z = np.load(fn)
            row["E0_deep_levels"] = float(z["energies"][0])
            row["first_gap_all_momenta"] = float(z["gaps"][1])
        for label, th in (("production", TH_PROD), ("best_ns8", th8), ("production_continued_ns8", thp8)):
            if th is None:
                continue
            psi = gfe.gf_vacuum_state(sp_, th, "+")
            e, sig = H.energy_stats(psi)
            c = v.T @ tosec(psi)
            nrm = float(np.vdot(tosec(psi), tosec(psi)).real)
            p = np.abs(c) ** 2
            F = float(p[0])
            dE = e - e0
            # spectral first moment check on what was resolved
            d = dict(E_ansatz=e, sigma_E=sig, sector_norm=nrm, deficit=dE, deficit_per_site=dE / ns,
                     fidelity=F, infidelity=1 - F, infidelity_per_site=(1 - F) / ns,
                     minus_lnF_per_site=-np.log(F) / ns,
                     weights_lowest=list(map(float, p[:nlev])),
                     gap_eff=dE / (1 - F))
            for name, gap in (("M", gaps[1]), ("Mprime", gaps[2]), ("Mstar_plus", gaps[3]), ("2M", 2 * gaps[1])):
                d[f"bound_{name}"] = dE / gap
                d[f"saturation_{name}"] = (1 - F) / (dE / gap)
            # variance bound (1-F) <= sigma^2 / (gap - dE)^2
            d["bound_variance_M"] = sig ** 2 / (gaps[1] - dE) ** 2
            # refined bound using the measured weights below M*: dE >= sum_low p_n gap_n + (1-F-p_low) gap_3
            plow = float(p[1] + p[2])
            d["bound_refined_Mstar"] = (dE - p[1] * gaps[1] - p[2] * gaps[2]) / gaps[3] + plow
            row[label] = d
        rows[str(ns)] = row
        pr = row["production"]
        log(f"ns={ns}: <H> {pr['E_ansatz']:.10f} E0 {e0:.10f} dE {pr['deficit']:.6e} | gaps k=0 "
            f"{np.round(gaps[:5], 5)} | bound(M) {pr['bound_M']:.3e} 1-F {pr['infidelity']:.4e} sat "
            f"{pr['saturation_M']:.3f} | bound(M*) {pr['bound_Mstar_plus']:.3e} sat {pr['saturation_Mstar_plus']:.3f} "
            f"| gap_eff {pr['gap_eff']:.3f} | w(M) {pr['weights_lowest'][1]:.2e} w(M') {pr['weights_lowest'][2]:.2e} "
            f"w(M*+) {pr['weights_lowest'][3]:.2e} w(M*-) {pr['weights_lowest'][4]:.2e} [{time.time() - tt:.1f}s]")
        if "best_ns8" in row:
            b = row["best_ns8"]
            log(f"        best(ns=8) angles: dE/site {b['deficit_per_site']:.5e} 1-F {b['infidelity']:.4e} "
                f"(per site {b['infidelity_per_site']:.4e}) gap_eff {b['gap_eff']:.3f} "
                f"w(M) {b['weights_lowest'][1]:.2e} w(M') {b['weights_lowest'][2]:.2e}")
        del sp_, H, Hk, v
    out = dict(rows=rows)
    # N_s = 50: the ansatz energy density is exactly volume independent for
    # N_s >= 8 (stage lightcone); E0 density from N_s = 20
    r20 = rows["20"]
    e_dens_ans = r20["production"]["E_ansatz"] / 20
    e_dens_0 = r20["E0"] / 20
    f_inf = r20["production"]["minus_lnF_per_site"]
    gM, gMp, gMs = r20["gaps_k0"][1], r20["gaps_k0"][2], r20["gaps_k0"][3]
    dE50 = 50 * (e_dens_ans - e_dens_0)
    out["ns50"] = dict(E_ansatz_exact=50 * e_dens_ans, E0_extrap=50 * e_dens_0, deficit=dE50,
                       gap_M=gM, gap_Mprime=gMp, gap_Mstar_plus=gMs,
                       bound_M=dE50 / gM, bound_Mprime=dE50 / gMp, bound_Mstar_plus=dE50 / gMs,
                       bound_2M=dE50 / (2 * gM),
                       infidelity_extrap=1 - np.exp(-50 * f_inf), minus_lnF_per_site=f_inf,
                       recorded_mps_H50=-52.22543793403846,
                       recorded_minus_exact=-52.22543793403846 - 50 * e_dens_ans)
    o = out["ns50"]
    log(f"ns=50: <H> = 50 e_ansatz = {o['E_ansatz_exact']:.10f} (recorded MPS {o['recorded_mps_H50']:.10f}), "
        f"E0 = {o['E0_extrap']:.10f}, dE = {dE50:.6e}; bound(M={gM:.4f}) {o['bound_M']:.4e}, "
        f"bound(M'={gMp:.4f}) {o['bound_Mprime']:.4e}, bound(M*={gMs:.4f}) {o['bound_Mstar_plus']:.4e}; "
        f"extrapolated 1-F = {o['infidelity_extrap']:.4e} (-lnF/site {f_inf:.6e})")
    res["table"] = out


# ====================================================================
# stage: zfactor (TD-4)
# ====================================================================
def _windowed(G, tgrid, omegas, sigma_t):
    """2 Re sum_t' dt w(t) e^{i w t} G(t), half weight at t = 0 (the
    manuscript's one-sided estimator with a Gaussian window)."""
    dt = tgrid[1] - tgrid[0]
    wt = np.exp(-tgrid ** 2 / (2 * sigma_t ** 2)) * dt
    wt[0] *= 0.5
    ker = np.exp(1j * np.outer(omegas, tgrid)) * wt      # (nw, nt)
    return 2 * np.real(ker @ G)


def correlator_decomposition(E, Jst, Jc, c, tgrid):
    """C^{xy}(n, t) = <bra_x| e^{iHt} J_n e^{-iHt} J_c |ket_y>, x, y in
    {0: vacuum component c_0 |0>, 1: the rest}, all in the eigenbasis.
    Returns array (2, 2, n_ops, n_t)."""
    parts = [np.zeros_like(c), c.copy()]
    parts[0][0] = c[0]; parts[1][0] = 0.0
    out = np.zeros((2, 2, Jst.shape[0], len(tgrid)), dtype=complex)
    for y in range(2):
        u = Jc @ parts[y]
        for it, t in enumerate(tgrid):
            ph = np.exp(-1j * E * t)
            Y = Jst @ (ph * u)                         # (n_ops, dim)
            for x in range(2):
                out[x, y, :, it] = Y @ np.conj(parts[x] * ph)
    return out


def stage_zfactor(res, vols=(6, 8, 10, 12), thetas=None, key="zfactor"):
    thetas = TH_PROD if thetas is None else thetas
    tgrid = np.arange(0.0, 6.0 + 1e-9, 0.5)
    omegas = np.linspace(0.0, 12.0, 481)
    out = {}
    npz = {}
    for ns in vols:
        tt = time.time()
        A = DenseAnsatz(ns)
        w, V = A.eig()
        E = w - w[0]
        dim = A.space.dim
        lat = A.space.lat
        psi = A.state(thetas)
        c = V.T @ psi
        c = c * np.exp(-1j * np.angle(c[0]))             # c_0 real positive
        F = float(abs(c[0]) ** 2)
        e0v = np.zeros(dim, dtype=complex); e0v[0] = 1.0
        # T2 label of low levels for the R_n table
        z = np.load(f"data/deep_levels_ns{ns}.npz") if os.path.exists(f"data/deep_levels_ns{ns}.npz") else None
        t2, phi = A.space.translation()
        def t2_expect(vv):
            tv = np.empty_like(vv); tv[t2] = phi * vv
            return float(np.vdot(vv, tv).real)
        k0_levels = [i for i in range(min(dim, 60)) if abs(t2_expect(V[:, i]) - 1) < 1e-6][:5]
        labels = dict(zip(["vac", "M(0)", "Mprime(0)", "Mstar+", "Mstar-"], k0_levels))
        row = dict(ns=ns, fidelity=F, infidelity=1 - F, labels={k: dict(level=int(i), gap=float(E[i]),
                   weight=float(abs(c[i]) ** 2)) for k, i in labels.items()}, channels={})
        chans = {}
        # J^0(n): diagonal in the gf basis
        zs = A.space.zs.astype(float)
        J0 = np.stack([V.T @ ((((-1.0) ** n - zs[n]) / 2)[:, None] * V) for n in range(ns)])
        chans["00"] = J0.astype(complex)
        J1 = np.stack([V.T @ (op_matrix(A.space, cur.bond_current(lat, b, ETA)) @ V) for b in range(ns)])
        chans["11"] = J1
        for mu, Jst in chans.items():
            for cins in (0, 1):
                Jc = Jst[cins]
                dec = correlator_decomposition(E, Jst, Jc, c, tgrid)      # ansatz, 4 pieces
                C_th = dec.sum(axis=(0, 1))
                ex = correlator_decomposition(E, Jst, Jc, e0v, tgrid)
                C_0 = ex[0, 0]
                # one-point functions and connected correlators
                one_th = np.array([[np.vdot(c * np.exp(-1j * E * t), Jst[n] @ (c * np.exp(-1j * E * t)))
                                    for t in tgrid] for n in range(ns)])
                one_0 = np.array([Jst[n][0, 0] for n in range(ns)])
                Cc_th = C_th - one_th * one_th[cins, 0]
                Cc_0 = C_0 - (one_0 * one_0[cins])[:, None]
                scale = np.abs(Cc_0).max()
                d_time = float(np.abs(Cc_th - Cc_0).max() / scale)
                d_time_rms = float(np.linalg.norm(Cc_th - Cc_0) / np.linalg.norm(Cc_0))
                # momentum space
                n_arr = np.arange(ns)
                js = [j for j in range(1, ns) if j != ns // 2]
                mom = {}
                for j in range(1, ns):
                    ph = np.exp(-2j * np.pi * j * (n_arr - cins) / ns)
                    G0 = ph @ Cc_0                       # (nt,)
                    Gth = ph @ Cc_th
                    W0 = _windowed(G0, tgrid, omegas, 2.0)
                    Wth = _windowed(Gth, tgrid, omegas, 2.0)
                    ipk = int(np.argmax(np.abs(W0)))
                    m = dict(q_over_pi=4.0 * j / ns, S0=float(G0[0].real), S0_imag=float(G0[0].imag),
                             dS_rel=float(((Gth[0] - G0[0]) / G0[0]).real) if abs(G0[0]) > 1e-12 else None,
                             dG_rel_max_t=float(np.abs(Gth - G0).max() / np.abs(G0).max()),
                             dW_rel_max=float(np.abs(Wth - W0).max() / np.abs(W0).max()),
                             W_peak_omega=float(omegas[ipk]),
                             dW_rel_at_peak=float((Wth[ipk] - W0[ipk]) / W0[ipk]))
                    if j != ns // 2:
                        T = np.einsum("xynt,n->xyt", dec, ph)        # (2,2,nt)
                        g0 = ph @ C_0
                        m.update(term00_minus_exact_rel_t0=float(((T[0, 0, 0] - g0[0]) / g0[0]).real),
                                 ket_cross_rel_t0=complex(T[0, 1, 0] / g0[0]),
                                 bra_cross_rel_t0=complex(T[1, 0, 0] / g0[0]),
                                 excexc_rel_t0=complex(T[1, 1, 0] / g0[0]),
                                 cross_rel_max_t=float(np.abs(T[0, 1] + T[1, 0]).max() / np.abs(g0).max()),
                                 excexc_rel_max_t=float(np.abs(T[1, 1]).max() / np.abs(g0).max()),
                                 excexc_minus_disc_rel_max_t=float(
                                     np.abs(T[1, 1] - (1 - F) * g0).max() / np.abs(g0).max()))
                        # line weights
                        Aj = np.tensordot(ph, Jst, axes=(0, 0))       # (dim, dim)
                        a0 = Aj[0, :]
                        Zf = a0 * Jc[:, 0]
                        Zket = np.conj(c[0]) * a0 * (Jc @ c)
                        # group the dominant line by degenerate energy
                        f_star = int(np.argmax(np.abs(Zf)))
                        grp = np.abs(E - E[f_star]) < 1e-7
                        Zs, Zks = Zf[grp].sum(), Zket[grp].sum()
                        tot = np.abs(Zf).sum()
                        Wspur = np.conj(c)[:, None] * Aj * (Jc[:, 0] * c[0])[None, :]
                        Wspur[0, :] = 0
                        isp = np.unravel_index(np.argmax(np.abs(Wspur)), Wspur.shape)
                        m.update(line_energy=float(E[f_star]), line_weight=complex(Zs),
                                 line_fraction=float(np.abs(Zs) / tot),
                                 line_weight_shift_rel=complex(Zks / Zs - 1),
                                 line_weight_shift_minus_Fterm=complex(Zks / Zs - F),
                                 spurious_abs_sum_rel=float(np.abs(Wspur).sum() / tot),
                                 spurious_largest=dict(rel=float(np.abs(Wspur[isp]) / tot),
                                                       omega=float(E[isp[1]] - E[isp[0]]),
                                                       E_a=float(E[isp[0]]), E_f=float(E[isp[1]])))
                        # R_n ratios at equal time
                        AJ0 = Aj @ Jc                                  # (dim, dim) operator A_j J_c
                        den = F * AJ0[0, 0]
                        Rk = np.conj(c[0]) * c * AJ0[0, :] / den
                        Rb = np.conj(c) * c[0] * AJ0[:, 0] / den
                        Rk[0] = Rb[0] = 0
                        m.update(R_sum=complex((Rk + Rb).sum()),
                                 R_labeled={k: complex(Rk[i] + Rb[i]) for k, i in labels.items() if k != "vac"},
                                 R_abs_sum=float(np.abs(Rk + Rb).sum()))
                    mom[str(j)] = m
                key_c = f"{mu}_c{cins}"
                jj = [str(j) for j in js]
                row["channels"][key_c] = dict(
                    d_time_max_rel=d_time, d_time_rms_rel=d_time_rms, scale_conn=float(scale),
                    one_point_exact=[float(x.real) for x in one_0[:2]],
                    one_point_ansatz_t0=[float(x.real) for x in one_th[:2, 0]],
                    one_point_drift_max=float(np.abs(one_th - one_th[:, :1]).max()),
                    dS_rel_max=float(max(abs(mom[j]["dS_rel"]) for j in jj)),
                    dW_rel_max=float(max(mom[j]["dW_rel_max"] for j in jj)),
                    line_shift_max=float(max(abs(mom[j]["line_weight_shift_rel"]) for j in jj)),
                    cross_rel_t0_max=float(max(abs(mom[j]["ket_cross_rel_t0"] + mom[j]["bra_cross_rel_t0"]) for j in jj)),
                    spurious_abs_sum_rel_max=float(max(mom[j]["spurious_abs_sum_rel"] for j in jj)),
                    momenta=mom)
                npz[f"ns{ns}_{key_c}_Cconn_exact"] = Cc_0
                npz[f"ns{ns}_{key_c}_Cconn_ansatz"] = Cc_th
                ch = row["channels"][key_c]
                log(f"ns={ns} W^{mu} c={cins}: 1-F {1 - F:.3e} | time domain max|dC|/max|C| {d_time:.3e} "
                    f"(rms {d_time_rms:.3e}) | max_q |dS/S| {ch['dS_rel_max']:.3e} | max_q,w |dW|/max|W| "
                    f"{ch['dW_rel_max']:.3e} | line-weight shift max {ch['line_shift_max']:.3e} | cross(t=0) max "
                    f"{ch['cross_rel_t0_max']:.3e} | spurious abs-sum {ch['spurious_abs_sum_rel_max']:.3e}")
        out[str(ns)] = row
        log(f"ns={ns} done [{time.time() - tt:.1f}s]; labels " +
            ", ".join(f"{k}: gap {v['gap']:.4f} w {v['weight']:.2e}" for k, v in row["labels"].items()))
        del A, V, J0, J1, chans
    res[key] = out
    np.savez_compressed(NPZ if key == "zfactor" else NPZ.replace(".npz", f"_{key}.npz"),
                        tgrid=tgrid, **npz)



# ====================================================================
# stage: zlarge (TD-4, volume stability beyond full diagonalization)
# ====================================================================
def stage_zlarge(res, vols=None):
    """W^00 vacuum correlator in the ansatz state against the exact vacuum
    by Krylov time evolution in the gauge-fixed sector (no eigenbasis), so
    the comparison of TD-4 extends to N_s = 20.  J^0 is diagonal there."""
    if vols is None:
        vols = tuple(int(x) for x in os.environ.get("R3_ZLARGE", "8,12,14,16,18,20").split(","))
    tgrid = np.arange(0.0, 6.0 + 1e-9, 0.5)
    omegas = np.linspace(0.0, 12.0, 961)
    out = res.get("zlarge", {})
    for ns in vols:
        tt = time.time()
        A = DenseAnsatz(ns)
        sp_ = A.space
        w, v = spla.eigsh(A.H, k=1, which="SA", tol=1e-13, v0=np.real(sp_.product_state("+")) + 1e-3)
        e0 = float(w[0]); v0 = v[:, 0].astype(complex)
        psi = A.state(TH_PROD)
        ov = np.vdot(v0, psi)
        F = float(abs(ov) ** 2)
        Hs = (A.H - e0 * sp.identity(sp_.dim)).tocsr().astype(complex)
        zs = sp_.zs
        d = [(((-1.0) ** n) - zs[n].astype(float)) / 2 for n in range(ns)]
        row = dict(ns=ns, fidelity=F, infidelity=1 - F, insertions={})
        for cins in (0,):
            def evolve_all(state, stationary):
                phi = d[cins] * state
                bra = state.copy()
                C = np.zeros((ns, len(tgrid)), dtype=complex)
                one = np.zeros((ns, len(tgrid)))
                for it, t in enumerate(tgrid):
                    if it > 0:
                        phi = spla.expm_multiply(-1j * 0.5 * Hs, phi)
                        if not stationary:
                            bra = spla.expm_multiply(-1j * 0.5 * Hs, bra)
                    wgt = np.conj(bra) * phi
                    pb = np.abs(bra) ** 2
                    for n in range(ns):
                        C[n, it] = d[n] @ wgt
                        one[n, it] = d[n] @ pb
                return C, one
            C0, one0 = evolve_all(v0, True)
            Ct, onet = evolve_all(psi, False)
            Cc0 = C0 - one0 * one0[cins, 0]
            Cct = Ct - onet * onet[cins, 0]
            scale = np.abs(Cc0).max()
            d_time = float(np.abs(Cct - Cc0).max() / scale)
            d_rms = float(np.linalg.norm(Cct - Cc0) / np.linalg.norm(Cc0))
            n_arr = np.arange(ns)
            mom = {}
            for j in range(1, ns // 2 + 1):
                ph = np.exp(-2j * np.pi * j * (n_arr - cins) / ns)
                G0, Gt = ph @ Cc0, ph @ Cct
                W0 = _windowed(G0, tgrid, omegas, 2.0)
                Wt = _windowed(Gt, tgrid, omegas, 2.0)
                def peak(W):
                    i = int(np.argmax(W))
                    if 0 < i < len(W) - 1:
                        a, b, c_ = W[i - 1], W[i], W[i + 1]
                        return float(omegas[i] + 0.5 * (a - c_) / (a - 2 * b + c_) * (omegas[1] - omegas[0]))
                    return float(omegas[i])
                ipk = int(np.argmax(W0))
                mom[str(j)] = dict(q_over_pi=4.0 * j / ns, S_exact=float(G0[0].real), S_ansatz=float(Gt[0].real),
                                   dS_rel=float((Gt[0].real - G0[0].real) / G0[0].real),
                                   dG_rel_max_t=float(np.abs(Gt - G0).max() / np.abs(G0).max()),
                                   dW_rel_max=float(np.abs(Wt - W0).max() / np.abs(W0).max()),
                                   dW_rel_at_peak=float((Wt[ipk] - W0[ipk]) / W0[ipk]),
                                   peak_exact=peak(W0), peak_ansatz=peak(Wt),
                                   peak_shift=peak(Wt) - peak(W0))
            row["insertions"][str(cins)] = dict(d_time_max_rel=d_time, d_time_rms_rel=d_rms,
                                                scale_conn=float(scale),
                                                rho_exact=float(one0[0, 0]), rho_ansatz=float(onet[0, 0]),
                                                one_point_drift_max=float(np.abs(onet - onet[:, :1]).max()),
                                                momenta=mom)
            log(f"ns={ns} c={cins}: 1-F {1 - F:.3e} | max|dC|/max|C| {d_time:.3e} (rms {d_rms:.3e}) | "
                f"rho exact {one0[0, 0]:.7f} ansatz {onet[0, 0]:.7f} | dS/S(q): " +
                " ".join(f"{m['q_over_pi']:.3f}pi:{m['dS_rel']:+.2e}" for m in mom.values()))
            log("      dW max rel: " + " ".join(f"{m['q_over_pi']:.3f}pi:{m['dW_rel_max']:.2e}" for m in mom.values()))
            log("      peak shift: " + " ".join(f"{m['q_over_pi']:.3f}pi:{m['peak_shift']:+.1e}" for m in mom.values()))
        out[str(ns)] = row
        res["zlarge"] = out
        save_out(res)
        log(f"ns={ns} done [{time.time() - tt:.1f}s]")
        del A, Hs
    res["zlarge"] = out


# ====================================================================
# stage: packet (TF-3)
# ====================================================================
def _conn(E, Jst, Jc_idx, c, tgrid):
    """Connected two-point function <J_n(t) J_c(0)> - <J_n(t)><J_c(0)> and the
    raw two-point function, in a state with eigenbasis coefficients c."""
    Jc = Jst[Jc_idx]
    u = Jc @ c
    C = np.zeros((Jst.shape[0], len(tgrid)), dtype=complex)
    one = np.zeros((Jst.shape[0], len(tgrid)), dtype=complex)
    for it, t in enumerate(tgrid):
        ph = np.exp(-1j * E * t)
        ct = c * ph
        C[:, it] = (Jst @ (ph * u)) @ np.conj(ct)
        one[:, it] = (Jst @ ct) @ np.conj(ct)
    return C - one * one[Jc_idx, 0], C


def stage_packet(res, vols=(10, 12)):
    tgrid = np.arange(0.0, 6.0 + 1e-9, 0.5)
    omegas = np.linspace(0.0, 8.0, 321)
    files = {"rest": "data/wp10reg_params_k0.00_L3.npz", "boosted": "data/wp10reg_params_k1.26_L3.npz"}
    out = {}
    for ns in vols:
        A = DenseAnsatz(ns)
        sp_ = A.space
        w, V = A.eig()
        E = w - w[0]
        band = gfe.gf_band(sp_, M0, G2, ETA)
        for i, mult in enumerate(band["multiplets"]):       # QR inside degenerate multiplets
            if len(mult) > 1:
                q, _ = np.linalg.qr(np.array(mult).T)
                band["multiplets"][i] = [np.ascontiguousarray(q[:, j]) for j in range(q.shape[1])]
                band["states"][i] = band["multiplets"][i][0]
        members = [s_ for _, s_ in gfe._band_states(band)]
        Pb = np.array(members)                               # (n_band, dim) orthonormal rows
        vac_th = A.state(TH_PROD)
        vac_ex = band["vacuum"]
        zs = sp_.zs.astype(float)
        J0 = np.stack([V.T @ ((((-1.0) ** n - zs[n]) / 2)[:, None] * V) for n in range(ns)]).astype(complex)
        nx = ns // 2
        x0, center = nx // 2, 2 * (nx // 2)
        to_e = lambda v_: V.T @ v_
        G_vac_ex, _ = _conn(E, J0, center, to_e(vac_ex), tgrid)
        G_vac_th, _ = _conn(E, J0, center, to_e(vac_th), tgrid)
        row = {}
        for name, fn in files.items():
            z = np.load(fn, allow_pickle=True)
            vec, offsets, L = np.asarray(z["vec"]), [int(o) for o in z["offsets"]], int(z["L"])
            K, sig = float(z["k0"]), float(z["sigma"])
            mix = gfe.gf_optimize_interpolator(sp_, band, k0=K, sigma_x=sig, x0=x0)
            tgt, frac = gfe.gf_packet_target(sp_, band, K, sig, x0, mix["mix"], clean=False)
            eng = gfe.GFEngine(sp_, center, L, offsets=offsets)
            prep = eng.state(vac_th, vec)                    # production: block on the ansatz vacuum
            prep_exvac = eng.state(vac_ex.astype(complex), vec)   # block on the exact vacuum
            F = float(abs(np.vdot(tgt, prep)) ** 2)
            amps = Pb.conj() @ prep
            p_band = float(np.sum(np.abs(amps) ** 2))
            p_vac = float(abs(np.vdot(vac_ex, prep)) ** 2)
            inband = amps @ Pb
            inband = inband / np.linalg.norm(inband)
            F_inband_tgt = float(abs(np.vdot(tgt, inband)) ** 2)
            chi = prep - np.sqrt(p_band) * inband * np.exp(1j * 0)   # out-of-band remainder
            chi = prep - (Pb.conj() @ prep) @ Pb
            # correlators
            states = dict(target=tgt, prepared=prep, inband=inband, prepared_exact_vacuum=prep_exvac)
            Gc, Craw = {}, {}
            for k_, v_ in states.items():
                cc, craw = _conn(E, J0, center, to_e(v_), tgrid)
                Gc[k_] = cc - (G_vac_th if k_ == "prepared" else G_vac_ex)
                Craw[k_] = craw
            def cmp(a, b, mask=None):
                x, y = Gc[a], Gc[b]
                if mask is not None:
                    x, y = x[:, mask], y[:, mask]
                return dict(max_rel=float(np.abs(x - y).max() / np.abs(y).max()),
                            rms_rel=float(np.linalg.norm(x - y) / np.linalg.norm(y)),
                            best_scale=complex(np.vdot(y, x) / np.vdot(y, y)),
                            rms_rel_after_scale=float(np.linalg.norm(x - np.vdot(y, x) / np.vdot(y, y) * y)
                                                      / np.linalg.norm(y)))
            short = tgrid <= 2.0 + 1e-9
            d = dict(file=fn, L=L, K=K, sigma_x=sig, F=F, p_band=p_band, p_vac=p_vac,
                     p_out=1 - p_band, F_inband_vs_target=F_inband_tgt,
                     band_fraction_interpolator=float(frac) ** 2,
                     signal_max=float(np.abs(Gc["target"]).max()),
                     prepared_vs_target=cmp("prepared", "target"),
                     prepared_vs_target_t_le_2=cmp("prepared", "target", short),
                     prepared_vs_inband=cmp("prepared", "inband"),
                     inband_vs_target=cmp("inband", "target"),
                     prepared_ansatzvac_vs_exactvac=cmp("prepared", "prepared_exact_vacuum"),
                     raw_two_point_max_abs_dev=float(np.abs(Craw["prepared"] - Craw["target"]).max()),
                     raw_two_point_bound=2 * np.sqrt(1 - F),
                     raw_two_point_bound_out_of_band=2 * np.sqrt(1 - p_band),
                     raw_two_point_max_abs_dev_vs_inband=float(np.abs(Craw["prepared"] - Craw["inband"]).max()))
            # frequency space, staggered momentum q = 2 pi (the ridge) and q = pi
            n_arr = np.arange(ns)
            wrel = {}
            for j in range(1, ns):
                ph = np.exp(-2j * np.pi * j * (n_arr - center) / ns)
                Wt = _windowed(ph @ Gc["target"], tgrid, omegas, 2.0)
                Wp = _windowed(ph @ Gc["prepared"], tgrid, omegas, 2.0)
                Wi = _windowed(ph @ Gc["inband"], tgrid, omegas, 2.0)
                wrel[str(j)] = dict(q_over_pi=4.0 * j / ns, W_target_max=float(np.abs(Wt).max()),
                                    dW_prepared_vs_target=float(np.abs(Wp - Wt).max()),
                                    dW_prepared_vs_inband=float(np.abs(Wp - Wi).max()))
            wmax = max(v_["W_target_max"] for v_ in wrel.values())
            d["W_max_all_q"] = wmax
            d["dW_prepared_vs_target_rel_all_q"] = max(v_["dW_prepared_vs_target"] for v_ in wrel.values()) / wmax
            d["dW_prepared_vs_inband_rel_all_q"] = max(v_["dW_prepared_vs_inband"] for v_ in wrel.values()) / wmax
            d["W_by_q"] = wrel
            row[name] = d
            log(f"ns={ns} {name}: F {F:.5f} p_band {p_band:.5f} p_vac {p_vac:.1e} F(inband,target) {F_inband_tgt:.5f} | "
                f"G prepared vs target: max {d['prepared_vs_target']['max_rel']:.3e} rms {d['prepared_vs_target']['rms_rel']:.3e} "
                f"(t<=2: max {d['prepared_vs_target_t_le_2']['max_rel']:.3e}) best scale "
                f"{d['prepared_vs_target']['best_scale'].real:.4f} rms after {d['prepared_vs_target']['rms_rel_after_scale']:.3e} | "
                f"vs in-band part: max {d['prepared_vs_inband']['max_rel']:.3e} rms {d['prepared_vs_inband']['rms_rel']:.3e} | "
                f"in-band vs target rms {d['inband_vs_target']['rms_rel']:.3e} | ansatz-vacuum effect rms "
                f"{d['prepared_ansatzvac_vs_exactvac']['rms_rel']:.3e} | raw 2pt max dev "
                f"{d['raw_two_point_max_abs_dev']:.3e} vs bound {d['raw_two_point_bound']:.3e} | "
                f"dW/Wmax {d['dW_prepared_vs_target_rel_all_q']:.3e} (vs in-band {d['dW_prepared_vs_inband_rel_all_q']:.3e})")
        out[str(ns)] = row
        del A, V, J0
    res["packet"] = out

# ====================================================================
# stage: bracket (TD-5): two-sided bracket on 1 - F from <H> and <H^2>
# ====================================================================
def stage_bracket(res):
    """With eps_n = E_n - E_0 >= Delta on the support of the state,
        dE^2 / <(H - E_0)^2>  <=  1 - F  <=  dE / Delta,
    the left side by Cauchy-Schwarz on dE = sum_n p_n eps_n.  Uses the
    table stage's <H>, sigma_E; sigma_E^2 / N_s is extrapolated to N_s = 50
    from its (volume-independent) value at N_s = 20."""
    rows = res["table"]["rows"]
    out = {}
    for ns, r in rows.items():
        for label in ("production", "best_ns8"):
            d = r[label]
            dE, sig = d["deficit"], d["sigma_E"]
            lo = dE ** 2 / (sig ** 2 + dE ** 2)
            d["lower_bound_moments"] = lo
            d["variance_per_site"] = sig ** 2 / int(ns)
        d = r["production"]
        out[ns] = dict(lower=d["lower_bound_moments"], actual=d["infidelity"], upper_M=d["bound_M"],
                       variance_per_site=d["variance_per_site"],
                       lower_over_actual=d["lower_bound_moments"] / d["infidelity"])
        log(f"ns={ns}: {d['lower_bound_moments']:.4e} <= 1-F = {d['infidelity']:.4e} <= {d['bound_M']:.4e}"
            f"   sigma^2/N_s = {d['variance_per_site']:.9e}  lower/actual {out[ns]['lower_over_actual']:.4f}")
    o = res["table"]["ns50"]
    v = rows["20"]["production"]["variance_per_site"]
    dE = o["deficit"]
    o["variance_extrap"] = 50 * v
    o["lower_bound_moments"] = dE ** 2 / (50 * v + dE ** 2)
    log(f"ns=50: sigma^2 = {50 * v:.6e} (50 x N_s=20 density); {o['lower_bound_moments']:.4e} <= 1-F <= "
        f"{o['bound_M']:.4e}; extrapolated 1-F {o['infidelity_extrap']:.4e}")
    res["bracket"] = out


# ====================================================================
# stage: dephase (TD-4 / TF-3): source-time averaging
# ====================================================================
def _conn_avg(E, Jst, Jc_idx, c, tgrid, tau, dt0=0.2):
    """Connected correlator averaged over the source time t0 with a
    normalized Gaussian of width tau: the state is evolved for t0 before the
    first current is inserted, the connected correlator is formed at each
    t0, and the results are averaged.  Coherences between eigenstates m, n
    are suppressed by exp(-(E_m - E_n)^2 tau^2 / 2)."""
    if tau == 0:
        return _conn(E, Jst, Jc_idx, c, tgrid)[0]
    n = int(np.ceil(3.5 * tau / dt0))
    t0s = dt0 * np.arange(-n, n + 1)
    wts = np.exp(-t0s ** 2 / (2 * tau ** 2)); wts /= wts.sum()
    out = 0
    for t0_, w_ in zip(t0s, wts):
        out = out + w_ * _conn(E, Jst, Jc_idx, c * np.exp(-1j * E * t0_), tgrid)[0]
    return out


def stage_dephase(res, vols=(8, 10, 12)):
    tgrid = np.arange(0.0, 6.0 + 1e-9, 0.5)
    taus = (0.0, 0.5, 1.0, 2.0)
    files = {"rest": "data/wp10reg_params_k0.00_L3.npz", "boosted": "data/wp10reg_params_k1.26_L3.npz"}
    out = {}
    for ns in vols:
        tt = time.time()
        A = DenseAnsatz(ns)
        sp_ = A.space
        w, V = A.eig()
        E = w - w[0]
        zs = sp_.zs.astype(float)
        J0 = np.stack([V.T @ ((((-1.0) ** n - zs[n]) / 2)[:, None] * V) for n in range(ns)]).astype(complex)
        to_e = lambda v_: V.T @ v_
        vac_th = A.state(TH_PROD)
        c = to_e(vac_th)
        e0v = np.zeros(sp_.dim, dtype=complex); e0v[0] = 1.0
        F = float(abs(c[0]) ** 2)
        row = dict(ns=ns, infidelity=1 - F, vacuum={}, packet={})
        C0 = _conn(E, J0, 0, e0v, tgrid)[0]
        for tau in taus:
            Ct = _conn_avg(E, J0, 0, c, tgrid, tau)
            row["vacuum"][str(tau)] = dict(max_rel=float(np.abs(Ct - C0).max() / np.abs(C0).max()),
                                           rms_rel=float(np.linalg.norm(Ct - C0) / np.linalg.norm(C0)))
        log(f"ns={ns} vacuum W^00, 1-F {1 - F:.3e}: max|dC|/max|C| vs source-time width tau: " +
            "  ".join(f"tau={k}: {v['max_rel']:.3e}" for k, v in row["vacuum"].items()))
        # where the vacuum leak sits in energy
        p = np.abs(c) ** 2
        edges = [1.0, 3.0, 4.0, 5.2, 6.0, 7.5, 9.5, 1e9]
        lo = 0.5
        hist = {}
        for hi in edges:
            m = (E > lo) & (E <= hi)
            hist[f"{lo:g}-{hi:g}"] = float(p[m].sum())
            lo = hi
        row["vacuum_leak_by_energy"] = hist
        log("      vacuum leak by excitation energy: " + ", ".join(f"({k}] {v:.2e}" for k, v in hist.items()))
        if ns == 10:      # packets at the training volume only (N_s = 12 costs about 30 min)
            band = gfe.gf_band(sp_, M0, G2, ETA)
            for i, mult in enumerate(band["multiplets"]):
                if len(mult) > 1:
                    q, _ = np.linalg.qr(np.array(mult).T)
                    band["multiplets"][i] = [np.ascontiguousarray(q[:, j]) for j in range(q.shape[1])]
                    band["states"][i] = band["multiplets"][i][0]
            Pb = np.array([s_ for _, s_ in gfe._band_states(band)])
            qn = np.sum(np.abs(Pb.conj() @ V) ** 2, axis=0)          # band membership of each eigenvector
            Eband = E[qn > 0.5]
            nx = ns // 2
            x0, center = nx // 2, 2 * (nx // 2)
            Gv_ex = {tau: _conn_avg(E, J0, center, e0v, tgrid, 0.0) for tau in taus}
            Gv_th = {tau: _conn_avg(E, J0, center, c, tgrid, tau) for tau in taus}
            for name, fn in files.items():
                z = np.load(fn, allow_pickle=True)
                vec, offsets, L = np.asarray(z["vec"]), [int(o) for o in z["offsets"]], int(z["L"])
                K, sig = float(z["k0"]), float(z["sigma"])
                mix = gfe.gf_optimize_interpolator(sp_, band, k0=K, sigma_x=sig, x0=x0)
                tgt, _ = gfe.gf_packet_target(sp_, band, K, sig, x0, mix["mix"], clean=False)
                eng = gfe.GFEngine(sp_, center, L, offsets=offsets)
                prep = eng.state(vac_th, vec)
                amps = Pb.conj() @ prep
                inband = amps @ Pb
                p_band = float(np.vdot(inband, inband).real)
                inband = inband / np.linalg.norm(inband)
                cp = to_e(prep)
                pp = np.abs(cp) ** 2
                leak = pp * (1 - qn)
                lo = -1.0
                hist = {}
                for hi in (1.0, Eband.min() - 1e-6, Eband.max() + 1e-6, 4.0, 5.2, 6.0, 7.5, 9.5, 1e9):
                    m = (E > lo) & (E <= hi)
                    hist[f"{lo:.3f}-{hi:.3f}"] = float(leak[m].sum())
                    lo = hi
                d = dict(p_band=p_band, p_out=1 - p_band, band_energy_range=[float(Eband.min()), float(Eband.max())],
                         leak_by_energy=hist, taus={})
                for tau in taus:
                    Gp = _conn_avg(E, J0, center, cp, tgrid, tau) - Gv_th[tau]
                    Gi = _conn_avg(E, J0, center, to_e(inband), tgrid, tau) - Gv_ex[tau]
                    Gt = _conn_avg(E, J0, center, to_e(tgt), tgrid, tau) - Gv_ex[tau]
                    d["taus"][str(tau)] = dict(
                        prepared_vs_inband_rms=float(np.linalg.norm(Gp - Gi) / np.linalg.norm(Gi)),
                        prepared_vs_inband_max=float(np.abs(Gp - Gi).max() / np.abs(Gi).max()),
                        prepared_vs_target_rms=float(np.linalg.norm(Gp - Gt) / np.linalg.norm(Gt)),
                        inband_vs_target_rms=float(np.linalg.norm(Gi - Gt) / np.linalg.norm(Gt)),
                        signal_max=float(np.abs(Gt).max()))
                row["packet"][name] = d
                log(f"ns={ns} {name} packet: p_out {1 - p_band:.3e}; band energies [{Eband.min():.4f}, {Eband.max():.4f}]; "
                    "leak by energy: " + ", ".join(f"({k}] {v:.2e}" for k, v in hist.items()))
                log("      rms deviation prepared vs its in-band part / vs target / in-band vs target, by tau: " +
                    "  ".join(f"tau={k}: {v['prepared_vs_inband_rms']:.3e} / {v['prepared_vs_target_rms']:.3e} / "
                              f"{v['inband_vs_target_rms']:.3e} (signal {v['signal_max']:.3e})"
                              for k, v in d["taus"].items()))
        out[str(ns)] = row
        res["dephase"] = out
        save_out(res)
        log(f"ns={ns} done [{time.time() - tt:.1f}s]")
        del A, V, J0
    res["dephase"] = out

# ====================================================================
# stage: drift (TF-1): the same minimum followed across volumes
# ====================================================================
def _newton(A, x, iters=8, h=1e-5):
    """Newton polish of a stationary point of <H> with the analytic gradient
    and a central-difference Hessian; returns (x, E, |g|_inf, Hessian eigs)."""
    fg = A.energy_grad
    for _ in range(iters):
        e, g = fg(x)
        Hs = np.zeros((len(x), len(x)))
        for i in range(len(x)):
            d = np.zeros(len(x)); d[i] = h
            Hs[:, i] = (fg(x + d)[1] - fg(x - d)[1]) / (2 * h)
        Hs = 0.5 * (Hs + Hs.T)
        step = np.linalg.solve(Hs, g)
        if np.abs(step).max() > 1e-2:          # not in the quadratic basin; stop
            break
        x = x - step
        if np.abs(step).max() < 1e-13:
            break
    e, g = fg(x)
    return x, e, float(np.abs(g).max()), np.linalg.eigvalsh(Hs)


def stage_drift(res, vols=(6, 8, 10, 12, 14, 16)):
    opt = res["optim"]
    fam0 = {"production": TH_PROD.copy(), "global": np.array(opt["6"]["global_best"]["thetas"])}
    out = {k: {} for k in fam0}
    for ns in vols:
        A = DenseAnsatz(ns)
        if ns <= 12:
            w, V = A.eig(); e0, v0 = float(w[0]), V[:, 0]
        else:
            w, v = spla.eigsh(A.H, k=1, which="SA", tol=1e-13)
            e0, v0 = float(w[0]), v[:, 0]
        for fam, x0 in fam0.items():
            x, e, g, hev = _newton(A, x0.copy())
            F = float(abs(np.vdot(v0, A.state(x))) ** 2)
            e_at_x0, g_at_x0 = A.energy_grad(x0)
            out[fam][str(ns)] = dict(thetas=list(map(float, x)), energy=e, deficit_per_site=(e - e0) / ns,
                                     grad_inf=g, fidelity=F, infidelity_per_site=(1 - F) / ns,
                                     hessian_eigs_per_site=list(map(float, hev / ns)),
                                     grad_inf_at_start=float(np.abs(g_at_x0).max()),
                                     deficit_per_site_at_start=(e_at_x0 - e0) / ns)
            log(f"ns={ns} {fam}: thetas {np.array2string(x, precision=8, floatmode='fixed')} |g| {g:.1e} "
                f"dE/site {(e - e0) / ns:.8e} 1-F {1 - F:.6e}")
        del A
    for fam in out:
        ref = np.array(out[fam]["8"]["thetas"])
        for ns in vols:
            d = np.array(out[fam][str(ns)]["thetas"]) - ref
            out[fam][str(ns)]["dtheta_from_ns8"] = list(map(float, d))
            out[fam][str(ns)]["dtheta_from_ns8_max"] = float(np.abs(d).max())
            out[fam][str(ns)]["dtheta_rel_max"] = float(np.abs(d / ref).max())
            log(f"{fam} ns={ns}: theta(ns) - theta(8) = {np.array2string(d, precision=2)}; max abs "
                f"{np.abs(d).max():.2e}, max relative {np.abs(d / ref).max():.2e}")
        d = TH_PROD - ref if fam == "production" else None
        if d is not None:
            out[fam]["stored_minus_ns8"] = list(map(float, d))
            log(f"production angles as stored - theta(8) = {np.array2string(d, precision=2)}")
    res["drift"] = out


STAGES = {"trans": stage_trans, "lightcone": stage_lightcone, "optim": stage_optim,
          "table": stage_table, "zfactor": stage_zfactor,
          "zlarge": stage_zlarge, "packet": stage_packet,
          "bracket": stage_bracket, "dephase": stage_dephase,
          "drift": stage_drift}


if __name__ == "__main__":
    names = sys.argv[1:] or list(STAGES)
    res = load_out()
    for nme in names:
        log(f"=== stage {nme}")
        STAGES[nme](res)
        save_out(res)
    log("done")
