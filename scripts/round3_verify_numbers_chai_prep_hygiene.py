"""Round 3 verifier (numbers audit) for the findings chai_delays,
stateprep_theory and code_hygiene.

Independent recomputation of one or more central numbers per topic.  The
state-preparation part uses its OWN full-statevector implementation (bit
operations on the 2 N_s-qubit register; nothing from htensor/ except in
part H3, which deliberately uses the gauge-fixed engine as a second route).

  OMP_NUM_THREADS=4 PYTHONPATH=. .venv/bin/python \
      scripts/round3_verify_numbers_chai_prep_hygiene.py [P] [C] [H]
Writes data/round3_verify_numbers_chai_prep_hygiene.json.
"""
import json
import os
import sys
import time

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq

OUT = "data/round3_verify_numbers_chai_prep_hygiene.json"
M0, G2, ETA = 0.7, 1.1, 1.3
t0 = time.time()
res = json.load(open(OUT)) if os.path.exists(OUT) else {}


def log(m):
    print(f"[{time.time() - t0:6.1f}s] {m}", flush=True)


# =====================================================================
# own statevector model: site n -> bit 2n, link (n, n+1) -> bit 2n+1
# =====================================================================
class Reg:
    def __init__(self, ns):
        self.ns, self.nq = ns, 2 * ns
        self.dim = 1 << self.nq
        self.idx = np.arange(self.dim, dtype=np.int64)
        self.s = (-1) ** (ns // 2 + 1)                    # seam sign
        self.zsite = [1 - 2 * ((self.idx >> (2 * n)) & 1) for n in range(ns)]
        self.zlink = [1 - 2 * ((self.idx >> (2 * n + 1)) & 1) for n in range(ns)]
        self.nocc = sum(((self.idx >> (2 * n)) & 1) for n in range(ns))

    # A_b = (1/2)(X X + Y Y) Z_link on bond (b, b+1): nonzero where the two
    # site bits differ; flips both; sign from the link Z
    def bond(self, b):
        a, c = 2 * b, 2 * ((b + 1) % self.ns)
        cond = ((self.idx >> a) ^ (self.idx >> c)) & 1
        flip = (1 << a) | (1 << c)
        return cond, flip, self.zlink[b]

    def A(self, b, psi):
        cond, flip, zl = self.bond(b)
        return (cond * zl * psi)[self.idx ^ flip]

    def X(self, q, psi):
        return psi[self.idx ^ (1 << q)]

    def H(self, psi, m0=M0, g2=G2, eta=ETA):
        out = (-(m0 / 2) * sum((-1) ** n * self.zsite[n] for n in range(self.ns))) * psi
        for n in range(self.ns):
            out = out + (g2 / 2) * self.X(2 * n + 1, psi)
            out = out + (eta / 2) * (self.s if n == self.ns - 1 else 1) * self.A(n, psi)
        return out

    def parts(self, psi, m0=M0, g2=G2, eta=ETA):
        ns = self.ns
        mass = np.vdot(psi, (-(m0 / 2) * sum((-1) ** n * self.zsite[n] for n in range(ns))) * psi).real
        el = sum(np.vdot(psi, (g2 / 2) * self.X(2 * n + 1, psi)).real for n in range(ns))
        hop = sum(np.vdot(psi, (eta / 2) * (self.s if n == ns - 1 else 1) * self.A(n, psi)).real
                  for n in range(ns))
        return mass, el, hop

    def gauss(self, n, psi):
        fl = (1 << (2 * ((n - 1) % self.ns) + 1)) | (1 << (2 * n + 1))
        return ((-1) ** n * self.zsite[n] * psi)[self.idx ^ fl]

    def ref(self, link="+"):
        site_pat = sum(1 << (2 * n) for n in range(1, self.ns, 2))
        site_mask = sum(1 << (2 * n) for n in range(self.ns))
        psi = np.where((self.idx & site_mask) == site_pat, 1.0, 0.0).astype(complex)
        if link == "-":
            par = sum(((self.idx >> (2 * n + 1)) & 1) for n in range(self.ns)) & 1
            psi = psi * (1 - 2 * par)
        return psi / np.linalg.norm(psi)

    def ansatz(self, th, link="+"):
        """U_l = exp(-i th_g h_g) exp(-i th_m h_m) exp(-i th_o h_o) exp(-i th_e h_e),
        angles ordered (e, o, m, g) per layer; h_e/o = (1/2) sum A_b, seam sign on
        bond N_s-1 (in h_o); h_m = -(1/2) sum (-1)^n Z_n; h_g = (1/2) sum X_link."""
        psi = self.ref(link)
        ns = self.ns
        for te, to, tm, tg in np.reshape(th, (-1, 4)):
            for par, t in ((0, te), (1, to)):
                for b in range(par, ns, 2):
                    sgn = self.s if b == ns - 1 else 1
                    cond, flip, zl = self.bond(b)
                    Apsi = (cond * zl * psi)[self.idx ^ flip]
                    psi = psi + (np.cos(t / 2) - 1) * cond * psi - 1j * sgn * np.sin(t / 2) * Apsi
            psi = np.exp(1j * tm / 2 * sum((-1) ** n * self.zsite[n] for n in range(ns))) * psi
            for n in range(ns):
                psi = np.cos(tg / 2) * psi - 1j * np.sin(tg / 2) * self.X(2 * n + 1, psi)
        return psi

    def C2(self, psi):
        rot = ((self.idx << 4) | (self.idx >> (self.nq - 4))) & (self.dim - 1)
        out = np.empty_like(psi)
        out[rot] = psi
        return out

    def T2(self, psi):
        out = self.C2(psi)
        if self.ns % 4 == 0:
            z = 1
            for n in range(2, self.ns):
                z = z * self.zsite[n]
            out = -z * out
        return out

    def penalized_operator(self, lam=12.0):
        """Real symmetric H + lam sum_n (1 - G_n) + lam (N - N_s/2)^2."""
        d_pen = lam * self.ns + lam * (self.nocc - self.ns // 2) ** 2

        def mv(v):
            v = v.ravel()
            out = self.H(v) + d_pen * v
            for n in range(self.ns):
                out = out - lam * self.gauss(n, v)
            return np.real(out) if np.isrealobj(v) else out
        return spla.LinearOperator((self.dim, self.dim), matvec=mv, dtype=float)

    def sparse_H(self):
        rows, cols, data = [], [], []
        diag = -(M0 / 2) * sum((-1) ** n * self.zsite[n] for n in range(self.ns))
        rows.append(self.idx); cols.append(self.idx); data.append(diag.astype(float))
        for n in range(self.ns):
            rows.append(self.idx ^ (1 << (2 * n + 1))); cols.append(self.idx)
            data.append(np.full(self.dim, G2 / 2))
            cond, flip, zl = self.bond(n)
            m = cond.astype(bool)
            rows.append((self.idx ^ flip)[m]); cols.append(self.idx[m])
            data.append((ETA / 2) * (self.s if n == self.ns - 1 else 1) * zl[m].astype(float))
        return sp.csr_matrix((np.concatenate(data), (np.concatenate(rows), np.concatenate(cols))),
                             shape=(self.dim, self.dim))


TH_PROD = np.load("data/vac_prod.npz")["thetas"]
# minima quoted in stateprep_theory.md (theta*(N_s = 8), order e1 o1 m1 g1 e2 o2 m2 g2)
TH_B = np.array([3.08974854, -3.74208276, -np.pi / 4, np.pi / 2, -0.46107254, 0.19421017, np.pi / 4, np.pi])
TH_A = np.array([3.08920215, -2.53782933, np.pi / 2, 0.0, -0.46158266, 0.19769867, -np.pi / 4, 0.0])


def part_P():
    P = {}
    regs = {ns: Reg(ns) for ns in (6, 8, 10)}
    # --- reference-state energies (docstring numbers of Part A of code_hygiene)
    r = regs[8]
    P["ref_energy_per_site"] = {lk: float(np.vdot(r.ref(lk), r.H(r.ref(lk))).real / 8) for lk in "+-"}
    log(f"reference <H>/N_s: {P['ref_energy_per_site']}")
    # --- energies of the production circuit
    e = {}
    for ns, r in regs.items():
        psi = r.ansatz(TH_PROD)
        e[ns] = float(np.vdot(psi, r.H(psi)).real)
        gl = max(abs(np.vdot(psi, r.gauss(n, psi)) - 1) for n in range(ns))
        sx = [float(np.vdot(psi, r.X(2 * n + 1, psi)).real) for n in range(2)]
        log(f"N_s={ns}: <H>_prod = {e[ns]:.10f}  (per site {e[ns] / ns:.12f}); max|<G_n>-1| = {gl:.1e}; "
            f"<sigma^x> even/odd link = {sx[0]:.7f} / {sx[1]:.7f}")
        P[f"H_prod_{ns}"] = e[ns]
        P[f"sigx_even_odd_{ns}"] = sx
    P["H_ns50_from_e10"] = 50 * e[10] / 10
    P["H_ns50_from_e8"] = 50 * e[8] / 8
    log(f"50 e(theta): from N_s=10 {P['H_ns50_from_e10']:.10f}, from N_s=8 {P['H_ns50_from_e8']:.10f} "
        f"(claimed -52.2254378295)")
    # --- light cone: random angles, energy density at 6, 8, 10
    rng = np.random.default_rng(20261001)
    lc = []
    for L in (1, 2, 2, 2, 3):
        th = rng.uniform(-np.pi, np.pi, 4 * L)
        dens = {}
        for ns, r in regs.items():
            psi = r.ansatz(th)
            dens[ns] = float(np.vdot(psi, r.H(psi)).real / ns)
        lc.append(dict(layers=L, e6_minus_e10=dens[6] - dens[10], e8_minus_e10=dens[8] - dens[10]))
        log(f"light cone, {L} layer(s): e(6)-e(10) = {dens[6] - dens[10]:+.3e}, e(8)-e(10) = {dens[8] - dens[10]:+.3e}")
    P["lightcone"] = lc
    # --- T2 invariance, N_s = 8 and 6, random angles
    tt = []
    for ns in (6, 8):
        r = regs[ns]
        for L in (1, 2, 3):
            th = rng.uniform(-np.pi, np.pi, 4 * L)
            psi = r.ansatz(th)
            tt.append(dict(ns=ns, layers=L, T2=float(np.linalg.norm(r.T2(psi) - psi)),
                           C2=float(np.linalg.norm(r.C2(psi) - psi))))
            log(f"T2 test N_s={ns}, {L} layer(s): ||T2 psi - psi|| = {tt[-1]['T2']:.1e}, bare C2: {tt[-1]['C2']:.2e}")
    P["T2"] = tt
    # --- exact vacuum by penalized Lanczos; table numbers
    for ns in (8, 10):
        r = regs[ns]
        psi = r.ansatz(TH_PROD)
        v0 = np.real(psi) + 1e-3 * rng.standard_normal(r.dim)
        w, v = spla.eigsh(r.penalized_operator(), k=2, which="SA", v0=v0, tol=1e-12, ncv=24)
        o = np.argsort(w)
        w, v = w[o], v[:, o]
        gs, ex = v[:, 0], v[:, 1]
        gphys = max(abs(np.vdot(gs, r.gauss(n, gs)) - 1) for n in range(ns))
        F = abs(np.vdot(gs, psi)) ** 2
        dE = e[ns] - w[0]
        Hm = r.H(psi) - w[0] * psi
        lower = dE ** 2 / np.vdot(Hm, Hm).real
        d = dict(E0=float(w[0]), gap=float(w[1] - w[0]), one_minus_F=float(1 - F), dE=float(dE),
                 upper=float(dE / (w[1] - w[0])), lower=float(lower), w_first_excited=float(abs(np.vdot(ex, psi)) ** 2),
                 minus_lnF_per_site=float(-np.log(F) / ns), gauss_violation_gs=float(gphys),
                 var_per_site=float((np.vdot(Hm, Hm).real - dE ** 2) / ns))
        P[f"table_{ns}"] = d
        log(f"N_s={ns}: E0 = {w[0]:.10f}, gap = {w[1] - w[0]:.6f}, dE = {dE:.5e}, 1-F = {1 - F:.5e}, "
            f"upper {d['upper']:.4e}, lower {lower:.4e}, sat {(1 - F) / d['upper']:.3f}, "
            f"w(first excited) = {d['w_first_excited']:.2e}, -lnF/N_s = {d['minus_lnF_per_site']:.6e}, "
            f"sigma^2/N_s = {d['var_per_site']:.7e}")
        # minima A and B of the findings
        for nm, th in (("A", TH_A), ("B", TH_B)):
            ph = r.ansatz(th)
            eA = np.vdot(ph, r.H(ph)).real
            P[f"min{nm}_{ns}"] = dict(deficit_per_site=float((eA - w[0]) / ns),
                                      one_minus_F=float(1 - abs(np.vdot(gs, ph)) ** 2))
            log(f"   minimum {nm}: deficit/site = {(eA - w[0]) / ns:.5e}, 1-F = {P[f'min{nm}_{ns}']['one_minus_F']:.5e}")
        if ns == 8:
            gs8, psi8, E08 = gs.astype(complex), psi, w[0]
    # --- TD-4: W^00 contamination at N_s = 8, exact evolution to t = 6
    r = regs[8]
    Hs = r.sparse_H()
    tg = np.arange(0.0, 6.0 + 1e-9, 0.5)
    J = [((-1) ** n - r.zsite[n]) / 2 for n in range(8)]
    out = {}
    for c in (4, 5):
        Cc = {}
        for nm, st in (("exact", gs8), ("ansatz", psi8)):
            a, b = J[c] * st, st.copy()
            jc = np.vdot(st, J[c] * st)
            C = np.zeros((8, len(tg)), complex)
            for it in range(len(tg)):
                if it:
                    a = spla.expm_multiply(-0.5j * Hs, a)
                    b = spla.expm_multiply(-0.5j * Hs, b)
                for n in range(8):
                    C[n, it] = np.vdot(b, J[n] * a) - np.vdot(b, J[n] * b) * jc
            Cc[nm] = C
        out[c] = float(np.abs(Cc["ansatz"] - Cc["exact"]).max() / np.abs(Cc["exact"]).max())
        log(f"TD-4, N_s=8, W^00, insertion site {c}: max|dC|/max|C| = {out[c]:.4e} (claimed 2.18e-3)")
    P["W00_contamination_ns8"] = out
    rho = [float(np.vdot(psi8, ((-1) ** n) * J[n] * psi8).real) for n in range(2)]
    rho0 = [float(np.vdot(gs8, ((-1) ** n) * J[n] * gs8).real) for n in range(2)]
    P["staggered_density_ns8"] = dict(ansatz=rho, exact=rho0)
    log(f"staggered density (-1)^n <J0_n>: ansatz {rho}, exact {rho0}")
    res["P"] = P


# =====================================================================
# Chai, Guo, Kuhn kinematics from the stored exact levels
# =====================================================================
def unfolded(tag, vols=(12, 14, 16, 18, 20)):
    pts = {}
    for ns in vols:
        d = np.load(f"data/deep_levels_{tag}_ns{ns}.npz")
        g, ph = d["gaps"], d["phases"]
        nx = ns // 2
        for j in range(nx // 2 + 1):
            K = 2 * np.pi * j / nx
            lv = np.sort(g[(np.abs(np.angle(np.exp(1j * (ph - K)))) < 1e-4) & (g > 0.05)])
            lv = lv[np.concatenate([[True], np.diff(lv) > 1e-7])] if abs(K - np.pi) > 1e-6 else lv
            pts[round(K, 8)] = (ns, lv[0])
            pts[round(2 * np.pi - K, 8)] = (ns, lv[1])
    u = np.array(sorted(pts))
    return u, np.array([pts[x][1] for x in u])


def part_C():
    C = {}
    for tag in ("cgkel", "cgkinA", "cgkinB"):
        u, e = unfolded(tag)
        spl = CubicSpline(u, e, bc_type=((1, 0.0), (1, 0.0)))     # E'(0) = E'(2 pi) = 0 are true by symmetry
        C[tag] = {}
        for kb in (4, 6, 8):
            k = kb * 2 * np.pi / 30
            C[tag][f"kbar{kb}"] = dict(twoE_K2k=float(2 * spl(2 * k)), twoE_Kk=float(2 * spl(k)),
                                      v_K2k_staggered_sites=float(2 * spl(2 * k, 1)),
                                      v_Kk=float(spl(k, 1)))
        log(f"{tag}: 2E at K=2k / K=k: " + ", ".join(
            f"kbar {kb}: {C[tag][f'kbar{kb}']['twoE_K2k']:.4f} / {C[tag][f'kbar{kb}']['twoE_Kk']:.4f}" for kb in (4, 6, 8)))
        log(f"   speeds (staggered sites per time), K=2k: " + ", ".join(
            f"kbar {kb}: {C[tag][f'kbar{kb}']['v_K2k_staggered_sites']:.3f} (K=k: {C[tag][f'kbar{kb}']['v_Kk']:.3f})" for kb in (4, 6, 8)))
        C[tag]["thresholds"] = dict(M=float(spl(0)), Mp=float(spl(2 * np.pi)), E_pi=float(spl(np.pi)))
    # their Fig. 2 against the exact N_s = 20 levels at the momenta that sit on the N_x = 10 grid (no interpolation)
    z = np.load("data/cgk_spectrum_compare.npz")
    for tag, pan in (("cgkel", "panel_a"), ("cgkinA", "panel_c")):
        d = np.load(f"data/deep_levels_{tag}_ns20.npz")
        g, ph = d["gaps"], d["phases"]

        def lev(K, i):
            lv = np.sort(g[(np.abs(np.angle(np.exp(1j * (ph - K)))) < 1e-4) & (g > 0.05)])
            return lv[i]
        d2, d1, n = [], [], 0
        for j, E in z[pan]:
            j = int(round(abs(j)))
            if j % 3 or j == 0 or j == 15:
                continue
            u2 = 2 * j * 2 * np.pi / 30
            e2 = lev(u2, 0) if u2 < np.pi else lev(2 * np.pi - u2, 1)
            e1 = lev(j * 2 * np.pi / 30, 0)
            d2.append(E - e2); d1.append(E - e1); n += 1
        C[f"fig2_{tag}"] = dict(n=n, rms_K2k=float(np.sqrt(np.mean(np.square(d2)))),
                                rms_Kk=float(np.sqrt(np.mean(np.square(d1)))))
        log(f"their Fig. 2 ({tag}), {n} on-grid points: rms {C[f'fig2_{tag}']['rms_K2k']:.4f} for K=2k, "
            f"{C[f'fig2_{tag}']['rms_Kk']:.4f} for K=k")
    C["their_E_at_j"] = {str(int(j)): float(E) for j, E in z["panel_a"] if int(j) in (3, 6)}
    C["their_E_at_j_eps0.2"] = {str(int(j)): float(E) for j, E in z["panel_c"] if int(j) in (4, 6, 8)}
    # Wigner slope at the elastic point: delta = -p N_x / 2 mod pi from the P = 0, R = + levels
    u, e = unfolded("cgkel")
    spl = CubicSpline(u, e, bc_type=((1, 0.0), (1, 0.0)))
    pts = []
    for ns in (8, 10, 12, 14, 16, 18, 20):
        d = np.load(f"data/deep_levels_cgkel_ns{ns}.npz")
        g, ph, rf = d["gaps"], d["phases"], d["refl"]
        for E in g[(np.abs(ph) < 1e-6) & (rf > 0) & (g > 4.99) & (g < 5.15)]:
            p = brentq(lambda q: 2 * spl(q) - E, 1e-6, np.pi)
            dl = (-p * ns / 4) % np.pi - np.pi
            pts.append((ns, E, p, dl))
    pts = np.array(pts)
    C["elastic_levels"] = pts.tolist()
    for row in pts:
        log(f"   cgkel N_s={int(row[0])}: E = {row[1]:.5f}, p = {row[2]:.5f}, delta = {row[3]:+.5f}")
    sel = pts[:, 1] > 5.0
    C["two_ddelta_dE_5.00_5.15"] = float(2 * np.polyfit(pts[sel, 1], pts[sel, 3], 1)[0])
    log(f"2 ddelta/dE, {sel.sum()} levels in 5.00 < E < 5.15: {C['two_ddelta_dE_5.00_5.15']:.3f} (claimed -7.75)")
    # arithmetic of the cost scaling (item 15)
    per = np.array([6.6, 10.3]) * 3600 / 90
    C["cost_h_ns68_t72"] = {str(chi): (per * 68 / 40 * 72 * (chi / 256) ** 3 / 3600).tolist() for chi in (256, 384, 512)}
    log(f"cost scaling N_s=68, t=72: {C['cost_h_ns68_t72']}")
    res["C"] = C


# =====================================================================
# code hygiene spot checks
# =====================================================================
def part_H():
    H = {}
    # B3: Davoudi threshold
    d = np.load("data/deep_levels_dhk_ns20.npz")
    g, ph = d["gaps"], d["phases"]
    kpi = np.sort(g[(np.abs(np.abs(ph) - np.pi) < 1e-4) & (g > 0.05)])[:4]
    k0 = np.sort(g[(np.abs(ph) < 1e-6) & (g > 0.05)])[:3]
    H["dhk"] = dict(levels_k_pi=kpi.tolist(), levels_k0=k0.tolist(), M_plus_Mp0=float(k0[0] + k0[1]))
    st = np.load("data/predict_tables.npz", allow_pickle=True)
    H["dhk"]["stored_thr"] = float(st["dhk_thr"]) if "dhk_thr" in st.files else None
    log(f"dhk N_s=20: k=pi levels {np.round(kpi, 4)}, k=0 levels {np.round(k0, 4)}, M+M'(0) = {k0[0] + k0[1]:.6f}, "
        f"stored threshold {H['dhk']['stored_thr']}")
    # B5: the key wp_fidelity_ns8
    H["wpkey"] = {}
    for fn in ("w_meson_ns50_k0.00_v3", "w_meson_ns50_k1.26_v3", "w_meson_j1_ns50_k0.00", "w_meson_j1_ns50_k1.26",
               "w_meson_ns50_k0.00"):
        p = f"data/{fn}.npz"
        if os.path.exists(p):
            H["wpkey"][fn] = float(np.load(p, allow_pickle=True)["wp_fidelity_ns8"])
    for k in ("0.00", "1.26"):
        z = np.load(f"data/wp10reg_params_k{k}_L3.npz", allow_pickle=True)
        H["wpkey"][f"wp10reg_k{k}"] = {q: (float(z[q]) if np.ndim(z[q]) == 0 else None)
                                       for q in z.files if q in ("F", "fidelity", "l2", "penalty", "F_raw")}
        H["wpkey"][f"wp10reg_k{k}_keys"] = list(z.files)
    log(f"wp key: {json.dumps(H['wpkey'])}")
    # B2: six-knot clamped spline against exact one-meson levels (production couplings)
    k_ed = np.array([0.0, 1.2566, 1.5708, 2.0944, 2.5133, np.pi])
    e_ed = np.array([2.7451, 2.8188, 2.8560, 2.9275, 2.9886, 3.0778])
    E6 = CubicSpline(k_ed, e_ed, bc_type=((1, 0.0), (1, 0.0)))
    worst = (0, 0, 0)
    for ns in (14, 16, 18, 20):
        d = np.load(f"data/deep_levels_ns{ns}.npz")
        g, ph = d["gaps"], d["phases"]
        for j in range(ns // 4 + 1):
            K = 2 * np.pi * j / (ns // 2)
            lv = np.sort(g[(np.abs(np.angle(np.exp(1j * (ph - K)))) < 1e-4) & (g > 0.05)])[0]
            if abs(E6(K) - lv) > abs(worst[0]):
                worst = (float(E6(K) - lv), float(K), ns)
    H["six_knot_spline_worst"] = worst
    log(f"six-knot clamped spline minus exact level: worst {worst[0]:+.4e} at k = {worst[1]:.4f} (N_s = {worst[2]})")
    # B1: Eq. (staggeredME) with the gauge-fixed band (dense eigh, orthonormal), N_s = 6 and 10
    from htensor import Z2Lattice
    from htensor import gf_engine as gfe
    for ns in (6, 10):
        space = gfe.GFSpace(Z2Lattice(ns), q=0)
        band = gfe.gf_band(space, M0, G2, ETA)
        sts = np.array(band["states"])
        gram = np.abs(sts.conj() @ sts.T - np.eye(len(sts))).max()
        ks = np.asarray(band["k"])
        zs = space.zs.astype(float)
        Am = []
        for v in range(ns):
            Mv = sts.conj() @ ((((-1.0) ** v - zs[v]) / 2)[:, None] * sts.T)     # <k'|J0(v)|k>
            Am.append((-1) ** v * np.exp(-1j * (ks[None, :] - ks[:, None]) * v / 2) * Mv)
        Am = np.array(Am)
        for sgn in (+1, -1):                # T2 phase convention of the band (e^{+ik} or e^{-ik})
            A2 = np.array([(-1) ** v * np.exp(-1j * sgn * (ks[None, :] - ks[:, None]) * v / 2)
                           * (sts.conj() @ ((((-1.0) ** v - zs[v]) / 2)[:, None] * sts.T)) for v in range(ns)])
            mean = A2.mean(axis=0)
            sc = np.abs(A2 - mean).max() / np.abs(mean).max()
            H[f"staggeredME_scatter_ns{ns}_sign{sgn:+d}"] = float(sc)
            if sc < 1e-6:
                H[f"A_kk_Nx_ns{ns}"] = (np.real(np.diag(mean)) * (ns // 2)).tolist()
        log(f"Eq.(staggeredME), gauge-fixed band N_s={ns}: Gram defect {gram:.1e}; site scatter "
            f"{H[f'staggeredME_scatter_ns{ns}_sign+1']:.2e} / {H[f'staggeredME_scatter_ns{ns}_sign-1']:.2e} "
            f"(two phase conventions); A(k,k) N_x = {np.round(H.get(f'A_kk_Nx_ns{ns}', []), 4)}; k = {np.round(ks, 4)}")
    res["H"] = H


if __name__ == "__main__":
    want = sys.argv[1:] or ["P", "C", "H"]
    for w in want:
        dict(P=part_P, C=part_C, H=part_H)[w]()
        json.dump(res, open(OUT, "w"), indent=1, default=float)
    log(f"wrote {OUT}")
