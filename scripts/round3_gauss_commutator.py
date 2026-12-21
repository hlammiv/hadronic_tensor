"""Round-3 check of items TF-12 / TF-13 (and to-do 15): does the "free
syndrome" survive beyond the 1+1D Z2 construction?

Gauge invariance makes [G_x, J^mu] = 0 as operators in any formulation.  The
question tested here is the stronger one the paper uses: are the Gauss
operators and the observable diagonal in ONE product measurement basis, so
that a single shot yields both.

Parts
  1  the paper's model (1+1D Z2, N_s = 6, circuit form): J^0 and all G_n are
     diagonal in the (matter Z, link X) product basis; J^1 is not, and a
     qubit-wise readout of its Pauli strings loses the two checks touching
     the bond.  A three-qubit pre-rotation (one CZ, one sqrt-iSWAP) makes
     J^1 on every other bond and ALL G_n diagonal together.
  2  2+1D, Z_4 links (the electric basis of a truncated U(1) link has the
     same structure), staggered fermions on a 3 x 2 open lattice,
     Jordan-Wigner along a snake.  Same statements, including the bond
     whose hop carries a Jordan-Wigner string over four other sites.
  3  the same lattice with Z2 links in the Verstraete-Cirac encoding
     (one auxiliary mode per site): Pauli-string algebra only.

Output: data/round3_gauss_commutator.json

  OMP_NUM_THREADS=4 PYTHONPATH=. .venv/bin/python scripts/round3_gauss_commutator.py
"""
import itertools
import json
import os

os.environ.setdefault("OMP_NUM_THREADS", "4")

import numpy as np                                   # noqa: E402
import scipy.sparse as sp                            # noqa: E402
import scipy.sparse.linalg as spla                   # noqa: E402

OUT = {}
I2 = sp.identity(2, format="csr", dtype=complex)
PX = sp.csr_matrix(np.array([[0, 1], [1, 0]], dtype=complex))
PY = sp.csr_matrix(np.array([[0, -1j], [1j, 0]], dtype=complex))
PZ = sp.csr_matrix(np.array([[1, 0], [0, -1]], dtype=complex))
PAULI = {"I": I2, "X": PX, "Y": PY, "Z": PZ}


def nrm(M):
    M = sp.csr_matrix(M)
    return float(abs(M).max()) if M.nnz else 0.0


def offdiag(M):
    M = sp.csr_matrix(M)
    return nrm(M - sp.diags(M.diagonal()))


def comm(A, B):
    return nrm(A @ B - B @ A)


# =========================================================== part 1: 1+1D Z2
def part1(ns=6, eta=1.3):
    nq = 2 * ns

    def pstr(ops, coef=1.0):
        M = sp.identity(1, format="csr", dtype=complex)
        for q in range(nq):                       # qubit 0 = least significant
            M = sp.kron(PAULI[ops.get(q, "I")], M, format="csr")
        return coef * M

    def emb(U, qubits):
        """Embed a k-qubit matrix (first listed qubit = least significant)."""
        k = len(qubits)
        rest = [q for q in range(nq) if q not in qubits]
        order = list(qubits) + rest               # current position -> qubit
        M = sp.kron(sp.identity(2 ** (nq - k), format="csr"), sp.csr_matrix(U), format="csr")
        # permute so that position i holds qubit order[i]
        dim = 2 ** nq
        idx = np.arange(dim)
        new = np.zeros(dim, dtype=np.int64)
        for pos, q in enumerate(order):
            new |= ((idx >> pos) & 1) << q
        Pm = sp.coo_matrix((np.ones(dim), (new, idx)), shape=(dim, dim)).tocsr()
        return (Pm @ M @ Pm.T).tocsr()

    m = lambda n: 2 * (n % ns)                    # noqa: E731
    l = lambda n: 2 * (n % ns) + 1                # noqa: E731
    seam = (-1.0) ** (ns // 2 + 1)
    G = [pstr({m(n): "Z", l(n - 1): "X", l(n): "X"}, (-1) ** n) for n in range(ns)]
    J0 = [0.5 * ((-1) ** v * sp.identity(2 ** nq) - pstr({m(v): "Z"})) for v in range(ns)]

    def j1_strings(b):
        s = seam if b % ns == ns - 1 else 1.0
        return [({m(b): "Y", m(b + 1): "X", l(b): "Z"}, s * eta / 4),
                ({m(b): "X", m(b + 1): "Y", l(b): "Z"}, -s * eta / 4)]

    J1 = [sum(pstr(o, c) for o, c in j1_strings(b)) for b in range(ns)]
    Had = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
    W0 = sp.identity(2 ** nq, format="csr", dtype=complex)
    for n in range(ns):
        W0 = emb(Had, [l(n)]) @ W0                # links read in the X basis
    rot = lambda A, W: (W @ A @ W.conj().T).tocsr()   # noqa: E731

    res = dict(ns=ns)
    res["operator_commutators"] = dict(
        G_J0=max(comm(g, j) for g in G for j in J0),
        G_J1=max(comm(g, j) for g in G for j in J1),
        G_each_J1_pauli_string=max(comm(g, pstr(o)) for g in G
                                   for b in range(ns) for o, _ in j1_strings(b)))
    res["product_basis_matterZ_linkX"] = dict(
        offdiag_G=max(offdiag(rot(g, W0)) for g in G),
        offdiag_J0=max(offdiag(rot(j, W0)) for j in J0),
        offdiag_J1=min(offdiag(rot(j, W0)) for j in J1))
    # qubit-wise readout of the string Y_b X_{b+1} sigma^z_b on bond b = 2
    b = 2
    Sdg = np.diag([1, -1j])
    Wq = sp.identity(2 ** nq, format="csr", dtype=complex)
    for n in range(ns):
        if n != b:
            Wq = emb(Had, [l(n)]) @ Wq
    Wq = emb(Had @ Sdg, [m(b)]) @ Wq              # Y -> Z
    Wq = emb(Had, [m(b + 1)]) @ Wq                # X -> Z
    lost = [n for n in range(ns) if offdiag(rot(G[n], Wq)) > 1e-12]
    res["qubitwise_readout_of_one_J1_string"] = dict(
        bond=b, string_diagonal=offdiag(rot(pstr(j1_strings(b)[0][0]), Wq)),
        other_string_diagonal=offdiag(rot(pstr(j1_strings(b)[1][0]), Wq)),
        gauss_checks_lost=lost)
    # pre-rotation: CZ(matter b+1, link b) then exp(-i pi/4 (XX+YY)/2) on (b, b+1)
    CZ = np.diag([1, 1, 1, -1]).astype(complex)
    K = np.zeros((4, 4), dtype=complex)
    K[1, 2] = K[2, 1] = 1.0                        # (XX+YY)/2 on |01>,|10>
    from scipy.linalg import expm
    out = {}
    for sgn in (+1, -1):
        B = expm(-1j * sgn * np.pi / 4 * K)
        V = sp.identity(2 ** nq, format="csr", dtype=complex)
        bonds = list(range(0, ns, 2))
        for bb in bonds:
            V = emb(B, [m(bb), m(bb + 1)]) @ emb(CZ, [m(bb + 1), l(bb)]) @ V
        Wt = (W0 @ V).tocsr()
        dJ = [rot(J1[bb], Wt) for bb in bonds]
        pred = [rot(sgn * (eta / 4) * (pstr({m(bb): "Z"}) - pstr({m(bb + 1): "Z"})), W0)
                for bb in bonds]
        out[f"sign_{sgn:+d}"] = dict(
            bonds=bonds,
            offdiag_J1_on_rotated_bonds=max(offdiag(x) for x in dJ),
            offdiag_all_G=max(offdiag(rot(g, Wt)) for g in G),
            J1_minus_pm_eta_over_4_times_Za_minus_Zb=max(
                min(nrm(x - p), nrm(x + p)) for x, p in zip(dJ, pred)),
            J1_eigenvalues=sorted(set(np.round(dJ[0].diagonal().real, 12).tolist())),
            G_images_are_pm1_diagonal=bool(all(
                np.allclose(np.abs(rot(g, Wt).diagonal()), 1) for g in G)))
    res["prerotation_CZ_then_sqrt_iSWAP"] = out
    # odd bonds, including the seam
    B = expm(-1j * np.pi / 4 * K)
    V = sp.identity(2 ** nq, format="csr", dtype=complex)
    bonds = list(range(1, ns, 2))
    for bb in bonds:
        V = emb(B, [m(bb), m(bb + 1)]) @ emb(CZ, [m(bb + 1), l(bb)]) @ V
    Wt = (W0 @ V).tocsr()
    res["prerotation_odd_bonds_with_seam"] = dict(
        bonds=bonds,
        offdiag_J1=max(offdiag(rot(J1[bb], Wt)) for bb in bonds),
        offdiag_all_G=max(offdiag(rot(g, Wt)) for g in G))
    return res


# ===================================================== part 2: 2+1D, Z_N links
def part2(N=4, Lx=3, Ly=2):
    sites = [(x, 0) for x in range(Lx)] + [(x, 1) for x in reversed(range(Lx))]   # snake
    jw = {s: i for i, s in enumerate(sites)}
    nsites = len(sites)
    links = []                                    # (from, to), positive direction
    for y in range(Ly):
        for x in range(Lx - 1):
            links.append(((x, y), (x + 1, y)))
    for x in range(Lx):
        links.append(((x, 0), (x, 1)))
    nl = len(links)
    dim = (2 ** nsites) * (N ** nl)
    idx = np.arange(dim, dtype=np.int64)
    mat = idx % (2 ** nsites)
    lk = idx // (2 ** nsites)
    nocc = [(mat >> i) & 1 for i in range(nsites)]
    E = [(lk // (N ** j)) % N for j in range(nl)]

    def diag(v):
        return sp.diags(np.asarray(v).astype(complex)).tocsr()

    eps = {s: (-1) ** (s[0] + s[1]) for s in sites}
    Gint = {}
    for s in sites:
        g = -(nocc[jw[s]] - (1 - eps[s]) // 2)
        for j, (a, b) in enumerate(links):
            if a == s:
                g = g + E[j]
            if b == s:
                g = g - E[j]
        Gint[s] = g % N
    Gop = {s: diag(np.exp(2j * np.pi * Gint[s] / N)) for s in sites}
    phys = np.ones(dim, dtype=bool)
    for s in sites:
        phys &= Gint[s] == 0

    def hop_plus(j):
        """psi^dag_a U_l psi_b on link j = (a, b): fermion b -> a, E_l -> E_l + 1."""
        a, b = links[j]
        ia, ib = jw[a], jw[b]
        act = (nocc[ia] == 0) & (nocc[ib] == 1)
        lo, hi = min(ia, ib), max(ia, ib)
        par = np.zeros(dim, dtype=np.int64)
        for i in range(lo + 1, hi):
            par ^= nocc[i]
        newmat = mat ^ (1 << ia) ^ (1 << ib)
        newE = (E[j] + 1) % N
        newlk = lk + (newE - E[j]) * (N ** j)
        new = newmat + (2 ** nsites) * newlk
        return sp.coo_matrix(((1.0 - 2.0 * par[act]).astype(complex), (new[act], idx[act])),
                             shape=(dim, dim)).tocsr(), (lo, hi)

    hops = [hop_plus(j) for j in range(nl)]
    J = [1j * (h - h.conj().T) for h, _ in hops]
    Kk = [(h + h.conj().T) for h, _ in hops]
    res = dict(N=N, lattice=f"{Lx}x{Ly} open", dim=int(dim), dim_phys=int(phys.sum()),
               jw_order=[list(s) for s in sites],
               links=[[list(a), list(b)] for a, b in links],
               jw_string_length={f"{a}->{b}": abs(jw[a] - jw[b]) - 1 for a, b in links})
    res["operator_commutators"] = dict(
        G_J_bond=max(comm(Gop[s], Jj) for s in sites for Jj in J),
        G_hop=max(comm(Gop[s], k) for s in sites for k in Kk))
    res["electric_occupation_basis"] = dict(
        G_diagonal=True, J0_diagonal=True,
        offdiag_J_bond_min_over_links=min(offdiag(Jj) for Jj in J))

    # pre-rotation on the three vertical links (JW strings of length 4, 2, 0)
    def ctrl_increment(j):
        """E_l -> E_l + n_b, b the site the link points to."""
        a, b = links[j]
        newE = (E[j] + nocc[jw[b]]) % N
        new = mat + (2 ** nsites) * (lk + (newE - E[j]) * (N ** j))
        return sp.coo_matrix((np.ones(dim, dtype=complex), (new, idx)), shape=(dim, dim)).tocsr()

    def sqrt_iswap(j, sgn=+1):
        """exp(-i sgn pi/4 (XX+YY)/2) on the two matter qubits of link j,
        WITHOUT the Jordan-Wigner string."""
        a, b = links[j]
        ia, ib = jw[a], jw[b]
        act = nocc[ia] != nocc[ib]
        new = idx.copy()
        new[act] = (mat[act] ^ (1 << ia) ^ (1 << ib)) + (2 ** nsites) * lk[act]
        c, s = np.cos(np.pi / 4), np.sin(np.pi / 4)
        d = np.where(act, c, 1.0).astype(complex)
        M = sp.diags(d).tocsr()
        M = M + sp.coo_matrix(((-1j * sgn * s) * np.ones(act.sum(), dtype=complex),
                               (new[act], idx[act])), shape=(dim, dim)).tocsr()
        return M

    vert = [j for j, (a, b) in enumerate(links) if a[0] == b[0]]
    V = sp.identity(dim, format="csr", dtype=complex)
    for j in vert:
        V = sqrt_iswap(j) @ ctrl_increment(j) @ V
    rot = lambda A: (V @ A @ V.conj().T).tocsr()       # noqa: E731
    res["prerotation_unitarity"] = nrm(V @ V.conj().T - sp.identity(dim))
    dJ = [rot(J[j]) for j in vert]
    eig = sorted(set(np.round(np.concatenate([d.diagonal().real for d in dJ]), 12).tolist()))
    # predicted diagonal: string parity * (Z_a - Z_b)/2 up to a global sign
    pred_dev = []
    for j, d in zip(vert, dJ):
        a, b = links[j]
        ia, ib = jw[a], jw[b]
        lo, hi = min(ia, ib), max(ia, ib)
        par = np.zeros(dim, dtype=np.int64)
        for i in range(lo + 1, hi):
            par ^= nocc[i]
        p = (1 - 2 * par) * ((1 - 2 * nocc[ia]) - (1 - 2 * nocc[ib])) / 2
        pred_dev.append(min(np.abs(d.diagonal().real - p).max(), np.abs(d.diagonal().real + p).max()))
    res["prerotation_vertical_links"] = dict(
        links=[f"{links[j][0]}->{links[j][1]}" for j in vert],
        offdiag_J_all_three=max(offdiag(d) for d in dJ),
        offdiag_all_G=max(offdiag(rot(Gop[s])) for s in sites),
        offdiag_J0_on_untouched_sites=0.0,
        J_eigenvalues=eig,
        J_equals_string_parity_times_Za_minus_Zb_over_2=float(max(pred_dev)))
    # horizontal links of one parity in the same shot as nothing else
    hor = [j for j, (a, b) in enumerate(links) if a[1] == b[1] and a[0] % 2 == 0]
    V2 = sp.identity(dim, format="csr", dtype=complex)
    for j in hor:
        V2 = sqrt_iswap(j) @ ctrl_increment(j) @ V2
    res["prerotation_horizontal_links"] = dict(
        links=[f"{links[j][0]}->{links[j][1]}" for j in hor],
        offdiag_J=max(offdiag(V2 @ J[j] @ V2.conj().T) for j in hor),
        offdiag_all_G=max(offdiag(V2 @ Gop[s] @ V2.conj().T) for s in sites))
    # a pair that straddles a string: vertical link x=0 with horizontal (1,0)-(2,0)
    j0 = vert[0]
    jh = [j for j, (a, b) in enumerate(links) if a == (1, 0) and b == (2, 0)][0]
    V3 = sqrt_iswap(jh) @ ctrl_increment(jh) @ sqrt_iswap(j0) @ ctrl_increment(j0)
    res["nested_pair_inside_string"] = dict(
        links=[f"{links[j0][0]}->{links[j0][1]}", f"{links[jh][0]}->{links[jh][1]}"],
        offdiag_J=max(offdiag(V3 @ J[j] @ V3.conj().T) for j in (j0, jh)),
        offdiag_all_G=max(offdiag(V3 @ Gop[s] @ V3.conj().T) for s in sites))
    jv1 = vert[1]
    jh2 = [j for j, (a, b) in enumerate(links) if a == (0, 0) and b == (1, 0)][0]
    V4 = sqrt_iswap(jh2) @ ctrl_increment(jh2) @ sqrt_iswap(jv1) @ ctrl_increment(jv1)
    res["pair_sharing_a_site"] = dict(
        links=[f"{links[jv1][0]}->{links[jv1][1]}", f"{links[jh2][0]}->{links[jh2][1]}"],
        note="the two links share site (1,0): not simultaneously rotatable",
        offdiag_J=max(offdiag(V4 @ J[j] @ V4.conj().T) for j in (jv1, jh2)))
    return res


# ============================================= part 3: Verstraete-Cirac, Z2 links
def part3(Lx=3, Ly=2):
    from qiskit.quantum_info import SparsePauliOp

    sites = [(x, 0) for x in range(Lx)] + [(x, 1) for x in reversed(range(Lx))]
    jw = {s: i for i, s in enumerate(sites)}
    ns = len(sites)
    links = []
    for y in range(Ly):
        for x in range(Lx - 1):
            links.append(((x, y), (x + 1, y)))
    for x in range(Lx):
        links.append(((x, 0), (x, 1)))
    nq = 2 * ns + len(links)
    cq = lambda s: 2 * jw[s]                      # noqa: E731  physical mode
    dq = lambda s: 2 * jw[s] + 1                  # noqa: E731  auxiliary mode
    lqb = lambda j: 2 * ns + j                    # noqa: E731

    def P(ops, coef=1.0):
        lab = ["I"] * nq
        for q, p in ops.items():
            lab[nq - 1 - q] = p
        return SparsePauliOp("".join(lab), coeffs=[coef])

    def maj(q, kind):
        """Jordan-Wigner Majorana on fermionic qubit q (matter register only)."""
        ops = {i: "Z" for i in range(q)}
        ops[q] = kind
        return P(ops)

    def support(op):
        op = op.simplify()
        sup = {}
        for lab in op.paulis.to_labels():
            for i, ch in enumerate(lab):
                if ch != "I":
                    sup.setdefault(nq - 1 - i, set()).add(ch)
        return sup

    def commutes(A, B):
        c = (A @ B - B @ A).simplify()
        return bool(np.abs(c.coeffs).max() < 1e-12)

    eps = {s: (-1) ** (s[0] + s[1]) for s in sites}
    G = {}
    for s in sites:
        ops = {cq(s): "Z"}
        for j, (a, b) in enumerate(links):
            if s in (a, b):
                ops[lqb(j)] = "X"
        G[s] = P(ops, eps[s])
    vert = [j for j, (a, b) in enumerate(links) if a[0] == b[0]]
    # stabilizers of the auxiliary system, one per vertical link
    stab = {}
    for j in vert:
        a, b = links[j]
        stab[j] = (1j * maj(dq(a), "X") @ maj(dq(b), "Y")).simplify()

    def hop_ops(j):
        a, b = links[j]
        ca_x, ca_y = maj(cq(a), "X"), maj(cq(a), "Y")
        cb_x, cb_y = maj(cq(b), "X"), maj(cq(b), "Y")
        # c = (gx + i gy)/2:  c_a^dag c_b + h.c. = (i/2)(gx_a gy_b - gy_a gx_b)
        K = (0.5j * (ca_x @ cb_y - ca_y @ cb_x)).simplify()
        # i(c_a^dag c_b - h.c.) = (i/2)(gx_a gx_b + gy_a gy_b)
        Jc = (0.5j * (ca_x @ cb_x + ca_y @ cb_y)).simplify()
        lz = P({lqb(j): "Z"})
        return (K @ lz).simplify(), (Jc @ lz).simplify()

    res = dict(n_qubits=nq, jw_order_of_modes="c_0 d_0 c_1 d_1 ... along the snake",
               links=[[list(a), list(b)] for a, b in links])
    rep = {}
    for j in range(len(links)):
        a, b = links[j]
        K, Jc = hop_ops(j)
        row = dict(plain_JW_support=sorted(support(K).keys()),
                   plain_JW_weight=len(support(K)))
        if j in vert:
            Kt, Jt = (K @ stab[j]).simplify(), (Jc @ stab[j]).simplify()
            row.update(
                encoded_support=sorted(support(Kt).keys()),
                encoded_weight=len(support(Kt)),
                encoded_support_is_local=bool(set(support(Kt).keys()) <= {
                    cq(a), dq(a), cq(b), dq(b), lqb(j)}),
                encoded_hop_commutes_with_all_stabilizers=all(commutes(Kt, s) for s in stab.values()),
                encoded_current_commutes_with_all_stabilizers=all(
                    commutes(Jt, s) for s in stab.values()),
                encoded_current_commutes_with_all_G=all(commutes(Jt, g) for g in G.values()),
                encoded_current_paulis_on_aux={int(q): sorted(v) for q, v in support(Jt).items()
                                               if q in (dq(a), dq(b))})
        else:
            row.update(current_commutes_with_all_G=all(commutes(Jc, g) for g in G.values()),
                       hop_commutes_with_all_stabilizers=all(commutes(K, s) for s in stab.values()))
        rep[f"{a}->{b}"] = row
    res["hops"] = rep
    res["stabilizers"] = {
        f"{links[j][0]}->{links[j][1]}": dict(
            pauli=stab[j].paulis.to_labels()[0], coeff=str(complex(stab[j].coeffs[0])),
            commutes_with_all_G=all(commutes(stab[j], g) for g in G.values()),
            commutes_with_all_n=all(commutes(stab[j], P({cq(s): "Z"})) for s in sites),
            contains_non_Z_on=sorted(int(q) for q, v in support(stab[j]).items() if v != {"Z"}))
        for j in vert}
    res["stabilizers_mutually_commute"] = all(
        commutes(stab[a], stab[b]) for a, b in itertools.combinations(vert, 2))
    # is the stabilizer group diagonal in ANY single-qubit product basis?
    grp = [None]
    for j in vert:
        grp = grp + [stab[j] if g is None else (g @ stab[j]).simplify() for g in grp]
    per_qubit = {}
    for g in grp[1:]:
        for q, v in support(g).items():
            per_qubit.setdefault(q, set()).update(v)
    conflict = {int(q): sorted(v) for q, v in per_qubit.items() if len(v) > 1}
    res["stabilizer_group_qubitwise_measurable"] = bool(not conflict)
    res["stabilizer_group_conflicting_qubits"] = conflict
    # with matter c-qubits read in Z and links in X (the Gauss/J^0 setting),
    # which stabilizer generators can still be read by choosing aux bases?
    gens_ok = []
    used = {}
    for j in vert:
        ok = True
        for q, v in support(stab[j]).items():
            ch = next(iter(v))
            if q % 2 == 0 and q < 2 * ns and ch != "Z":
                ok = False
            if q % 2 == 1 and q < 2 * ns:
                if used.get(q, ch) != ch:
                    ok = False
        if ok:
            for q, v in support(stab[j]).items():
                if q % 2 == 1 and q < 2 * ns:
                    used[q] = next(iter(v))
            gens_ok.append(f"{links[j][0]}->{links[j][1]}")
    res["generators_readable_alongside_Gauss_greedy"] = gens_ok
    res["G_and_J0_are_Z_type_on_matter_X_type_on_links"] = all(
        all((v == {"Z"} and q < 2 * ns) or (v == {"X"} and q >= 2 * ns)
            for q, v in support(g).items()) for g in G.values())
    return res


if __name__ == "__main__":
    OUT["part1_1p1D_Z2"] = part1()
    print(json.dumps(OUT["part1_1p1D_Z2"], indent=1))
    OUT["part2_2p1D_ZN_JW_snake"] = part2()
    print(json.dumps(OUT["part2_2p1D_ZN_JW_snake"], indent=1))
    OUT["part3_2p1D_Z2_Verstraete_Cirac"] = part3()
    print(json.dumps(OUT["part3_2p1D_Z2_Verstraete_Cirac"], indent=1))
    with open("data/round3_gauss_commutator.json", "w") as f:
        json.dump(OUT, f, indent=1)
    print("wrote data/round3_gauss_commutator.json")
