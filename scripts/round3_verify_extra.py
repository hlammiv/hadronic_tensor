"""Round-3 verifier, extra checks (uses scripts/round3_verify_derivation.py):
 1. Verstraete-Cirac stabilizer group of data/round3_gauss_commutator.json:
    rank of the largest subgroup readable qubit-wise with matter in Z and
    links in X.
 2. Excess bare pair number of M, M', M*_+- (N_s = 14).
 3. g2 dependence of exact-minus-model for the lowest S = -1 and S = +1
    P = 0 levels at two volumes (N_s = 14, 18).
Output: data/round3_verify_extra.json
"""
import importlib.util
import itertools
import json
import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "3")
os.environ["VERIFY_OUT"] = "/dev/null/none"
import numpy as np
import scipy.sparse.linalg as spla

spec = importlib.util.spec_from_file_location("vd", "scripts/round3_verify_derivation.py")
vd = importlib.util.module_from_spec(spec)
sys.argv = [sys.argv[0]]
spec.loader.exec_module(vd)
OUT = {}

# ---- 1
d = json.load(open("data/round3_gauss_commutator.json"))["part3_2p1D_Z2_Verstraete_Cirac"]
gens = [s["pauli"][::-1] for s in d["stabilizers"].values()]       # index = qubit
nq = len(gens[0])
MUL = {("I", "I"): "I", ("X", "X"): "I", ("Y", "Y"): "I", ("Z", "Z"): "I"}
for a, b, c in (("X", "Y", "Z"), ("Y", "Z", "X"), ("Z", "X", "Y")):
    MUL[(a, b)] = c; MUL[(b, a)] = c
for p in "XYZ":
    MUL[("I", p)] = p; MUL[(p, "I")] = p


def mul(a, b):
    return "".join(MUL[(x, y)] for x, y in zip(a, b))


group = {}
for bits in itertools.product((0, 1), repeat=len(gens)):
    if not any(bits):
        continue
    g = "I" * nq
    for b, s in zip(bits, gens):
        if b:
            g = mul(g, s)
    group[bits] = g
fixed = {q: "Z" for q in range(0, 12, 2)}
fixed.update({q: "X" for q in range(12, nq)})


def compatible(els):
    basis = dict(fixed)
    for e in els:
        for q, p in enumerate(e):
            if p == "I":
                continue
            if basis.setdefault(q, p) != p:
                return False
    return True


def rank(keys):
    M = np.array(keys) % 2
    r = 0
    M = M.copy()
    for c in range(M.shape[1]):
        piv = [i for i in range(r, M.shape[0]) if M[i, c]]
        if not piv:
            continue
        M[[r, piv[0]]] = M[[piv[0], r]]
        for i in range(M.shape[0]):
            if i != r and M[i, c]:
                M[i] ^= M[r]
        r += 1
    return r


best = (0, None)
keys = list(group)
for n in range(1, len(keys) + 1):
    for sub in itertools.combinations(keys, n):
        if compatible([group[k] for k in sub]):
            rk = rank(list(sub))
            if rk > best[0]:
                best = (rk, [group[k] for k in sub])
OUT["VC_readable_subgroup"] = {"generators": gens, "max_rank_readable_with_matter_Z_links_X": best[0],
                               "elements": best[1],
                               "single_generators_compatible": [compatible([g]) for g in gens]}
print("VC:", OUT["VC_readable_subgroup"], flush=True)

# ---- 2
Sx = vd.Sector(14)
H = Sx.H()
vals, vecs = np.linalg.eigh(H.toarray())
vals, vecs = vals[:60], vecs[:, :60]
V, (sS, sT, sR) = vd.resolve(vals, vecs, [Sx.S(), Sx.T2(), Sx.R()])
npair = Sx.occ[0::2].sum(axis=0)
nflip = (Sx.sigx > 0).sum(axis=0)
rows = []
for i in range(60):
    if abs(sT[i] / sT[0] - 1) < 1e-6:
        w = abs(V[:, i]) ** 2
        rows.append({"gap": float(vals[i] - vals[0]), "S": float((sS[i] / sS[0]).real),
                     "excess_pairs": float(w @ npair - abs(V[:, 0]) ** 2 @ npair),
                     "excess_flipped_links": float(w @ nflip - abs(V[:, 0]) ** 2 @ nflip)})
OUT["excess_pairs_ns14"] = rows[:8]
print("excess pairs ns14:", [(round(r["gap"], 5), round(r["S"]), round(r["excess_pairs"], 3), round(r["excess_flipped_links"], 3)) for r in rows[:8]], flush=True)

# ---- 3
scan = []
for g2 in (0.3, 0.5, 1.1, 1.5):
    sig = g2 * (vd.M0 ** 2 / (vd.M0 ** 2 + vd.ETA ** 2)) ** 0.125
    mo = vd.two_body(np.pi, vd.M0, g2, vd.ETA, sig, rmax=401, nlev=1)[0][0]
    me = vd.two_body(0.0, vd.M0, g2, vd.ETA, sig, rmax=401, nlev=1)[0][0]
    row = {"g2": g2, "model_S_odd": float(mo), "model_S_even": float(me)}
    for ns in (14, 18):
        Sx = vd.Sector(ns, vd.M0, g2, vd.ETA)
        H = Sx.H()
        nev = 2 * ns + 8
        w, U = spla.eigsh(H, k=nev, which="SA", tol=1e-11, ncv=4 * nev)
        o = np.argsort(w); w, U = w[o], U[:, o]
        Vv, (sS, sT, sR) = vd.resolve(w, U, [Sx.S(), Sx.T2(), Sx.R()])
        p0 = [i for i in range(nev) if abs(sT[i] / sT[0] - 1) < 1e-6 and i > 0]
        # exclude the other-holonomy vacuum: large mean sigma^x
        sx = [float(abs(Vv[:, i]) ** 2 @ Sx.sigx.mean(axis=0)) for i in p0]
        sx0 = float(abs(Vv[:, 0]) ** 2 @ Sx.sigx.mean(axis=0))
        odd = [w[i] - w[0] for i, s in zip(p0, sx) if (sS[i] / sS[0]).real < 0 and s * sx0 > 0]
        even = [w[i] - w[0] for i, s in zip(p0, sx) if (sS[i] / sS[0]).real > 0 and s * sx0 > 0]
        row[f"exact_S_odd_ns{ns}"] = float(odd[0])
        row[f"exact_S_even_ns{ns}"] = float(even[0])
        row[f"resid_odd_over_g2sq_ns{ns}"] = float((odd[0] - mo) / g2 ** 2)
        row[f"resid_even_over_g2sq_ns{ns}"] = float((even[0] - me) / g2 ** 2)
    scan.append(row)
    print(row, flush=True)
OUT["g2_scan"] = scan
json.dump(OUT, open("data/round3_verify_extra.json", "w"), indent=1)
