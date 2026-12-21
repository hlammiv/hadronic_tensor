"""Round 3 verifier (citation checker): independent recomputation of the
TF-8 three-step Trotter numbers, the TF-10 patch acceptance (including a
direct test of the m = 50 extrapolation at m up to 30), and the TF-7
dispersion derivatives.  Read-only on all earlier data.

  PYTHONPATH=. .venv/bin/python scripts/round3_verify_lit_bounds.py
Output: data/round3_verify_lit_bounds.json
"""
import json
import numpy as np
from scipy.optimize import brentq

out = {}
# ---------------------------------------------------------------- TF-8
def conn(d, c="corr", o="one_pt", i="insert_1pt"):
    return d[c] - d[o] * complex(d[i])
a = np.load("data/sysscan_chiscanB_anchor.npz")
b = np.load("data/sysscan_chiscanA_dt025_rest.npz")
p = np.load("data/w_meson_ns50_k0.00_v3.npz")
G5, G25 = conn(a), conn(b)
G1 = conn(p, "corr_wp", "one_pt_wp", "insert_1pt_wp")[:13, :50]
assert np.allclose(a["times"], p["times"][:13]) and np.allclose(a["times"], b["times"])
s = np.abs(G5).max()
rms = lambda x: float(np.sqrt(np.mean(np.abs(x) ** 2)) / s)
mx = lambda x: float(np.abs(x).max() / s)
t8 = {"scale": float(s), "dt": [float(a["dt"]), float(b["dt"]), float(p["dt_target"])],
      "trunc": [float(a["trunc"]), float(b["trunc"]), float(p["trunc"])],
      "t0_slice_diff_anchor_vs_prod": mx(G5[0] - G1[0]),
      "t0_slice_diff_anchor_vs_dt025": mx(G5[0] - G25[0])}
d = {"0.5-0.25": G5 - G25, "0.5-0.1": G5 - G1, "0.25-0.1": G25 - G1}
fac = {"0.5-0.25": 0.25 / (0.25 - 0.0625), "0.5-0.1": 0.25 / (0.25 - 0.01), "0.25-0.1": 0.25 / (0.0625 - 0.01)}
t8["pair_rms"] = {k: rms(v) for k, v in d.items()}
t8["pair_max"] = {k: mx(v) for k, v in d.items()}
t8["est_rms_at_0.5"] = {k: fac[k] * rms(v) for k, v in d.items()}
t8["est_max_at_0.5"] = {k: fac[k] * mx(v) for k, v in d.items()}
# pointwise error fields (h^2 only) from each pair, and their rms: these are
# the honest pairwise fields, as opposed to scaling an rms
t8["pointwise_h2_err_at_0.1_from_0.25_0.1"] = dict(rms=rms(d["0.25-0.1"] * 0.01 / 0.0525), max=mx(d["0.25-0.1"] * 0.01 / 0.0525))
ratio = t8["pair_rms"]["0.5-0.25"] / t8["pair_rms"]["0.25-0.1"]
t8["order"] = float(brentq(lambda q: (0.5 ** q - 0.25 ** q) / (0.25 ** q - 0.1 ** q) - ratio, 0.5, 6))
A = np.linalg.inv(np.array([[1, h ** 2, h ** 4] for h in (0.5, 0.25, 0.1)]))
c2 = A[1, 0] * G5 + A[1, 1] * G25 + A[1, 2] * G1
c4 = A[2, 0] * G5 + A[2, 1] * G25 + A[2, 2] * G1
for h in (0.5, 0.25, 0.1):
    e = c2 * h ** 2 + c4 * h ** 4
    t8[f"three_step_err_h{h}"] = dict(rms=rms(e), max=mx(e), h4_rms=rms(c4 * h ** 4))
# rms restricted to the sites that carry signal (|x - 24| <= 5 staggered sites)
sl = slice(19, 30)
t8["three_step_err_h0.5_rms_central11"] = float(np.sqrt(np.mean(np.abs((c2 * .25 + c4 * .0625)[:, sl]) ** 2)) / s)
t8["three_step_err_h0.1_rms_central11"] = float(np.sqrt(np.mean(np.abs((c2 * .01 + c4 * 1e-4)[:, sl]) ** 2)) / s)
# by time slice: max error at 0.5
t8["three_step_err_h0.5_max_by_time"] = [float(np.abs((c2 * .25 + c4 * .0625)[i]).max() / s) for i in range(13)]
t8["three_step_err_h0.1_max_by_time"] = [float(np.abs((c2 * .01 + c4 * 1e-4)[i]).max() / s) for i in range(13)]
eb = np.load("data/error_budget.npz")
t8["error_budget_rows"] = {str(t): [float(x) for x in r] for t, r in zip(eb["tags"], eb["rows"])}
out["TF8"] = t8

# ---------------------------------------------------------------- TF-10
from htensor import Z2Lattice
NS = 50
lat = Z2Lattice(NS, pbc=True)
bits = np.load("data/hw/sq_bits_kingston.npz")["bits"].astype(np.int8)
G = np.stack([(-1) ** n * (1 - 2 * bits[:, lat.site_qubit(n)]) * (1 - 2 * bits[:, lat.link_qubit((n - 1) % NS)])
              * (1 - 2 * bits[:, lat.link_qubit(n)]) for n in range(NS)], axis=1)
ok = G > 0
p1 = ok.mean(0)
pt = {"shots": int(len(bits)), "p1_mean": float(p1.mean()), "p1_geomean": float(np.exp(np.log(p1).mean())),
      "prod_all_p1": float(np.prod(p1)), "p1_mean_pow50": float(p1.mean() ** 50),
      "all50_pass": int(ok.all(1).sum()),
      "min_failed": int((~ok).sum(1).min()),
      "hist_failed": np.bincount((~ok).sum(1), minlength=51)[:20].tolist()}
acc, kept = [], []
for m in range(1, 41):
    n_kept = [int(ok[:, [(c + i) % NS for i in range(m)]].all(1).sum()) for c in range(NS)]
    acc.append(float(np.mean(n_kept)) / len(bits)); kept.append(int(np.sum(n_kept)))
pt["acc_mean"] = acc
pt["kept_total_over_50_centres"] = kept
pt["step_ratio"] = [acc[i + 1] / acc[i] if acc[i] > 0 else None for i in range(39)]
for lo, hi in ((1, 15), (5, 15), (10, 25), (15, 30)):
    ms = np.arange(lo, hi + 1)
    y = np.array(acc[lo - 1:hi])
    if (y > 0).all():
        sl_, ic = np.polyfit(ms, np.log(y), 1)
        pt[f"fit_{lo}_{hi}"] = dict(rate=float(np.exp(sl_)), pref=float(np.exp(ic)), extrap50=float(np.exp(ic + 50 * sl_)))
for w in (1, 2, 3):
    idx = list(range(24 - w, 24 + w + 1))
    pt[f"kept_centre24_w{w}"] = int(ok[:, idx].all(1).sum())
g = G.astype(float)
pt["conn_GG_1"] = float(np.mean([np.mean(g[:, n] * g[:, (n + 1) % NS]) - g[:, n].mean() * g[:, (n + 1) % NS].mean() for n in range(NS)]))
pt["conn_GG_2"] = float(np.mean([np.mean(g[:, n] * g[:, (n + 2) % NS]) - g[:, n].mean() * g[:, (n + 2) % NS].mean() for n in range(NS)]))
# Markov (nearest-neighbour) model: P(all 50 pass on a ring) from pair statistics
pp = np.array([np.mean(ok[:, n] & ok[:, (n + 1) % NS]) for n in range(NS)])
cond = pp / p1                                 # P(n+1 ok | n ok)
pt["markov_ring_all50"] = float(np.prod(cond))  # ring: product of conditionals
pt["markov_cond_geomean"] = float(np.exp(np.log(cond).mean()))
out["TF10"] = pt

# ---------------------------------------------------------------- TF-7
VOLS = (8, 10, 12, 14, 16, 18, 20)
unf = {}
for ns in VOLS:
    dd = np.load(f"data/deep_levels_ns{ns}.npz")
    L = ns // 2
    for j in range(L // 2 + 1):
        k = 2 * np.pi * j / L
        sec = sorted(x for x, q in zip(dd["gaps"], dd["phases"]) if abs(np.angle(np.exp(1j * (q - k)))) < 1e-4 and x > 0.1)
        unf.setdefault(round(k, 9), []).append((ns, sec[0]))
        unf.setdefault(round(2 * np.pi - k, 9), []).append((ns, sec[1]))
kk = np.array(sorted(unf)); ee = np.array([max(unf[k])[1] for k in kk])
res = {}
for nc in (8, 10, 12, 14):
    m = np.arange(nc)
    coef = np.linalg.lstsq(np.cos(np.outer(kk / 2, m)), ee, rcond=None)[0]
    dE = lambda u: -(np.sin(np.multiply.outer(np.asarray(u, float), m) / 2) * (m / 2)) @ coef
    d2E = lambda u: -(np.cos(np.multiply.outer(np.asarray(u, float), m) / 2) * (m / 2) ** 2) @ coef
    ug = np.linspace(0, 2 * np.pi, 20001); v = np.abs(dE(ug))
    res[nc] = dict(vmax=float(v.max()), u_at=float(ug[v.argmax()]), vmax_lower=float(v[ug <= np.pi].max()),
                   Epp0=float(d2E(0.0)), Ep_k0=float(dE(2 * np.pi / 5)), Epp_k0=float(d2E(2 * np.pi / 5)),
                   resid=float(np.abs(np.cos(np.outer(kk / 2, m)) @ coef - ee).max()))
# volume dependence of the levels used: spread of the same momentum over volumes
spread = {f"{k:.4f}": float(max(e for _, e in v) - min(e for _, e in v)) for k, v in unf.items() if len(v) > 1}
# finite-difference velocity straight from the largest-volume levels
ns = 20; dd = np.load("data/deep_levels_ns20.npz"); L = 10
lev = []
for j in range(L // 2 + 1):
    k = 2 * np.pi * j / L
    sec = sorted(x for x, q in zip(dd["gaps"], dd["phases"]) if abs(np.angle(np.exp(1j * (q - k)))) < 1e-4 and x > 0.1)
    lev.append((k, sec[0])); lev.append((2 * np.pi - k, sec[1]))
lev = sorted(set(lev)); ku = np.array([x for x, _ in lev]); eu = np.array([y for _, y in lev])
fd = np.diff(eu) / np.diff(ku)
out["TF7"] = dict(n_levels=len(kk), fits=res, same_k_volume_spread_max=max(spread.values()) if spread else None,
                  ns20_u=ku.tolist(), ns20_E=eu.tolist(), ns20_fd_velocity=fd.tolist())
def tb(v, Epp, n, L, sx=0.75):
    f = lambda t: abs(v) * t + n * np.sqrt(sx ** 2 + (Epp / (2 * sx) * t) ** 2) - L
    return float(brentq(f, 0, 1e5)) if f(0) < 0 else 0.0
r12 = res[12]
out["TF7"]["bounds_nx25"] = {f"n{n}": dict(rest_front=tb(r12["vmax"], r12["Epp0"], n, 12.5), boost_front=tb(r12["vmax"], r12["Epp_k0"], n, 12.5),
                                           rest_packet=tb(0, r12["Epp0"], n, 12.5), boost_packet=tb(r12["Ep_k0"], r12["Epp_k0"], n, 12.5)) for n in (1, 2, 3)}
out["TF7"]["bounds_nx5"] = {f"n{n}": dict(rest_front=tb(r12["vmax"], r12["Epp0"], n, 2.5), boost_front=tb(r12["vmax"], r12["Epp_k0"], n, 2.5)) for n in (1, 2, 3)}
json.dump(out, open("data/round3_verify_lit_bounds.json", "w"), indent=1)
print(json.dumps(out, indent=1))
