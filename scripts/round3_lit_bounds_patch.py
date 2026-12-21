"""Round 3, TF-10: what the Gauss-law patch costs in shots.

Reads the equal-time bitstrings of the S(q) job (data/hw/sq_bits_kingston.npz,
30000 shots, preparation-only circuit, N_s = 50) and reports, for a patch of
m = 2w+1 contiguous Gauss-law checks,

  * the acceptance at the paper's centre (site 24) and its mean and spread
    over all 50 centres,
  * the product of the single-check pass probabilities of the same checks
    (what independent checks would give),
  * the decay rate per added check, from a fit of log(acceptance) against m,
  * the connected correlation of neighbouring check outcomes.

Selection as in scripts/reanalysis_hwonly_corr.py (gauss_col).  Read-only.

  PYTHONPATH=. .venv/bin/python scripts/round3_lit_bounds_patch.py

Output: data/round3_lit_bounds_patch.json
"""
import json

import numpy as np

from htensor import Z2Lattice

NS, VC = 50, 24
lat = Z2Lattice(NS, pbc=True)
bits = np.load("data/hw/sq_bits_kingston.npz")["bits"].astype(np.int8)
G = np.stack([(-1) ** n * (1 - 2 * bits[:, lat.site_qubit(n)])
              * (1 - 2 * bits[:, lat.link_qubit((n - 1) % NS)])
              * (1 - 2 * bits[:, lat.link_qubit(n)]) for n in range(NS)], axis=1)
ok = G > 0                                   # (shots, 50)
p1 = ok.mean(0)
out = {"shots": int(len(bits)), "mean_G": float(G.mean()),
       "single_check_pass_mean": float(p1.mean()),
       "single_check_pass_min_max": [float(p1.min()), float(p1.max())],
       "all_50_pass": int(ok.all(1).sum()),
       "failed_checks_per_shot_mean": float((~ok).sum(1).mean()),
       "failed_checks_per_shot_min": int((~ok).sum(1).min()), "patches": {}}
print(f"shots {len(bits)}, <G> = {G.mean():.4f}, single-check pass {p1.mean():.4f} "
      f"[{p1.min():.3f}, {p1.max():.3f}], all 50 pass: {ok.all(1).sum()}, "
      f"failed checks per shot: mean {(~ok).sum(1).mean():.2f}, min {(~ok).sum(1).min()}")
ms, acc_mean = [], []
for m in range(1, 16):
    acc, prod = [], []
    for c in range(NS):
        idx = [(c - (m - 1) // 2 + i) % NS for i in range(m)]
        acc.append(ok[:, idx].all(1).mean())
        prod.append(np.prod(p1[idx]))
    acc, prod = np.array(acc), np.array(prod)
    rec = dict(checks=m, acceptance_mean_over_centres=float(acc.mean()),
               acceptance_min=float(acc.min()), acceptance_max=float(acc.max()),
               independent_product_mean=float(prod.mean()),
               ratio_to_independent=float(acc.mean() / prod.mean()))
    if m % 2 == 1:
        w = (m - 1) // 2
        idx = list(range(VC - w, VC + w + 1))
        rec["w"] = w
        rec["kept_at_centre_24"] = int(ok[:, idx].all(1).sum())
        rec["independent_product_at_centre_24"] = float(np.prod(p1[idx]))
    out["patches"][str(m)] = rec
    ms.append(m)
    acc_mean.append(acc.mean())
    extra = f"  kept at site 24: {rec['kept_at_centre_24']}" if m % 2 else ""
    print(f"  m = {m:2d}: acceptance {acc.mean():.4f} [{acc.min():.4f}, {acc.max():.4f}]  "
          f"independent {prod.mean():.4f}  ratio {acc.mean()/prod.mean():.3f}{extra}")
sl, ic = np.polyfit(ms, np.log(acc_mean), 1)
out["fit_log_acceptance"] = dict(rate_per_check=float(np.exp(sl)), prefactor=float(np.exp(ic)),
                                 extrapolated_50_checks=float(np.exp(ic + 50 * sl)))
# neighbour correlations of check outcomes
g = G.astype(float)
c1 = np.mean([np.mean(g[:, n] * g[:, (n + 1) % NS]) - g[:, n].mean() * g[:, (n + 1) % NS].mean()
              for n in range(NS)])
c2 = np.mean([np.mean(g[:, n] * g[:, (n + 2) % NS]) - g[:, n].mean() * g[:, (n + 2) % NS].mean()
              for n in range(NS)])
out["connected_GG_distance_1"] = float(c1)
out["connected_GG_distance_2"] = float(c2)
print(f"fit: acceptance ~ {np.exp(ic):.3f} x {np.exp(sl):.4f}^m; extrapolated to 50 checks "
      f"{np.exp(ic + 50*sl):.2e}; connected <G G> at distance 1: {c1:+.4f}, 2: {c2:+.4f}")
json.dump(out, open("data/round3_lit_bounds_patch.json", "w"), indent=1)
print("wrote data/round3_lit_bounds_patch.json")
