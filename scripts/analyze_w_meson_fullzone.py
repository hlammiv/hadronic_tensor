"""Wavepacket W^{00}(q0, q1) on the full staggered Brillouin zone, |q1| <= 2 pi
(candidate replacement for the wavepacket-tensor figure; referee item R1-05,
Dec 2026).

Same data, subtractions, one-sided transform, windows and style as
scripts/analyze_w_meson.py, which is left untouched.  The site-resolved
transform has period 4 pi in q1 (sites at x_n = n / 2), and
W_V(q1 + 2 pi) = W_S(q1) because (-1)^(n - c) = exp(-2 pi i x_n).  The older
figure stops at |q1| = pi, the midpoint of this zone.

Also printed and stored: the ridge peak heights across the zone, with and
without the one-point subtraction, and the largest change that subtraction
makes inside |q1| <= pi.

  PYTHONPATH=. .venv/bin/python scripts/analyze_w_meson_fullzone.py data/w_meson_ns50_k0.00_v3.npz --out PREFIX
writes PREFIX.pdf and PREFIX.json and refuses to overwrite either.
"""
import argparse
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from htensor import Z2Lattice, analysis
from htensor.analysis import onesided_ft

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paper_style import *  # noqa: F401,F403,E402

OI = ["#0072B2", "#D55E00", "#009E73", "#E69F00", "#CC79A7"]
p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("input", help="MPS production NPZ")
p.add_argument("--out", required=True, help="output prefix")
args = p.parse_args()
for ext in (".pdf", ".json"):
    if os.path.exists(args.out + ext):
        sys.exit(f"{args.out + ext} exists; not overwriting")

d = np.load(args.input)
ns, vc, k0 = int(d["ns"]), int(d["center"]), float(d["k0"])
lat = Z2Lattice(ns, pbc=True)
times = d["times"]
prod_wp = d["one_pt_wp"][:, :ns] * complex(d["insert_1pt_wp"])
prod_vac = d["one_pt_vac"][:, :ns] * complex(d["insert_1pt_vac"])
G = (d["corr_wp"][:, :ns] - prod_wp) - (d["corr_vac"][:, :ns] - prod_vac)
G_raw = d["corr_wp"][:, :ns] - d["corr_vac"][:, :ns]        # no one-point subtraction

x0 = analysis.ring_fold((np.arange(ns) - vc) / 2, lat.nx)
q0 = np.arange(-1.0, 6.001, 0.04)
ks = np.arange(-lat.nx, lat.nx + 1)                           # |q1| <= 2 pi
q1 = 2 * np.pi * ks / lat.nx
FACT = (0.75, 1.0, 1.5)
Ws = [onesided_ft(times, x0, G, q0, q1, f * times[-1] / 3, f * lat.nx / 6, 0.5, 0.5) for f in FACT]
W = Ws[1]
spread = np.ptp(np.stack(Ws), axis=0)
W_raw = onesided_ft(times, x0, G_raw, q0, q1, times[-1] / 3, lat.nx / 6, 0.5, 0.5)

# identity W_V(q1 + 2 pi) = W_S(q1)
sgn = (-1.0) ** (np.arange(ns) - vc)
WS = onesided_ft(times, x0, G * sgn[None, :], q0, q1, times[-1] / 3, lat.nx / 6, 0.5, 0.5)
ident = float(np.abs(W[:, lat.nx:] - WS[:, :lat.nx + 1]).max())

low = (q0 >= -0.2) & (q0 <= 1.0)
inside = np.abs(ks) <= lat.nx // 2
peak = float(W[:, inside].max())
rec = dict(input=args.input, k0=k0, identity_WV_shifted_minus_WS_max=ident,
           peak_inside_plotted_half=peak,
           onept_effect_inside_half_max_over_peak=float(np.abs(W_raw - W)[:, inside].max() / peak),
           onept_effect_inside_half_ridge_max_over_peak=float(np.abs(W_raw - W)[low][:, inside].max() / peak),
           ridge=[dict(k=int(k), q1=float(q1[j]), peak=float(W[low, j].max()), q0=float(q0[low][W[low, j].argmax()]),
                       peak_without_onept=float(W_raw[low, j].max()),
                       q0_without_onept=float(q0[low][W_raw[low, j].argmax()]))
                  for j, k in enumerate(ks)])
jmax = int(np.argmax(W[low].max(axis=0)))
rec["ridge_maximum"] = dict(q1=float(q1[jmax]), peak=float(W[low, jmax].max()))
print(json.dumps({k: v for k, v in rec.items() if k != "ridge"}, indent=1))
for r in rec["ridge"]:
    if r["k"] in (2, 5, 8, 12, 16, 20, 23, 25, -12, -16, -20, -25):
        print(f"  q1 = {r['q1']:+.3f}: peak {r['peak']:.3f} at q0 {r['q0']:.2f}; without one-point subtraction "
              f"{r['peak_without_onept']:.3f} at {r['q0_without_onept']:.2f}")

fig, (axL, axR) = plt.subplots(1, 2, figsize=(9.4, 3.8), constrained_layout=True,
                               gridspec_kw={"width_ratios": [1.05, 1]})
pm = axL.pcolormesh(q0, q1, W.T, cmap="Blues", shading="nearest",
                    vmin=0, vmax=np.percentile(W, 99.5), rasterized=True)
for s in (-np.pi, np.pi):
    axL.axhline(s, color="0.35", lw=0.7, ls="--")
axL.set_yticks([-2 * np.pi, -np.pi, 0, np.pi, 2 * np.pi])
axL.set_yticklabels([r"$-2\pi$", r"$-\pi$", r"$0$", r"$\pi$", r"$2\pi$"])
axL.set_xlabel(r"$q^0$")
axL.set_ylabel(r"$q^1$")
axL.set_title(rf"$W^{{00}}(q^0,q^1)$ meson packet, $k_0={k0:.2f}$", fontsize=10.5)
axL.grid(False)
fig.colorbar(pm, ax=axL, pad=0.02)

for i, k in enumerate([5, 12, 16, 20]):
    j = int(np.where(ks == k)[0][0])
    axR.fill_between(q0, W[:, j] - spread[:, j] / 2, W[:, j] + spread[:, j] / 2,
                     color=OI[i], alpha=0.22, lw=0)
    axR.plot(q0, W[:, j], color=OI[i], lw=1.8, label=rf"$q^1={q1[j]:.2f}$")
axR.axhline(0, color="0.4", lw=0.7)
axR.set_xlabel(r"$q^0$")
axR.set_ylabel(r"$W^{00}(q^0,q^1)$")
axR.legend(fontsize=8.5, framealpha=0.9)
axR.set_title("cuts; band = window systematic", fontsize=10.5)
fig.savefig(args.out + ".pdf", dpi=200)
json.dump(rec, open(args.out + ".json", "w"), indent=1)
print("wrote", args.out + ".pdf", args.out + ".json")
