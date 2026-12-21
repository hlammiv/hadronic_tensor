"""Optical conductivity of the vacuum at allowed lattice momenta, with a choice
of spatial window and of normalization (candidate replacement for the
conductivity figure; referee items R1-07, R1-15, R1-16, Dec 2026).

Same construction and style as scripts/kubo_conductivity.py, which is left
untouched.  Differences:

  * the input NPZ is an argument (the canonical data/w00_vac_ns50.npz, t <= 6,
    or the merged t <= 8 file of scripts/vacuum_tmax_compare.py);
  * --xwindow none uses no spatial window, which is exact at the allowed
    momenta 2 pi k / N_x; --xwindow production keeps sigma_x' = N_x / 6;
  * --norm kubo plots omega W^00 / (2 qhat^2), the zero-temperature Kubo
    conductivity for W the Wightman transform with measure dt dx;
    --norm ward plots omega W^00 / qhat^2, the quantity of the older figure;
  * it prints the peak heights, their spread, the largest difference between
    the three curves, the equal-time sum rule and the f-sum rule
        int dq0/2pi q0 W^00(q0, q1) = -(qhat^2 / 4) <h>,
    <h> = hopping energy per bond of the prepared vacuum.

  PYTHONPATH=. .venv/bin/python scripts/kubo_conductivity_allowedq.py INPUT.npz --out PREFIX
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
from htensor import gf_engine as gf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paper_style import *  # noqa: F401,F403,E402  (Computer Modern + OI palette)

OI = ["#0072B2", "#D55E00", "#009E73", "#E69F00"]
p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("input")
p.add_argument("--out", required=True, help="output prefix")
p.add_argument("--xwindow", choices=("none", "production"), default="none")
p.add_argument("--norm", choices=("kubo", "ward"), default="kubo")
args = p.parse_args()
for ext in (".pdf", ".json"):
    if os.path.exists(args.out + ext):
        sys.exit(f"{args.out + ext} exists; not overwriting")

d = np.load(args.input)
ns, vc = int(d["ns"]), int(d["vc"])
lat = Z2Lattice(ns, pbc=True)
times = d["times"]
c_conn = analysis.subtract(d["corr"], None, d["probe_1pt"], complex(d["insert_1pt"]))
x = analysis.ring_fold((np.arange(ns) - vc) / 2, lat.nx)
t_full, c_full = analysis.complete_time(analysis.CorrelatorGrid(times, x, c_conn))

q0 = np.arange(0.0, 5.501, 0.005)
ks = np.array([1, 2, 3])
q1 = 2 * np.pi * ks / lat.nx
qhat2 = 4 * np.sin(q1 / 4) ** 2
sigma_t = times[-1] / 3.0
sigma_x = lat.nx / 6.0 if args.xwindow == "production" else 1e9
half = 0.5 if args.norm == "kubo" else 1.0
FACT = (0.75, 1.0, 1.5)
Ws = np.stack([analysis.windowed_ft(t_full, x, c_full, q0, q1, f * sigma_t,
                                    f * sigma_x if args.xwindow == "production" else sigma_x).real
               for f in FACT])
W, spread = Ws[1], np.ptp(Ws, axis=0)
sig = half * q0[:, None] * W / qhat2[None, :]
band = half * q0[:, None] * spread / 2 / qhat2[None, :]

pk = sig.max(axis=0)
rec = dict(input=args.input, t_max=float(times[-1]), n_times=int(len(times)), xwindow=args.xwindow,
           norm=args.norm, sigma_t=float(sigma_t), q1=q1.tolist(),
           peak_height=pk.tolist(), peak_omega=q0[sig.argmax(axis=0)].tolist(),
           peak_spread_over_mean=float(np.ptp(pk) / pk.mean()),
           max_curve_difference_over_peak=float(np.abs(sig - sig[:, [1]]).max() / pk.mean()),
           peak_height_by_time_window={str(f): (half * q0[:, None] * Ws[i] / qhat2[None, :]).max(axis=0).tolist()
                                       for i, f in enumerate(FACT)})
if args.xwindow == "production":
    # the window averages qhat^2 over a Gaussian of variance 1 / sigma_x^2 in q1
    avg = 2 * (1 - np.cos(q1 / 2) * np.exp(-1 / (8 * sigma_x ** 2)))
    rec["window_bias_factor"] = (avg / qhat2).tolist()
    pk2 = pk * qhat2 / avg
    rec["peak_height_window_averaged_divisor"] = pk2.tolist()
    rec["peak_spread_window_averaged_divisor"] = float(np.ptp(pk2) / pk2.mean())

# sum rules, no spatial window, one full period of the discrete-time transform
dt = float(times[1] - times[0])
w = np.arange(-np.pi / dt, np.pi / dt, 0.002)
Wf = analysis.windowed_ft(t_full, x, c_full, w, q1, sigma_t, 1e9).real
S = np.array([np.sum(0.5 * np.exp(-1j * q * x) * c_conn[0]).real for q in q1])
m0 = Wf.sum(axis=0) * 0.002 / (2 * np.pi)
m1 = (w[:, None] * Wf).sum(axis=0) * 0.002 / (2 * np.pi)
lat8 = Z2Lattice(8, pbc=True)                       # the energy density is volume independent
sp8 = gf.GFSpace(lat8)
vac8 = gf.gf_vacuum_state(sp8, d["thetas"])
e_hop = float(np.vdot(vac8, gf.GFHamiltonian(sp8, 0.0, 0.0, float(d["eta"])).apply(vac8)).real / 8)
rec.update(equal_time_ratio=(m0 / S).tolist(), first_moment_over_qhat2=(m1 / qhat2).tolist(),
           hopping_energy_per_bond=e_hop, fsum_rhs=-e_hop / 4,
           fsum_ratio=(m1 / qhat2 / (-e_hop / 4)).tolist(),
           integral_re_sigma_kubo=(np.pi * m1 / qhat2).tolist(), fsum_rhs_sigma=-np.pi * e_hop / 4)
print(json.dumps(rec, indent=1))

fig, ax = plt.subplots(figsize=(5.2, 3.6), constrained_layout=True)
styles = ["-", (0, (5, 2)), (0, (1.2, 1.6))] if args.xwindow == "none" else ["-", "-", "-"]
for j, (k, q) in enumerate(zip(ks, q1)):
    ax.fill_between(q0, sig[:, j] - band[:, j], sig[:, j] + band[:, j], color=OI[j], alpha=0.2, lw=0)
    ax.plot(q0, sig[:, j], color=OI[j], lw=1.8, ls=styles[j],
            label=rf"$q^1 = 2\pi\cdot{k}/25 = {q:.2f}$")
ax.axvline(2.7451, color="0.35", lw=0.9, ls="--")
ax.text(2.70, ax.get_ylim()[1] * 0.95, r"$M$", color="0.25", fontsize=10, ha="right")
ax.set_xlabel(r"$\omega$")
ax.set_ylabel(r"$\mathrm{Re}\,\sigma(\omega) = \omega\, W^{00}/2(\hat q^1)^2$" if args.norm == "kubo"
              else r"$\mathrm{Re}\,\sigma(\omega) = \omega\, W^{00}/(2\sin(q^1/4))^2$")
ax.set_title(r"optical conductivity, $N_s=50$ vacuum (Ward-converted)", fontsize=11)
ax.legend(fontsize=9, framealpha=0.9)
fig.savefig(args.out + ".pdf", dpi=200)
json.dump(rec, open(args.out + ".json", "w"), indent=1)
print("wrote", args.out + ".pdf", args.out + ".json")
