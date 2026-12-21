"""Size of the rest-packet null in emulation (referee item R3-03 / R1-02 fix (i)).

The odd-in-q^1 part of the rest-packet tensor would vanish for a reflection-symmetric
packet.  The prepared rest packet is not reflection symmetric, so its odd part is the
non-boost background of the boost asymmetry.  This script gives its size, from the
stored noiseless N_s = 50 MPS correlators only (no simulation, a few seconds):

  (A) emulation configuration of Sec. V.2: complex G, 17 times t = 0..8, one-sided
      transform, sigma_t = 8/3, sigma_x' = N_x/6, with the 0.75 / 1 / 1.5 window scan;
  (B) hardware configuration of Sec. VII.2: Re G, times 0, 0.5, 1, 1.5, 2, 3,
      sigma_t = 1.5, sigma_x' = N_x/2, with and without the published site mask
      (the transform of scripts/hw_w00_coarse.py and scripts/reproj_fraction_kingston.py).

In both, A_rest is the matched filter of htensor.asymmetry (wedge 0 <= q0 <= 2.5): the
least-squares amplitude of the rest-packet odd map along the boosted-packet odd map, so
A = 1 is the emulated boost asymmetry.  The norm ratio is |odd W_rest| / |odd W_boost|
on the same wedge, and odd/peak is max|odd W| over the wedge divided by max W there.

  PYTHONPATH=. .venv/bin/python scripts/rest_packet_null_ns50.py
writes data/rest_packet_null_ns50.json (refuses to overwrite).
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, ".")
from htensor import analysis, asymmetry  # noqa: E402
from htensor.lattice import Z2Lattice  # noqa: E402

OUT = "data/rest_packet_null_ns50.json"
if os.path.exists(OUT):
    sys.exit(f"{OUT} exists; not overwriting")

NS, VC = 50, 24
lat = Z2Lattice(NS, pbc=True)


def load(tag):
    d = np.load(f"data/w_meson_ns50_{tag}_v3.npz")
    g_vac = analysis.subtract(d["corr_vac"], None, d["one_pt_vac"], complex(d["insert_1pt_vac"]))[:, :NS]
    g_wp = analysis.subtract(d["corr_wp"], None, d["one_pt_wp"], complex(d["insert_1pt_wp"]))[:, :NS]
    return d["times"], g_wp - g_vac


t_all, G_rest = load("k0.00")
_, G_boost = load("k1.26")
x0 = analysis.ring_fold((np.arange(NS) - VC) / 2, lat.nx)
q0 = np.arange(-1.0, 6.001, 0.04)
q1 = 2 * np.pi * np.arange(-(lat.nx // 2), lat.nx // 2 + 1) / lat.nx
reg = asymmetry.region_mask(q0)


def summary(W_rest, W_boost):
    o_r, o_b = asymmetry.odd(W_rest)[reg], asymmetry.odd(W_boost)[reg]
    return dict(A_rest=asymmetry.amplitude(W_rest, W_boost, q0),
                norm_ratio=float(np.linalg.norm(o_r) / np.linalg.norm(o_b)),
                odd_over_peak_rest=float(np.abs(o_r).max() / np.abs(W_rest[reg]).max()),
                odd_over_peak_boost=float(np.abs(o_b).max() / np.abs(W_boost[reg]).max()),
                overlap=float((o_r * o_b).sum() / np.linalg.norm(o_r) / np.linalg.norm(o_b)))


res = {"wedge_q0": list(asymmetry.WEDGE), "inputs": ["data/w_meson_ns50_k0.00_v3.npz", "data/w_meson_ns50_k1.26_v3.npz"]}

# ---- (A) emulation configuration
A = {}
for f in (0.75, 1.0, 1.5):
    W = [analysis.onesided_ft(t_all, x0, G, q0, q1, f * t_all[-1] / 3, f * lat.nx / 6, 0.5, 0.5)
         for G in (G_rest, G_boost)]
    A[f"window_x{f}"] = summary(*W)
    if f == 1.0:
        for tag, Wc in (("k0.00", W[0]), ("k1.26", W[1])):   # same transform as the stored figure maps
            st = np.load(f"data/w_meson_ns50_{tag}_v3_W.npz")
            A[f"reproduces_stored_W_{tag}"] = float(np.abs(Wc - st["W"].real).max())
res["emulation_t8"] = A

# ---- (B) hardware configuration
TIER3 = {0.5: "data/hw/job_tier3k_T05MERGED.npz", 1.0: "data/hw/job_tier3i_T10RZZ.npz",
         1.5: "data/hw/job_tier3h_T15RZZ.npz", 2.0: "data/hw/job_tier3f_T20RZZ.npz",
         3.0: "data/hw/job_tier3g_T30RZZ.npz"}
times = np.array([0.0] + sorted(TIER3))
mask = [np.ones(NS, bool)]
for t in sorted(TIER3):
    d = np.load(TIER3[t])
    bet, kap = np.asarray(d["beta_v"][0]).real, np.asarray(d["kappa_v"][0]).real
    mask.append((kap > 0.05) & (np.abs(bet) > 0.01))
mask = np.array(mask)
ti = [int(np.argmin(np.abs(t_all - t))) for t in times]
sig_x = lat.nx / 2.0


def onesided(G, msk, sig_t):
    wt = analysis.time_window(times, sig_t, "gauss").copy()
    wt[0] *= 0.5
    wx = np.exp(-x0 ** 2 / (2 * sig_x ** 2))[None, :] * msk
    et = np.exp(1j * np.outer(q0, times))
    ex = np.exp(-1j * np.outer(x0, q1))
    return 2 * np.real(0.5 * 0.5 * (et @ ((wt[:, None] * wx) * G) @ ex))


pub = np.load("data/hw_w00_coarse_t3.npz")
B = {"masked_site_slices": int((~mask).sum()),
     "reproduces_published_W_ref": float(np.abs(onesided(G_boost[ti].real, mask, 1.5) - pub["W_ref"]).max())}
for label, m in (("published_mask", mask), ("no_mask", np.ones_like(mask))):
    B[label] = {f"sigma_t_{st:g}": summary(onesided(G_rest[ti].real, m, st), onesided(G_boost[ti].real, m, st))
                for st in (1.125, 1.5, 2.25)}
# the mask alone, applied to a reflection-symmetrized boosted map, is not a null: report the
# odd part that the published mask induces on the rest packet relative to no mask
B["A_rest_mask_minus_nomask_sigma_t_1.5"] = (B["published_mask"]["sigma_t_1.5"]["A_rest"]
                                              - B["no_mask"]["sigma_t_1.5"]["A_rest"])
res["hardware_config_t3"] = B

json.dump(res, open(OUT, "w"), indent=1)
print(json.dumps(res, indent=1))
