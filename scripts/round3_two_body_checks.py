"""Round 3, items TD-9 and TD-14: three small checks of the two-kink model of
scripts/round3_two_body.py (the functions eps and two_kink are copied from
there so that this file runs in a second).

  boundary   the two zero-T2-momentum ends of the model differ only in the
             boundary condition at r = 0.  With f(n) the Fourier coefficients
             of omega(q; p = 0) = 2 eps(q), K_d = f(|r - r'|), K_s = f(r + r')
             and U = diag((-1)^((r-1)/2)):
                 H_{p=0}  = K_d - K_s + sigma r          (odd image, S = +1, M')
                 H_{p=pi} = U (K_d + K_s + sigma r) U    (even image, S = -1, M)
  airy       the weak-confinement closed form
                 E = 2 m0 + (sigma^2 eta^2 / m0)^(1/3) z
             (z: zeros of -Ai' for S = -1, of -Ai for S = +1) evaluated at the
             five coupling points, against the lattice two-kink levels: how far
             each point is from the regime where the closed form applies.
  closed     the second-order strong-coupling band in the paper's notation,
             E_M(k) = D + 4 t - 2 t cos(k/2), E_M'(k) = D + 4 t + 2 t cos(k/2),
             D = 2 m0 + g2, t = eta^2 / (4 D), against the exact band of
             data/deep_levels[_tag]_ns20.npz, as a function of T2 momentum k.

Output: data/round3_two_body_checks.json.

  PYTHONPATH=. .venv/bin/python scripts/round3_two_body_checks.py
"""
import json

import numpy as np
from scipy.special import ai_zeros

COUPLINGS = {"production": (0.7, 1.1, 1.3), "dhk": (1.0, 0.6, 1.0),
             "cgkel": (0.1, 2.0, 1.0), "cgkinA": (0.1, 0.4, 1.0),
             "cgkinB": (0.2, 0.4, 1.0)}
TAGS = {"production": "", "dhk": "_dhk", "cgkel": "_cgkel",
        "cgkinA": "_cgkinA", "cgkinB": "_cgkinB"}


def eps(k, m0, eta):
    return np.sqrt(m0 ** 2 + eta ** 2 * np.sin(k) ** 2)


def sbar(m0, eta):
    return (m0 ** 2 / (m0 ** 2 + eta ** 2)) ** 0.125


def fourier(p, m0, eta, nq=16384):
    q = 2 * np.pi * np.arange(nq) / nq
    return np.fft.fft(eps(p / 2 + q, m0, eta) + eps(p / 2 - q, m0, eta)).real / nq


def two_kink(p, m0, eta, sigma, rmax=201, nlev=6):
    f = fourier(p, m0, eta)
    r = np.arange(1, rmax + 1, 2)
    K = f[np.abs(r[:, None] - r[None, :])] - f[r[:, None] + r[None, :]]
    return np.linalg.eigvalsh(K + np.diag(sigma * r))[:nlev]


OUT = {}

# ---------------------------------------------------------------- boundary
m0, g2, eta = COUPLINGS["production"]
sig = g2 * sbar(m0, eta)
r = np.arange(1, 202, 2)
f0 = fourier(0.0, m0, eta)
fpi = fourier(np.pi, m0, eta)
Kd = f0[np.abs(r[:, None] - r[None, :])]
Ks = f0[r[:, None] + r[None, :]]
U = np.diag((-1.0) ** ((r - 1) // 2))
V = np.diag(sig * r)
H0 = Kd - Ks + V
Hpi = fpi[np.abs(r[:, None] - r[None, :])] - fpi[r[:, None] + r[None, :]] + V
OUT["boundary"] = dict(
    note="max-norm of H_{p=pi} - U (K_d + K_s + sigma r) U and of the odd "
         "Fourier coefficients of omega; production couplings, r <= 201",
    identity_residual=float(np.abs(Hpi - U @ (Kd + Ks + V) @ U).max()),
    odd_harmonics_max=float(np.abs(f0[1:400:2]).max()),
    levels_even_image_S_odd=np.linalg.eigvalsh(Kd + Ks + V)[:4].round(6).tolist(),
    levels_odd_image_S_even=np.linalg.eigvalsh(H0)[:4].round(6).tolist())
print("boundary:", OUT["boundary"])

# -------------------------------------------------------------------- airy
a_zeros, ap_zeros, _, _ = ai_zeros(3)
OUT["airy"] = {"note": "lambda = sigma eta / m0^2 measures the distance from "
                       "the non-relativistic regime (lambda << 1)"}
for tag, (m0, g2, eta) in COUPLINGS.items():
    sig = g2 * sbar(m0, eta)
    sc = (sig ** 2 * eta ** 2 / m0) ** (1 / 3)
    OUT["airy"][tag] = dict(
        sigma=round(sig, 6), scale=round(sc, 6), lam=round(sig * eta / m0 ** 2, 4),
        airy_S_odd=(2 * m0 - sc * ap_zeros).round(4).tolist(),
        model_S_odd=two_kink(np.pi, m0, eta, sig, nlev=3).round(4).tolist(),
        airy_S_even=(2 * m0 - sc * a_zeros).round(4).tolist(),
        model_S_even=two_kink(0.0, m0, eta, sig, nlev=3).round(4).tolist())
    print("airy", tag, OUT["airy"][tag])

# ------------------------------------------------------------------ closed
OUT["closed"] = {"note": "T2 momentum k = 2 pi j / N_x, N_s = 20; exact E_M(k), "
                         "E_M'(k) against the second-order strong-coupling form"}
for tag, (m0, g2, eta) in COUPLINGS.items():
    d = np.load(f"data/deep_levels{TAGS[tag]}_ns20.npz")
    g, ph = d["gaps"], d["phases"]
    nx = 10
    j = np.rint(ph * nx / (2 * np.pi)).astype(int) % nx
    D = 2 * m0 + g2
    t = eta ** 2 / (4 * D)
    rows = []
    for jj in range(nx // 2 + 1):
        lv = np.sort(g[(j == jj) & (g > 1e-9)])
        k = 2 * np.pi * jj / nx
        rows.append(dict(j=jj, E_M=round(float(lv[0]), 6), E_Mp=round(float(lv[1]), 6),
                         sc_M=round(D + 4 * t - 2 * t * np.cos(k / 2), 6),
                         sc_Mp=round(D + 4 * t + 2 * t * np.cos(k / 2), 6)))
    OUT["closed"][tag] = dict(D=D, t=round(t, 6), eta_over_D=round(eta / D, 4), rows=rows)
    print("closed", tag, "t", round(t, 4), "eta/D", round(eta / D, 3))

with open("data/round3_two_body_checks.json", "w") as fh:
    json.dump(OUT, fh, indent=1)
print("wrote data/round3_two_body_checks.json")
