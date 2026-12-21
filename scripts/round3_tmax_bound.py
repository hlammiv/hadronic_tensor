"""Round 3, TF-7: how long can the correlator be evolved before the periodic
boundary matters, and how conservative is the bound the paper states?

The paper caps the evolution at  t_max <~ (N_x - 2 sigma_x)/2,  i.e. unit
signal velocity, the initial packet half-width, and no spreading.  The
disentangled statement is

    v t + n sigma_x(t) <= N_x / 2,
    sigma_x(t)^2 = sigma_x^2 + (E''(k0) sigma_k t)^2,   sigma_k = 1/(2 sigma_x),

with v the relevant velocity: E'(k0) for the packet's own density, and
v_max = max_k |E'(k)| for the disturbance that the current insertion
launches from x0 (the correlator's signal front).

This script
 (1) rebuilds the one-meson dispersion E(u) on the doubled zone from
     data/deep_levels_ns{8..20}.npz (the 12-term cosine series of
     scripts/round2_ere.py) and evaluates E', E'' at the production packets;
 (2) solves the bound above for t at N_x = 25, n = 1, 2, 3, and inverts it
     for the smallest N_x at the evolution times used (6, 8);
 (3) propagates the Gaussian envelope with the full dispersion on the ring
     N_x = 25 and on a large ring, and finds the first time at which the two
     densities differ (the wrap time of the packet itself, no expansion in
     E'');
 (4) reads the signal front of the stored N_s = 50 connected correlators
     (packets and vacuum) and compares its speed with v_max.

  PYTHONPATH=. .venv/bin/python scripts/round3_tmax_bound.py

Output: data/round3_tmax_bound.json
"""
import json

import numpy as np
from scipy.optimize import brentq

VOLS = (8, 10, 12, 14, 16, 18, 20)
NCOS = 12
NX = 25
SIGMA_X = 0.75
SIGMA_K = 1.0 / (2 * SIGMA_X)
K0S = {"rest": 0.0, "boosted": 2 * np.pi / 5}


# ------------------------------------------------------------- dispersion
def unfolded_band(prefix="deep_levels"):
    unf = {}
    for ns in VOLS:
        d = np.load(f"data/{prefix}_ns{ns}.npz")
        g, ph = d["gaps"], d["phases"]
        L = ns // 2
        for j in range(L // 2 + 1):
            k = 2 * np.pi * j / L
            sec = sorted(x for x, q in zip(g, ph)
                         if abs(np.angle(np.exp(1j * (q - k)))) < 1e-4
                         and x > 0.1)
            unf.setdefault(round(k, 9), []).append((ns, sec[0]))
            unf.setdefault(round(2 * np.pi - k, 9), []).append((ns, sec[1]))
    kk = np.array(sorted(unf))
    ee = np.array([max(unf[k])[1] for k in kk])
    return kk, ee


kk, ee = unfolded_band()
A = np.cos(np.outer(kk / 2, np.arange(NCOS)))
coef, *_ = np.linalg.lstsq(A, ee, rcond=None)
m = np.arange(NCOS)


def E(u):
    return np.cos(np.multiply.outer(np.asarray(u, float), m) / 2) @ coef


def dE(u):
    return -(np.sin(np.multiply.outer(np.asarray(u, float), m) / 2) * (m / 2)) @ coef


def d2E(u):
    return -(np.cos(np.multiply.outer(np.asarray(u, float), m) / 2) * (m / 2) ** 2) @ coef


out = {"dispersion": {"n_points": len(kk), "cos_terms": NCOS,
                      "max_residual": float(np.abs(A @ coef - ee).max()),
                      "M": float(E(0.0)), "E_pi": float(E(np.pi)),
                      "E_2pi": float(E(2 * np.pi))}}
ug = np.linspace(0, 2 * np.pi, 20001)
v = dE(ug)
lower = ug <= np.pi
i1 = np.argmax(np.abs(v[lower]))
i2 = np.argmax(np.abs(v))
out["dispersion"].update(
    vmax_lower=float(abs(v[lower][i1])), k_at_vmax_lower=float(ug[lower][i1]),
    vmax_doubled_zone=float(abs(v[i2])), u_at_vmax=float(ug[i2]),
    kinetic_mass_inverse_Epp0=float(1 / d2E(0.0)))
VMAX = out["dispersion"]["vmax_doubled_zone"]
print(f"dispersion: M = {E(0.0):.6f}, E(pi) = {E(np.pi):.6f}, "
      f"E(2pi) = {E(2*np.pi):.6f}; max|E'| lower branch "
      f"{out['dispersion']['vmax_lower']:.4f} at k = "
      f"{out['dispersion']['k_at_vmax_lower']:.3f}; doubled zone {VMAX:.4f} "
      f"at u = {ug[i2]:.3f}; 1/E''(0) = {1/d2E(0.0):.2f}")


# ---------------------------------------------------------------- bounds
def sig_t(t, k0):
    return np.sqrt(SIGMA_X ** 2 + (d2E(k0) * SIGMA_K * t) ** 2)


def t_bound(vel, k0, n, nx=NX):
    f = lambda t: abs(vel) * t + n * sig_t(t, k0) - nx / 2
    if f(0) > 0:
        return 0.0
    hi = 10.0
    while f(hi) < 0 and hi < 1e7:
        hi *= 2
    if f(hi) < 0:
        return float("inf")
    return float(brentq(f, 0, hi))


def nx_needed(vel, k0, n, t):
    return float(2 * (abs(vel) * t + n * sig_t(t, k0)))


generic = (NX - 2 * SIGMA_X) / 2
out["generic_bound_paper"] = generic
print(f"\ngeneric bound (N_x - 2 sigma_x)/2 = {generic:.2f}  at N_x = {NX}")
out["packets"] = {}
for name, k0 in K0S.items():
    # packet-averaged derivatives over the Gaussian weight (the packets are
    # momentum-broad: sigma_k = 0.667), periodic images included
    kg = 2 * np.pi * np.arange(-200, 201) / 400 * 1.0
    kg = np.linspace(-np.pi, np.pi, 4001)
    w = sum(np.exp(-(kg - k0 + 2 * np.pi * j) ** 2 / (2 * SIGMA_K ** 2))
            for j in (-1, 0, 1))
    w /= w.sum()
    # lower branch is even and 2pi-periodic in k: E1(k) = E(|k|), |k| <= pi
    e1 = dE(np.abs(kg)) * np.sign(kg)
    e2 = d2E(np.abs(kg))
    rec = dict(k0=float(k0), sigma_x=SIGMA_X, sigma_k=SIGMA_K,
               E=float(E(k0)), Ep=float(dE(k0)), Epp=float(d2E(k0)),
               Ep_packet_mean=float(w @ e1),
               Ep_packet_rms_spread=float(np.sqrt(w @ (e1 - w @ e1) ** 2)),
               Epp_packet_mean=float(w @ e2),
               sigma_x_at_t8_gaussian=float(sig_t(8.0, k0)),
               sigma_x_at_t8_from_velocity_spread=float(np.sqrt(
                   SIGMA_X ** 2 + (w @ (e1 - w @ e1) ** 2) * 64)))
    rec["bounds"] = {}
    for n in (1, 2, 3):
        rec["bounds"][f"n{n}"] = dict(
            t_packet_density=t_bound(dE(k0), k0, n),
            t_signal_front_vmax=t_bound(VMAX, k0, n),
            ratio_to_generic=t_bound(VMAX, k0, n) / generic,
            nx_needed_t6=nx_needed(VMAX, k0, n, 6.0),
            nx_needed_t8=nx_needed(VMAX, k0, n, 8.0),
            nx_generic_t6=2 * 6.0 + 2 * SIGMA_X,
            nx_generic_t8=2 * 8.0 + 2 * SIGMA_X)
    out["packets"][name] = rec
    print(f"\n{name}: k0 = {k0:.4f}, E' = {rec['Ep']:.4f}, E'' = {rec['Epp']:.4f}; "
          f"packet-averaged E' = {rec['Ep_packet_mean']:.4f} +- "
          f"{rec['Ep_packet_rms_spread']:.4f} (rms over |phi|^2)")
    print(f"   sigma_x(t=8): {rec['sigma_x_at_t8_gaussian']:.3f} (E'' formula), "
          f"{rec['sigma_x_at_t8_from_velocity_spread']:.3f} (velocity spread)")
    for n in (1, 2, 3):
        b = rec["bounds"][f"n{n}"]
        print(f"   n = {n}: t <= {b['t_packet_density']:.1f} (packet density, "
              f"v = E'(k0)); t <= {b['t_signal_front_vmax']:.1f} (front at "
              f"v_max), {b['ratio_to_generic']:.1f} x generic; N_x needed for "
              f"t = 8: {b['nx_needed_t8']:.1f} (generic {b['nx_generic_t8']:.1f})")


# ------------------------------------- exact envelope propagation on rings
def envelope_density(nx, k0, times):
    j = np.arange(nx)
    k = 2 * np.pi * (j - nx // 2) / nx                    # (-pi, pi]
    phi = sum(np.exp(-(k - k0 + 2 * np.pi * s) ** 2 / (4 * SIGMA_K ** 2))
              for s in (-1, 0, 1))
    phi = phi / np.linalg.norm(phi)
    ek = E(np.abs(k))
    x = np.arange(nx) - nx // 2
    rho = []
    for t in times:
        psi = (np.exp(1j * np.outer(x, k)) @ (phi * np.exp(-1j * ek * t))) / np.sqrt(nx)
        rho.append(np.abs(psi) ** 2)
    return x, np.array(rho)


times = np.arange(0.0, 400.01, 1.0)
out["envelope"] = {}
BIG = 801
for name, k0 in K0S.items():
    x25, r25 = envelope_density(NX, k0, times)
    xb, rb = envelope_density(BIG, k0, times)
    # fold the large-ring density onto 25 sites = what the ring would show
    # if images did not interfere; compare with the true ring density, and
    # also record the weight that has left |x| <= 12 on the large ring
    inside = np.abs(xb) <= NX // 2
    leaked = 1.0 - rb[:, inside].sum(axis=1)
    l1 = np.abs(r25 - rb[:, inside]).sum(axis=1)
    rec = {}
    for eps in (1e-3, 1e-2, 1e-1):
        i = np.argmax(leaked > eps) if (leaked > eps).any() else None
        jx = np.argmax(l1 > eps) if (l1 > eps).any() else None
        rec[f"t_leak_{eps:g}"] = None if i is None else float(times[i])
        rec[f"t_L1_{eps:g}"] = None if jx is None else float(times[jx])
    mean = (rb * xb).sum(axis=1)
    sd = np.sqrt((rb * xb ** 2).sum(axis=1) - mean ** 2)
    rec["center_velocity_fit_t<=8"] = float(np.polyfit(times[:9], mean[:9], 1)[0])
    rec["sigma_x_t0"] = float(sd[0])
    rec["sigma_x_t8"] = float(sd[8])
    rec["sigma_x_t50"] = float(sd[50])
    rec["leak_at_t8"] = float(leaked[8])
    rec["leak_at_generic_bound"] = float(np.interp(generic, times, leaked))
    out["envelope"][name] = rec
    print(f"\nenvelope {name}: sigma_x(0) = {sd[0]:.3f}, sigma_x(8) = {sd[8]:.3f}, "
          f"sigma_x(50) = {sd[50]:.3f}; centre velocity {rec['center_velocity_fit_t<=8']:.4f}; "
          f"weight outside |x| <= 12: {leaked[8]:.1e} at t = 8; first exceeds "
          f"1e-3 / 1e-2 / 1e-1 at t = {rec['t_leak_0.001']} / {rec['t_leak_0.01']} / {rec['t_leak_0.1']}")


# -------------------------------- signal front of the stored N_s = 50 grids
def front(G, x, eps):
    """largest |x| with |G(x, t)| > eps * max|G| at each t."""
    s = np.abs(G).max()
    r = []
    for row in np.abs(G):
        sel = np.abs(x)[row > eps * s]
        r.append(float(sel.max()) if len(sel) else 0.0)
    return np.array(r)


out["front_ns50"] = {}
for name, tag in (("rest", "0.00"), ("boosted", "1.26")):
    d = np.load(f"data/w_meson_ns50_k{tag}_v3.npz")
    ns, vc = int(d["ns"]), int(d["center"])
    t = d["times"]
    x = ((np.arange(ns) - vc) / 2 + NX / 2) % NX - NX / 2
    g_wp = d["corr_wp"][:, :ns] - d["one_pt_wp"][:, :ns] * complex(d["insert_1pt_wp"])
    g_vac = d["corr_vac"][:, :ns] - d["one_pt_vac"][:, :ns] * complex(d["insert_1pt_vac"])
    rec = {"times": t.tolist()}
    for lab, G in (("packet_connected", g_wp), ("vacuum_connected", g_vac),
                   ("packet_minus_vacuum", g_wp - g_vac)):
        rec[lab] = {}
        for eps in (1e-2, 1e-3, 1e-4):
            r = front(G, x, eps)
            sl = np.polyfit(t, r, 1)[0]
            rec[lab][f"eps{eps:g}"] = dict(radius=r.tolist(), slope=float(sl),
                                           r_t0=float(r[0]), r_tmax=float(r[-1]))
        # weight beyond a distance
        a2 = np.abs(G) ** 2
        rec[lab]["frac_abs2_beyond_6_at_tmax"] = float(
            a2[-1][np.abs(x) > 6].sum() / a2[-1].sum())
        rec[lab]["max_abs_beyond_6_over_max"] = float(
            np.abs(G)[:, np.abs(x) > 6].max() / np.abs(G).max())
    out["front_ns50"][name] = rec
    for lab in ("packet_connected", "vacuum_connected", "packet_minus_vacuum"):
        s = rec[lab]
        print(f"front {name} {lab}: radius at eps = 1e-2 / 1e-3 / 1e-4: t = 0: "
              f"{s['eps0.01']['r_t0']:.1f} / {s['eps0.001']['r_t0']:.1f} / {s['eps0.0001']['r_t0']:.1f}; "
              f"t = {t[-1]:.0f}: {s['eps0.01']['r_tmax']:.1f} / {s['eps0.001']['r_tmax']:.1f} / "
              f"{s['eps0.0001']['r_tmax']:.1f}; slopes {s['eps0.01']['slope']:.3f} / "
              f"{s['eps0.001']['slope']:.3f} / {s['eps0.0001']['slope']:.3f}; "
              f"max|G| beyond |x| = 6: {s['max_abs_beyond_6_over_max']:.1e} of peak")

json.dump(out, open("data/round3_tmax_bound.json", "w"), indent=1)
print("\nwrote data/round3_tmax_bound.json")
