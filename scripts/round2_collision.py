"""Round-2 audit of the broad-packet collision delay (items TD-17, HF-9).

Read-only reanalysis of the stored ns=40 collision density maps
data/stageB_colldens_*_ns40.npz.  Nothing is resimulated.  Sections:

  A  run the two legacy extraction scripts unchanged and record their
     stdout (scripts/stageB_delay_ns40.py for j=3 and j=2,
     scripts/stageB_ctrl_delay.py);
  B  metadata of the stored runs (couplings, ring, launch cells, packet
     width) and the packet kinematics at those couplings: 2E(K), the
     energy spread of the nominal Gaussian packet, and how the pair
     energy distribution sits relative to the resonance and the elastic
     window;
  C  solo-packet velocities and the times of the first and second
     (periodic-image) encounters;
  D  the solo-reference cross-correlation estimator of
     stageB_ctrl_delay.py applied to BOTH channels (same functions, same
     windows), with the two mirror-related movers kept separate;
  E  bond-dimension twins: chi = 256 against chi = 384;
  F  rigid-shift test: is the outgoing pair density a time-shifted copy
     of the free superposition rho_R + rho_L?

The tracker and cross-correlation functions are copied verbatim from
scripts/stageB_ctrl_delay.py (that script executes on import, so it
cannot be imported).

  PYTHONPATH=. .venv/bin/python scripts/round2_collision.py
writes data/round2_collision.json
"""
import json
import re
import subprocess
import sys

import numpy as np
from scipy.interpolate import CubicSpline

NCELL = 20
X = np.arange(NCELL, dtype=float)
OUT = "data/round2_collision.json"
# paper inputs (main_v4.tex, Breit-Wigner fit at the CGK-A point)
E_R, GAMMA = 2.128, 0.277
res = {}


# ------------------------------------------------------------------ A
def run(args):
    p = subprocess.run([sys.executable] + args, capture_output=True,
                       text=True, env={"PYTHONPATH": "."})
    return p.stdout.strip().splitlines()


legacy = {
    "stageB_delay_ns40.py 3": run(["scripts/stageB_delay_ns40.py", "3"]),
    "stageB_delay_ns40.py 2": run(["scripts/stageB_delay_ns40.py", "2"]),
    "stageB_ctrl_delay.py": run(["scripts/stageB_ctrl_delay.py"]),
}
res["A_legacy_stdout"] = legacy
for k, v in legacy.items():
    print(f"--- {k}")
    for line in v:
        print("   ", line)

# ------------------------------------------------------------------ B
meta = {}
for tag in ("j3", "j2", "j3R", "j3L", "j2R", "j2L"):
    z = np.load(f"data/stageB_colldens_{tag}_chi256_ns40.npz")
    meta[tag] = dict(m0=float(z["m0"]), g2=float(z["g2"]),
                     eta=float(z["eta"]), ns=int(z["ns"]),
                     c1=int(z["c1"]), c2=int(z["c2"]),
                     tmax=float(z["times"][-1]),
                     done_units=int(z["done_units"]),
                     dt=1.0 / int(z["steps_per_unit"]),
                     nan_rows=int(np.isnan(z["density"]).any(1).sum()))
res["B_meta"] = meta
pk = {}
for ktag in ("1.26", "-1.26", "0.84", "-0.84"):
    z = np.load(f"data/wpCGKA_params_k{ktag}_L3.npz")
    pk[ktag] = dict(k0=float(z["k0"]), k0_env=float(z["k0_env"]),
                    sigma_x=float(z["sigma_x"]), F_train=float(z["F"]),
                    ns_train=int(z["ns_train"]), L=int(z["L"]))
res["B_packets"] = pk
sigma_x = pk["1.26"]["sigma_x"]
sigma_k = 1.0 / (2.0 * sigma_x)

# band E(K) at CGK-A: same construction as train_cgkA_packets.band_dispersion
d = np.load("data/deep_levels_cgkinA_ns20.npz")
g, phv = d["gaps"], d["phases"]
ks, es = [], []
for kk in np.unique(np.round(np.abs(phv), 6)):
    m = np.isclose(np.abs(phv), kk) & (g > 0.1) & (g < 1.5)
    if m.any():
        ks.append(kk)
        es.append(g[m].min())
band = CubicSpline(np.array(ks), np.array(es), bc_type=((1, 0.0), (1, 0.0)))
zf = np.load("data/factorization_cgkA.npz")
thr = float(zf["thr"])
M = float(band(0.0))
kgrid = 2 * np.pi * np.arange(NCELL) / NCELL
kgrid = (kgrid + np.pi) % (2 * np.pi) - np.pi
# thr = 2.2651 is the MM' threshold of scripts/factorization.py: the upper
# end of the window whose levels determine delta(E).  main_v4.tex puts the
# first open C-even inelastic channel at ~2.80.
kin = {"sigma_x": sigma_x, "sigma_k": sigma_k, "M": M, "two_M": 2 * M,
       "MMprime_thr": thr, "E_R_paper": E_R, "Gamma_paper": GAMMA,
       "band_k": [float(k) for k in ks], "band_E": [float(e) for e in es]}
for name, K in (("j3", 4 * np.pi * 3 / 30), ("j2", 4 * np.pi * 2 / 30)):
    w = np.exp(-2 * sigma_x**2 * ((kgrid - K + np.pi) % (2 * np.pi) - np.pi)**2)
    w /= w.sum()
    e = band(np.abs(kgrid))
    v = band(np.abs(kgrid), 1) * np.sign(kgrid)
    mean_e = float(w @ e)
    sig_e = float(np.sqrt(w @ (e - mean_e) ** 2))
    # pair energy distribution: two independent packets at +K and -K
    pe = (e[:, None] + e[None, :]).ravel()
    pw = (w[:, None] * w[None, :]).ravel()
    kin[name] = dict(
        K=float(K), E_of_K=float(band(K)), Ecm_2E=float(2 * band(K)),
        vg_at_K=float(band(K, 1)), vg_max=float(np.abs(v).max()),
        mean_pair_E=2 * mean_e, sigma_E_single=sig_e,
        sigma_E_pair=float(np.sqrt(2) * sig_e),
        sigma_E_pair_over_Gamma=float(np.sqrt(2) * sig_e / GAMMA),
        frac_pair_within_halfGamma=float(pw[np.abs(pe - E_R) < GAMMA / 2].sum()),
        frac_pair_above_MMprime_thr=float(pw[pe > thr].sum()),
        frac_pair_above_2p80=float(pw[pe > 2.80].sum()),
        frac_pair_below_2M=float(pw[pe < 2 * M].sum()),
        mean_vg=float(w @ v), sigma_vg=float(np.sqrt(w @ (v - w @ v) ** 2)))
res["B_kinematics"] = kin
print("--- kinematics")
print(json.dumps(kin, indent=1, default=float))


# ------------------------------------------------------------------ helpers
def cellrow(dens, it):
    c = dens[it].reshape(NCELL, 2).sum(1)
    return c - c.mean()


def centroid(cell, guess, W=4):
    g = guess
    for _ in range(6):
        dd = (X - g + NCELL / 2) % NCELL - NCELL / 2
        m = np.abs(dd) <= W
        w = np.clip(cell[m], 0, None)
        if w.sum() <= 0:
            return np.nan
        g = g + (w * dd[m]).sum() / w.sum()
    return g


def track(dens, times, sel, x0, v0):
    xs, g, tp = [], x0, times[sel[0]]
    for it in sel:
        g = g + v0 * (times[it] - tp)
        tp = times[it]
        c = centroid(cellrow(dens, it), g)
        if not np.isnan(c):
            g = c
        xs.append(g)
    return np.unwrap(np.array(xs), period=NCELL)


def xcorr_shift(cell, ref, guess, W=5):
    shifts = np.arange(-W, W + 1)
    d0 = (X - guess + NCELL / 2) % NCELL - NCELL / 2
    m = np.abs(d0) <= W + 2
    cc = np.array([np.dot(np.roll(ref, s)[m], cell[m]) for s in shifts])
    k = int(np.argmax(cc))
    if k in (0, len(shifts) - 1):
        return float(shifts[k])
    a, b, c = cc[k - 1], cc[k], cc[k + 1]
    return float(shifts[k]) + 0.5 * (a - c) / (a - 2 * b + c)


def load(tag, chi=256):
    z = np.load(f"data/stageB_colldens_{tag}_chi{chi}_ns40.npz")
    return z["density"], z["times"]


def cellmap(dens):
    c = dens.reshape(len(dens), NCELL, 2).sum(2)
    return c - c.mean(1, keepdims=True)


# ------------------------------------------------------------------ C, D
IN_W = [(2.0, 18.0), (2.0, 20.0), (4.0, 20.0)]
OUT_W = [(36.0, 52.0), (38.0, 54.0), (40.0, 56.0)]      # ctrl-script windows
LATE_W = [(58.0, 88.0), (62.0, 88.0), (58.0, 82.0)]     # delay_ns40 windows
res["C_encounters"], res["D_soloref"] = {}, {}
for j in (3, 2):
    dens, times = load(f"j{j}")
    solos = {}
    for tag in (f"j{j}L", f"j{j}R"):
        dd, ts = load(tag)
        x0 = float(np.argmax(cellrow(dd, 0)))
        xs = track(dd, ts, np.arange(0, 89), x0, 0.0)
        v = np.polyfit(ts[:89], xs, 1)[0]
        v_early = np.polyfit(ts[2:21], xs[2:21], 1)[0]
        solos["R" if v > 0 else "L"] = (dd, ts, xs, v, v_early, x0)
    # encounters from the free (solo) tracks: separation x_L - x_R runs
    # from +10 through 0 (first) to -20 (second, periodic image)
    sep = solos["L"][2] - solos["R"][2]
    tt = solos["R"][1][:89]

    def crossing(level):
        i = np.where((sep[:-1] > level) & (sep[1:] <= level))[0]
        if len(i) == 0:
            return None
        i = i[0]
        return float(tt[i] + (sep[i] - level) / (sep[i] - sep[i + 1]))

    vR, vL = solos["R"][3], solos["L"][3]
    sep0 = solos["L"][5] - solos["R"][5]
    enc = dict(v_R=float(vR), v_L=float(vL),
               v_R_early=float(solos["R"][4]), v_L_early=float(solos["L"][4]),
               t_first_track=crossing(0.0), t_second_track=crossing(-NCELL),
               t_first_linear=float(sep0 / (vR - vL)),
               t_second_linear=float((sep0 + NCELL) / (vR - vL)))
    res["C_encounters"][f"j{j}"] = enc

    def soloref(windows):
        out = []
        for (ta, tb) in IN_W:
            si = np.where((times >= ta) & (times <= tb))[0]
            for (tc, td) in windows:
                so = np.where((times >= tc) & (times <= td)
                              & ~np.isnan(dens).any(1))[0]
                for name in ("R", "L"):
                    dd, ts, xs_solo, vs = solos[name][:4]
                    offs = []
                    for it in so:
                        js = int(np.argmin(np.abs(ts - times[it])))
                        ref = np.clip(cellrow(dd, js), 0, None)
                        cel = np.clip(cellrow(dens, it), 0, None)
                        gg = np.interp(times[it], ts[:89], xs_solo)
                        offs.append(xcorr_shift(cel, ref, gg))
                    out.append(-np.mean(offs) / vs)
        t = np.array(out).reshape(-1, 2)
        return dict(R_mean=float(t[:, 0].mean()), R_std=float(t[:, 0].std()),
                    L_mean=float(t[:, 1].mean()), L_std=float(t[:, 1].std()),
                    combined=float(t.mean()), window_std=float(t.std()),
                    lo=float(t.min()), hi=float(t.max()),
                    R_minus_L=float(t[:, 0].mean() - t[:, 1].mean()))

    sr = {"ctrl_windows_36_56": soloref(OUT_W),
          "late_windows_58_88": soloref(LATE_W)}
    # sliding 12-unit outgoing windows: how stable is the estimator?
    sr["sliding"] = {f"{a:.0f}-{a+12:.0f}": soloref([(a, a + 12.0)])["combined"]
                     for a in np.arange(28.0, 77.0, 8.0)}
    res["D_soloref"][f"j{j}"] = sr
    print(f"--- j={j} encounters", json.dumps(enc))
    print(f"--- j={j} solo-reference xcorr", json.dumps(sr, indent=1))
d3 = res["D_soloref"]["j3"]["ctrl_windows_36_56"]
d2 = res["D_soloref"]["j2"]["ctrl_windows_36_56"]
res["D_soloref"]["res_minus_ctrl"] = d3["combined"] - d2["combined"]
print("--- res - ctrl (solo-reference, windows 36-56):",
      res["D_soloref"]["res_minus_ctrl"])

# ------------------------------------------------------------------ E, F
res["E_chi"], res["F_rigid"] = {}, {}
for j in (3, 2):
    p = cellmap(load(f"j{j}")[0])
    q = cellmap(load(f"j{j}", 384)[0])
    free = cellmap(load(f"j{j}R")[0]) + cellmap(load(f"j{j}L")[0])
    ok = ~np.isnan(p).any(1) & ~np.isnan(q).any(1)
    rel = np.array([np.linalg.norm(p[t] - q[t]) / np.linalg.norm(p[t])
                    if ok[t] else np.nan for t in range(len(p))])

    def stats(a, b):
        s = rel[a:b + 1]
        return dict(mean=float(np.nanmean(s)), min=float(np.nanmin(s)),
                    max=float(np.nanmax(s)))

    res["E_chi"][f"j{j}"] = {"t0-20": stats(0, 20), "t21-56": stats(21, 56),
                             "t57-88": stats(57, 88), "t0-88": stats(0, 88)}

    # rigid-shift test: best normalized overlap of the pair map with the
    # free superposition displaced in time by s (integer units), per slice
    def ncorr(a, b):
        return float(a @ b / np.linalg.norm(a) / np.linalg.norm(b))

    def best(t, smax=15):
        vals = [(ncorr(p[t], free[t - s]), s) for s in range(-5, smax + 1)
                if 0 <= t - s <= 88]
        return max(vals)

    rig = {}
    for name, (a, b) in (("in_2-18", (2, 18)), ("out_36-56", (36, 56)),
                         ("late_58-88", (58, 88))):
        same = [ncorr(p[t], free[t]) for t in range(a, b + 1)]
        bst = [best(t) for t in range(a, b + 1)]
        rig[name] = dict(overlap_same_time=float(np.mean(same)),
                         overlap_best_shift=float(np.mean([x[0] for x in bst])),
                         best_shift_mean=float(np.mean([x[1] for x in bst])),
                         best_shift_std=float(np.std([x[1] for x in bst])))
    # one global time shift for the whole outgoing window
    glob = []
    for s in range(-5, 16):
        num = sum(p[t] @ free[t - s] for t in range(36, 57))
        den = np.sqrt(sum(p[t] @ p[t] for t in range(36, 57))
                      * sum(free[t - s] @ free[t - s] for t in range(36, 57)))
        glob.append((float(num / den), s))
    rig["out_36-56_global_shift"] = dict(overlap=max(glob)[0], shift=max(glob)[1],
                                         scan=[[s, round(c, 3)] for c, s in glob])
    # signal norm of the excess density, pair run
    rig["pair_norm_t"] = {str(t): float(np.linalg.norm(p[t]))
                          for t in (0, 10, 20, 30, 40, 50, 60, 70, 80)}
    res["F_rigid"][f"j{j}"] = rig
print("--- chi twins", json.dumps(res["E_chi"], indent=1))
print("--- rigid-shift test", json.dumps(res["F_rigid"], indent=1))


# ------------------------------------------------------------------ G
# Robustness of the solo-reference estimator: pair map at chi = 384
# (solo references exist only at chi = 256), correlation half-width W,
# and outgoing window.  One number per (channel, chi, W, window, mover).
res2 = {}
for j in (3, 2):
    solos = {}
    for tag in (f"j{j}L", f"j{j}R"):
        dd, ts = load(tag)
        x0 = float(np.argmax(cellrow(dd, 0)))
        xs = track(dd, ts, np.arange(0, 89), x0, 0.0)
        v = np.polyfit(ts[:89], xs, 1)[0]
        solos["R" if v > 0 else "L"] = (dd, ts, xs, v)
    for chi in (256, 384):
        dens, times = load(f"j{j}", chi)
        for W in (3, 4, 5, 6):
            for wname, wins in (("36-56", OUT_W), ("58-88", LATE_W)):
                vals = {"R": [], "L": []}
                for (tc, td) in wins:
                    so = np.where((times >= tc) & (times <= td)
                                  & ~np.isnan(dens).any(1))[0]
                    for name in ("R", "L"):
                        dd, ts, xs_solo, vs = solos[name]
                        offs = []
                        for it in so:
                            js = int(np.argmin(np.abs(ts - times[it])))
                            ref = np.clip(cellrow(dd, js), 0, None)
                            cel = np.clip(cellrow(dens, it), 0, None)
                            gg = np.interp(times[it], ts[:89], xs_solo)
                            offs.append(xcorr_shift(cel, ref, gg, W=W))
                        vals[name].append(-np.mean(offs) / vs)
                res2[f"j{j}_chi{chi}_W{W}_{wname}"] = dict(
                    R=float(np.mean(vals["R"])), L=float(np.mean(vals["L"])),
                    combined=float(np.mean(vals["R"] + vals["L"])))
res["G_soloref_robustness"] = res2
print("--- solo-reference robustness: tau_R, tau_L, combined; res - ctrl")
diffs = []
for chi in (256, 384):
    for W in (3, 4, 5, 6):
        for wname in ("36-56", "58-88"):
            a = res2[f"j3_chi{chi}_W{W}_{wname}"]
            b = res2[f"j2_chi{chi}_W{W}_{wname}"]
            diffs.append(a["combined"] - b["combined"])
            print(f"chi={chi} W={W} win={wname}: res R {a['R']:+6.2f} L {a['L']:+6.2f}"
                  f" comb {a['combined']:+6.2f} | ctrl R {b['R']:+6.2f} L {b['L']:+6.2f}"
                  f" comb {b['combined']:+6.2f} | diff {diffs[-1]:+6.2f}"
                  f" (R {a['R']-b['R']:+.2f}, L {a['L']-b['L']:+.2f})")
diffs = np.array(diffs)
allres = np.array([[v["R"], v["L"]] for k, v in res2.items() if k.startswith("j3")])
allctl = np.array([[v["R"], v["L"]] for k, v in res2.items() if k.startswith("j2")])
res["G_summary"] = dict(
    diff_min=float(diffs.min()), diff_max=float(diffs.max()),
    diff_mean=float(diffs.mean()), diff_std=float(diffs.std()),
    res_min=float(allres.min()), res_max=float(allres.max()),
    ctrl_min=float(allctl.min()), ctrl_max=float(allctl.max()))
print(json.dumps(res["G_summary"]))

# ------------------------------------------------------------------ H
# What a momentum-narrow packet would buy: energy spread of the pair for
# sigma_x = 0.75 (present) and 1.5, on a fine momentum grid.
kf = np.linspace(-np.pi, np.pi, 4001)[:-1]
ef = band(np.abs(kf))
vf = band(np.abs(kf), 1) * np.sign(kf)
narrow = {}
for sx in (0.75, 1.5):
    for name, K in (("j3", 4 * np.pi * 3 / 30), ("j2", 4 * np.pi * 2 / 30)):
        w = np.exp(-2 * sx**2 * ((kf - K + np.pi) % (2 * np.pi) - np.pi) ** 2)
        w /= w.sum()
        me = w @ ef
        se = np.sqrt(w @ (ef - me) ** 2)
        mv = w @ vf
        narrow[f"{name}_sigx{sx}"] = dict(
            sigma_k=0.5 / sx, mean_pair_E=float(2 * me),
            sigma_E_pair=float(np.sqrt(2) * se),
            sigma_E_pair_over_Gamma=float(np.sqrt(2) * se / GAMMA),
            mean_vg=float(mv), sigma_vg=float(np.sqrt(w @ (vf - mv) ** 2)))
res["H_narrow_packets"] = narrow
print("--- pair energy spread, continuum momentum grid")
print(json.dumps(narrow, indent=1))
# volume check on E(K): the K = 2 pi / 5 level on N_x = 5 and N_x = 10
vol = {}
for ns in (10, 20):
    dz = np.load(f"data/deep_levels_cgkinA_ns{ns}.npz")
    m = np.isclose(np.abs(dz["phases"]), 2 * np.pi / 5, atol=1e-5) \
        & (dz["gaps"] > 0.1) & (dz["gaps"] < 1.5)
    vol[f"ns{ns}"] = float(dz["gaps"][m].min())
res["H_E_of_K_volume"] = vol
print("E(2pi/5):", vol)

# ------------------------------------------------------------------ I
# Leg method of stageB_ctrl_delay.py (windowed-centroid tracker, outgoing
# windows 36-56, before the second encounter) applied to BOTH channels,
# and the largest mover disagreement of the solo-reference estimator.
legres = {}
for j in (3, 2):
    dens, times = load(f"j{j}")
    out = []
    for (ta, tb) in IN_W:
        si = np.where((times >= ta) & (times <= tb))[0]
        xiR = track(dens, times, si, 5.0, +0.20)
        xiL = track(dens, times, si, 15.0, -0.20)
        viR, biR = np.polyfit(times[si], xiR, 1)
        viL, biL = np.polyfit(times[si], xiL, 1)
        t_coll = (biL - biR) / (viR - viL)
        xm = viR * t_coll + biR
        for (tc, td) in OUT_W:
            so = np.where((times >= tc) & (times <= td))[0]
            for name, vi, bi in (("R", viR, biR), ("L", viL, biL)):
                xo = track(dens, times, so, xm + vi * (tc - t_coll), vi)
                vo, bo = np.polyfit(times[so], xo, 1)
                out.append(-((vo * td + bo) - (vi * td + bi)) / vi)
    t = np.array(out).reshape(-1, 2)
    legres[f"j{j}"] = dict(R_mean=float(t[:, 0].mean()), L_mean=float(t[:, 1].mean()),
                           combined=float(t.mean()), window_std=float(t.std()),
                           lo=float(t.min()), hi=float(t.max()))
res["I_leg_ctrlmethod"] = legres
mov = {f"j{j}": max(abs(v["R"] - v["L"]) for k, v in res2.items()
                    if k.startswith(f"j{j}")) for j in (3, 2)}
res["G_summary"]["max_mover_disagreement"] = mov
print("--- leg method (ctrl-script tracker, windows 36-56)", json.dumps(legres, indent=1))
print("--- max |tau_R - tau_L|, solo-reference:", mov)

with open(OUT, "w") as f:
    json.dump(res, f, indent=1, default=float)
print("wrote", OUT)
