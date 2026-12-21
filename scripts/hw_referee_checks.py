"""Light checks on stored hardware data for the December 2026 referee reads
(paper/audit_board/referee_2026-12/R2_hardware.md and R1_physics.md).

Reads only files under data/; contacts no service and simulates nothing.
Writes no file; redirect the output:

  PYTHONPATH=. .venv/bin/python scripts/hw_referee_checks.py \
      > data/hw/analysis_2026-12-18/hw_referee_checks.txt

Sections
  A  Gauss-law post-selection: shot bootstrap of the cloud depth, displaced
     patches, acceptance per added check                    (R2-14, R1-18)
  B  preparation table: site spread of the witnesses, total charge, parity,
     the two kingston witness means                 (R2-13, R2-15, R1-17)
  C  hardware sigma term against the wing window             (R2-12, R1-09)
  D  repeat measurements of the evolved slices                      (R2-09)
  E  run table from the archived job records                 (R2-03, R2-09)
  F  two-qubit gate counts of the submitted circuits         (R2-17, R1-19)
  G  S(q) noise-model damping against the assumed error scale      (R2-11)
  H  realized shot counts                                           (R2-19)
"""
import glob
import json

import numpy as np

from htensor import Z2Lattice
from htensor import postselect as ps

NS, VC = 50, 24
lat = Z2Lattice(NS, pbc=True)
tru = np.load("data/w_meson_ns50_k1.26_v3.npz")
rng = np.random.default_rng(20261218)


def h68(v):
    lo, hi = np.percentile(v, [15.87, 84.13])
    return 0.5 * float(hi - lo)


# ------------------------------------------------------------------ A
print("== A. Gauss-law post-selection on data/hw/sq_bits_kingston.npz (30000 shots, preparation-only circuit)")
bits = np.load("data/hw/sq_bits_kingston.npz")["bits"].astype(np.int8)
one_t = tru["one_pt_wp"][0, :NS].real
g_t = tru["corr_wp"][0, :NS].real - one_t * one_t[VC]
Gs = np.array([ps.gauss_column(bits, lat, n) for n in range(NS)]).T        # (shots, 50)
sq = np.array([lat.site_qubit(v) for v in range(NS)])
sgn = np.array([(-1) ** v for v in range(NS)])
J = ((sgn[None, :] - (1 - 2 * bits[:, sq])) / 2).astype(np.float32)
xr = np.arange(NS) - VC
xr = np.minimum(np.abs(xr), NS - np.abs(xr))
reg = (xr >= 1) & (xr <= 4)
den = float((g_t[reg] ** 2).sum())


def depth(sel, wgt=None):
    j = J[sel]
    w = np.ones(len(j), np.float32) if wgt is None else wgt[sel]
    n = float(w.sum())
    one = (w @ j) / n
    g = ((w * j[:, VC]) @ j) / n - one * one[VC]
    return float((g_t[reg] * g[reg]).sum()) / den


def patch(center, w):
    sel = np.ones(len(bits), bool)
    for n in ps.check_ranking(lat, center, w) if w > 0 else []:
        sel &= Gs[:, n % NS] > 0
    return sel


NB = 1000
print(f"witness mean over the 50 sites: {Gs.mean():.4f}; site-to-site standard deviation {Gs.mean(0).std():.3f}; "
      f"single-check pass probability {(1 + Gs.mean()) / 2:.4f}")
print(f"  at the five checks of the w = 2 patch: " + ", ".join(f"{Gs[:, n].mean():.3f}" for n in range(VC - 2, VC + 3)))
print(f"{'patch':28s} {'checks':>6s} {'kept':>6s} {'depth':>7s} {'boot sd':>8s} {'boot68':>7s} {'module err':>10s}")
W8 = rng.poisson(1.0, (NB, len(bits))).astype(np.float32)
rows = [("observable-centred, w=0", VC, 0), ("observable-centred, w=1", VC, 1),
        ("observable-centred, w=2", VC, 2), ("observable-centred, w=3", VC, 3)]
for d in (-12, -10, 10, 12):
    rows.append((f"displaced by {d:+d} sites, w=2", VC + d, 2))
boot = {}
for name, c, w in rows:
    sel = patch(c % NS, w)
    vals = np.array([depth(sel, W8[b]) for b in range(NB)])
    boot[name] = vals
    merr = ps.cloud_amplitude(bits, lat, VC, g_t, window=w)[1] if c == VC else float("nan")
    print(f"{name:28s} {0 if w == 0 else 2 * w + 1:6d} {int(sel.sum()):6d} {depth(sel):7.3f} "
          f"{vals.std(ddof=1):8.3f} {h68(vals):7.3f} {merr:10.3f}")
d23 = boot["observable-centred, w=3"] - boot["observable-centred, w=2"]
print(f"depth(w=3) - depth(w=2) = {depth(patch(VC, 3)) - depth(patch(VC, 2)):+.3f} +- {d23.std(ddof=1):.3f} "
      "(same resampled shots, so the correlation is kept)")
print("'module err' is htensor.postselect.cloud_amplitude: per-site errors in quadrature, sites independent.")
print("acceptance per added check, observable-centred patch:")
prev = len(bits)
for w in (1, 2, 3, 4):
    k = int(patch(VC, w).sum())
    nadd = 3 if w == 1 else 2
    print(f"  w={w}: kept {k}, factor per added check {(k / prev) ** (1 / nadd):.3f}")
    prev = k
fac = []
for c in range(NS):
    k1, k3 = patch(c, 1).sum(), patch(c, 3).sum()
    fac.append((k3 / k1) ** 0.25)
print(f"  ring average of the same factor (w=1 -> 3, all 50 centres): {np.mean(fac):.3f} "
      f"(min {np.min(fac):.3f}, max {np.max(fac):.3f})")
print(f"  shots passing all 50 checks: {int((Gs > 0).all(1).sum())};  0.764^50 = {0.764 ** 50:.1e}")

# ------------------------------------------------------------------ B
print("\n== B. Preparation table")
for tag, dev in (("d9610mqf47jc73a51pr0", "marrakesh"), ("d96f12l2su3c739gsg0g", "fez")):
    d = np.load(f"data/hw/job_tier1_{tag}.npz")
    g = np.array([float(d[f"G{n}"]) for n in range(NS)])
    ge = np.array([float(d[f"G{n}_err"]) for n in range(NS)])
    je = np.array([float(d[f"J0_{n}_err"]) for n in range(NS)])
    big = np.argsort(je)[::-1][:2]
    print(f"{dev:10s} witness mean {g.mean():.4f}, error of the mean (site errors in quadrature) "
          f"{np.sqrt((ge ** 2).sum()) / NS:.4f}, site-to-site std {g.std():.3f}")
    print(f"{'':10s} Q = {float(d['Q']):+.3f} +- {float(d['Q_err']):.3f} ({abs(float(d['Q'])) / float(d['Q_err']):.1f} sigma); "
          f"P_f = {float(d['Pf']):+.3f} +- {float(d['Pf_err']):.3f}; "
          f"H = {float(d['H']):.3f} +- {float(d['H_err']):.3f}")
    print(f"{'':10s} per-site J0 errors: median {np.median(je):.4f}; largest at sites {big.tolist()}: "
          f"{je[big[0]]:.3f}, {je[big[1]]:.3f}; Q_err without the largest: "
          f"{np.sqrt((je ** 2).sum() - je[big[0]] ** 2):.3f} (quadrature of all sites {np.sqrt((je ** 2).sum()):.3f})")
hk = np.load("data/hw/losch_harvest_pooled.npz")
gk = hk["G_t00"]
print(f"kingston   witness mean (prep + gadget, passes 1 and 2, t0.0 pubs, {int(hk['nshot'])} shots) {gk.mean():.4f}, "
      f"site-to-site std {gk.std():.3f}")
b0 = np.concatenate([np.load(f"data/hw/losch_bits_{j}.npz")["t0.0"][:, ::-1]
                     for j in ("d9lsndnbupns73e7uobg", "d9not7csfqic73ara4m0")])
z = 1.0 - 2.0 * b0[:, 0:100:2]
Q = ((sgn[None, :] - z) / 2).sum(1)
Gk = np.array([ps.gauss_column(b0[:, :100], lat, n) for n in range(NS)]).T
print(f"{'':10s} recomputed from the bit strings: witness mean {Gk.mean():.4f} +- "
      f"{Gk.mean(1).std() / np.sqrt(len(Gk)):.4f} (per-shot spread of the site average), "
      f"Q = {Q.mean():+.4f} +- {Q.std() / np.sqrt(len(Q)):.4f} (per-shot Q, covariance kept)")
print(f"kingston   witness mean of the S(q) job (preparation only): {Gs.mean():.4f} +- "
      f"{Gs.mean(1).std() / np.sqrt(len(Gs)):.4f}")

# ------------------------------------------------------------------ C
print("\n== C. Hardware sigma term against the wing window W (estimator of scripts/hw_sigma_term.py)")
v = np.arange(NS)
sg = (-1.0) ** v
d = np.load("data/hw/job_tier1_d96f12l2su3c739gsg0g.npz")
Jp = np.array([float(d[f"J0_{i}"]) for i in range(NS)])
s_fez = sg * (Jp - np.load("data/hw/vaccert_fez_matched.npz")["J0"])
s_kg = hk["s_kg"]


def mps_truth(tag):
    m = np.load(f"data/w_meson_ns50_{tag}_v3.npz")
    return sg * (m["one_pt_wp"][0, :NS].real - m["one_pt_vac"][0, :NS].real)


Ws = [8, 10, 12, 14, 16]
cen = np.abs(v - VC) <= 2
for name, s, ref in (("fez (rest packet)", s_fez, mps_truth("k0.00")), ("kingston (boosted)", s_kg, mps_truth("k1.26"))):
    by = [float((s - s[np.abs(v - VC) > W].mean()).sum()) for W in Ws]
    fl = [float(s[np.abs(v - VC) > W].mean()) for W in Ws]
    print(f"{name:20s} raw staggered sum {s.sum():.2f}; by W = {Ws}: " + ", ".join(f"{x:.2f}" for x in by)
          + f"; mean {np.mean(by):.2f}, std {np.std(by):.2f}")
    print(f"{'':20s} floor per site by W: " + ", ".join(f"{x:.3f}" for x in fl)
          + f"; floor x 50 at W=12: {50 * fl[2]:.2f}")
    f12 = fl[2]
    print(f"{'':20s} reference sum {ref.sum():.2f}; five central sites: reference {ref[cen].sum():.2f} "
          f"({100 * ref[cen].sum() / ref.sum():.0f}% of its sum), hardware minus W=12 floor {(s[cen] - f12).sum():.2f}, "
          f"ratio {(s[cen] - f12).sum() / ref[cen].sum():.2f}")

# ------------------------------------------------------------------ D
print("\n== D. Evolved slices in the repository: C(t, x0), stored error, kappa at the insertion, masked sites")
used = {"job_tier3k_T05MERGED", "job_tier3i_T10RZZ", "job_tier3h_T15RZZ", "job_tier3f_T20RZZ", "job_tier3g_T30RZZ"}
recs = []
for f in sorted(glob.glob("data/hw/job_tier3*.npz")):
    d = np.load(f, allow_pickle=True)
    tag = f.split("/")[-1][:-4]
    kap = np.asarray(d["kappa_v"][0]).real
    recs.append((float(d["times"][0]), tag, int(d["nshot"]), float(d["C_cal"][0][VC].real), float(d["C_err"][0][VC]),
                 float(kap[VC]), int((kap <= 0.05).sum()), list(d["merged_jobs"])))
for t, tag, n, c, e, k, nm, jobs in sorted(recs):
    print(f"  t={t:3.1f} {tag:32s} shots {n:7d}  C = {c:.4f} +- {e:.4f}  kappa_c {k:.3f}  masked {nm:2d}  "
          f"{'USED' if tag in used else 'not used'}  jobs {','.join(j[:6] for j in jobs)}")
by = {tag: (c, e) for t, tag, n, c, e, k, nm, jobs in recs}
for a, b in (("job_tier3i_T10RZZ", "job_tier3b_POOLED"), ("job_tier3h_T15RZZ", "job_tier3e_T15"),
             ("job_tier3f_T20RZZ", "job_tier3d_BFIX"), ("job_tier3k_T05MERGED", "job_tier3j_T05RZZ")):
    (c1, e1), (c2, e2) = by[a], by[b]
    print(f"  {a} vs {b}: difference {c1 - c2:+.4f}, {abs(c1 - c2) / np.hypot(e1, e2):.1f} combined sigma, "
          f"{100 * abs(c1 - c2) / c1:.0f}% of the used value")

# ------------------------------------------------------------------ E, F
print("\n== E. Run table.  Counts and depths are those of the submitted circuits (data/hw/gate_audit.json);")
print("   dates exist only for the jobs retrieved into data/hw/primitive/ (creation_date in the file's meta).")
print("   Options are those set by the submission scripts; the archived job records do not store them.")
dates = {}
for f in glob.glob("data/hw/primitive/*.npz"):
    m = json.loads(str(np.load(f, allow_pickle=True)["meta"]))
    dates[m["job_id"]] = (m["creation_date"][:10], m["primitive"])
ga = json.load(open("data/hw/gate_audit.json"))
OPT = {"tier1": "Estimator; gate+meas. twirl, readout mitig., XY4", "tier3": "Estimator; gate+meas. twirl, readout mitig., XY4",
       "sq": "Sampler; meas. twirl, XY4", "zne": "Sampler"}
seen = set()
print(f"  {'record':30s} {'job':22s} {'date':10s} {'circuit':8s} {'shots':>7s} {'2q':>5s} {'rzz':>5s} {'depth':>5s}  options")
for r in ga:
    key = (r["tag"], str(r["name"]))
    if key in seen:
        continue
    seen.add(key)
    tag = str(r["tag"])
    if tag.startswith("losch"):
        frac = "rzz" in r["ops"]
        opt = "Sampler; meas. twirl, XY4" + ("" if frac else ", gate twirl")
    else:
        opt = next(v for k, v in OPT.items() if k in tag)
    jid = r.get("job_id") or ""
    print(f"  {tag[:30]:30s} {jid:22s} {dates.get(jid, ('', ''))[0]:10s} {str(r['name'])[:8]:8s} {r['shots']:7d} "
          f"{r['n2q']:5d} {r['ops'].get('rzz', 0):5d} {r['depth2q']:5d}  {opt}")

print("\n== F. Two-qubit gates and depth, fractional basis against CZ basis, submitted circuits of the same time")
cz = {0.5: (1958, 171), 1.0: (2714, 193), 1.5: (3464, 215), 2.0: (4232, 249)}
fr = {0.5: (1698, 127), 1.0: (2304, 143), 1.5: (2904, 159), 2.0: (3522, 178), 3.0: (4728, 224)}
chk = {(str(r["name"]), "rzz" in r["ops"]): (r["n2q"], r["depth2q"]) for r in ga if isinstance(r["name"], str)}
for t in cz:
    assert chk[(f"t{t:.1f}", False)][1] == cz[t][1] and chk[(f"t{t:.1f}", True)] == fr[t], t
    print(f"  t={t}: CZ {cz[t][0]} gates, depth {cz[t][1]}; fractional {fr[t][0]}, depth {fr[t][1]}; "
          f"reduction {100 * (1 - fr[t][0] / cz[t][0]):.1f}% in count, {100 * (1 - fr[t][1] / cz[t][1]):.1f}% in depth")
print("  t=3.0: fractional 4728 two-qubit gates (2960 CZ + 1768 rzz), depth 224; no CZ-basis circuit was submitted.")
print("         The 5738 of the text is a compile-only count (scripts/rzz_audit.py) whose output is not archived;")
print(f"         1 - 4728/5738 = {100 * (1 - 4728 / 5738):.1f}%.")
print("  CZ gates added per Trotter step in the submitted CZ circuits (preparation + gadget = 1064):")
seq = [1064, 1958, 2714, 3464, 4232]
print("   " + ", ".join(str(b - a) for a, b in zip(seq, seq[1:])) + "  (first step, then each further step)")
print(f"   1064 + 900 + 5 x 750 = {1064 + 900 + 5 * 750};  1024 + 6 x 900 = {1024 + 6 * 900}")

# ------------------------------------------------------------------ G
print("\n== G. S(q) noise model (data/hwsq_2param_k1.26.npz, scripts/hw_sq_2param.py)")
tp = np.load("data/hwsq_2param_k1.26.npz")
print("  gate-error scale (x 0.5% two-qubit depolarizing): " + ", ".join(f"{g:.1f}" for g in tp["gates"]))
print("  damping f of the simulated S(q):                  " + ", ".join(f"{f:.3f}" for f in tp["fvals"]))
print("  correlation of the simulated with the ideal curve: " + ", ".join(f"{c:.3f}" for c in tp["corrs"]))
print(f"  selected scale g* = {float(tp['gstar'])} (largest correlation with the IDEAL curve, not with the hardware curve); "
      f"direct fit of the hardware curve to the ideal one gives f = {float(tp['f_hw']):.3f}")

# ------------------------------------------------------------------ H
print("\n== H. Shots behind the five slices of the published tensor")
tot = 0
for tag in sorted(used):
    d = np.load(f"data/hw/{tag}.npz", allow_pickle=True)
    tot += int(d["nshot"])
    print(f"  {tag}: {int(d['nshot'])}")
print(f"  total evolved-circuit shots {tot}; with the mirror circuits {2 * tot}")
