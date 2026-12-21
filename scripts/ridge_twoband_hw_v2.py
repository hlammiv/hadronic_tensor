"""Two-band ridge model (main_v4 eq:twoband) through the HARDWARE tensor pipeline.

v2 (2026-12-20): ED inputs from the exact dense Gauss-law-basis diagonalization
(gf_engine) in place of the matrix-free eigsh path, whose degenerate +-k pair
vectors came back non-orthogonal (overlap up to 0.10) and shifted the model by
2.5-3.5% of its maximum.  New cache data/ridge_twoband_hw_ed_v2.npz; outputs
data/ridge_twoband_hw_v2.{npz,txt}, data/fig_ridge_twoband_hw_v2.{pdf,png}.
Everything after the ED block is unchanged from scripts/ridge_twoband_hw.py.

Follow-up of restructure card RS2-08.  The hardware tensor of sec:hwtensor
(scripts/hw_w00_coarse.py 3 -> data/hw_w00_coarse_t3.npz) is re-run here
in-process with runpy, so the hardware rows, mask, charge-conservation
projection, windows and the MPS reference are the published code path, not a
re-implementation.  The two-band model correlator G_2b(x,t) (inputs fixed at
N_s = 10 by ED, exactly as scripts/final_ridge_overlay_v2.py) is evaluated at
the hardware times t = 0, 0.5, 1, 1.5, 2, 3, embedded at the hardware sites
around the insertion (zero beyond its ten sites), real part taken, the
hardware site mask applied, and transformed with the hardware windows
(sigma_t = 1.5, sigma_x' = N_x/2, equal-weight nonuniform samples, DT = DX = 1/2).

Two spatial windows:
  hw     : sigma_x' = N_x/2 = 12.5, the window of fig:hwtensor.  It reaches
           sites where the N_s = 10 model is volume dependent (|x| > 1) and
           sites the model does not have (|x| > 2.5).
  five   : sigma_x' = 0.83, the paper's model window (five sites nearest the
           insertion), same times, sigma_t, mask, projection.

Hardware data (all ibm_kingston): data/hw/job_tier3{k,i,h,f,g}_*.npz and
data/hw/sq_bits_kingston.npz (job d974uo2f47jc73a6ahig), read through
hw_w00_coarse.py.  Nothing from phoenix or chicago.

  PYTHONPATH=. OMP_NUM_THREADS=4 nice .venv/bin/python scripts/ridge_twoband_hw.py
      [--recompute-ed]

The N_s = 10 ED inputs are cached in data/ridge_twoband_hw_ed.npz.
"""

import os
import runpy
import sys
import tempfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paper_style import OI  # noqa: E402

from htensor import Z2Lattice, analysis, asymmetry  # noqa: E402

M0, G2, ETA = 0.7, 1.1, 1.3
ED_CACHE = "data/ridge_twoband_hw_ed_v2.npz"
OUT = "data/ridge_twoband_hw_v2"
FIG = "data/fig_ridge_twoband_hw_v2"
RIDGE = (-0.6, 1.6)          # q0 range of the ridge comparison (fig:ridge range)
NMC = 20000
rng = np.random.default_rng(20261220)
log = []


def say(s=""):
    print(s, flush=True)
    log.append(s)


# ============================================================ ED inputs
DENSE = np.round(np.arange(0.0, 8.0001, 0.1), 10)
if os.path.exists(ED_CACHE) and "--recompute-ed" not in sys.argv:
    ed = dict(np.load(ED_CACHE))
    say(f"[ED] loaded {ED_CACHE}")
else:
    # v2: exact dense diagonalization in the Gauss-law-resolved Q = 0 basis
    # (htensor.gf_engine), as scripts/rp_exact_checks.py part C.  v1 used the
    # matrix-free eigsh path of scripts_helpers_ridge.two_band_space, whose
    # vectors inside the exactly degenerate +-k pairs are not orthogonal
    # (overlaps up to 0.10), which corrupted f and the J0 matrix elements.
    from htensor import gf_engine as gf
    lat10 = Z2Lattice(10, pbc=True)
    sp = gf.GFSpace(lat10)
    Hop = gf.GFHamiltonian(sp, M0, G2, ETA)
    eye = np.eye(sp.dim, dtype=complex)
    Hd = np.column_stack([Hop.apply(eye[:, j]) for j in range(sp.dim)])
    EV, V = np.linalg.eigh(Hd)
    gaps = EV - EV[0]
    keep = np.where((gaps > 2.0) & (gaps < 3.5))[0]
    S, Ek = V[:, keep], EV[keep]
    stag = (-1.0) ** np.arange(10)
    J0 = 0.5 * (stag[:, None] - sp.zs.astype(float))   # = currents.charge_density
    Mv = np.array([S.conj().T @ (J0[v][:, None] * S) for v in range(10)])
    band = gf.gf_band(sp, M0, G2, ETA)
    k0 = 2 * np.pi / 5
    mix = gf.gf_optimize_interpolator(sp, band, k0=k0, sigma_x=0.75, x0=2)
    tgt, _ = gf.gf_packet_target(sp, band, k0, 0.75, x0=2, mix=mix["mix"])
    f = S.conj().T @ tgt
    ed = dict(times=DENSE, Ek=Ek, e0=float(EV[0]), f=f, Mv=Mv,
              packet_weight=float(np.sum(np.abs(f) ** 2)),
              gram_dev=float(np.abs(S.conj().T @ S - np.eye(len(keep))).max()))
    ed["G"] = None
    say(f"[ED] computed exact dense N_s=10 two-band inputs (gram dev {ed['gram_dev']:.1e})")
say(f"[ED] {len(ed['Ek'])} one-meson states, gaps "
    f"{np.round(ed['Ek'] - ed['e0'], 3).tolist()}, packet weight in the "
    f"ten states {float(ed['packet_weight']):.4f}")


def model_G(times):
    """G_2b on N_s = 10 sites at arbitrary times, from the cached inputs."""
    f, Ek, Mv = ed["f"], ed["Ek"], ed["Mv"]
    one0 = np.conj(f) @ Mv[4] @ f
    G = np.empty((len(times), Mv.shape[0]), complex)
    for i, t in enumerate(times):
        a = np.exp(-1j * Ek * t) * f
        b = np.exp(-1j * Ek * t) * (Mv[4] @ f)
        for v in range(Mv.shape[0]):
            G[i, v] = np.conj(a) @ (Mv[v] @ b) - (np.conj(a) @ Mv[v] @ a) * one0
    return G


if ed.get("G") is None:
    ed["G"] = model_G(DENSE)
    np.savez(ED_CACHE, **ed)
    say(f"[ED] -> {ED_CACHE}")

# sanity: cached inputs reproduce the dense-grid correlator and the paper's
# fig:ridge model curve (scripts/final_ridge_overlay_v2.py cache)
assert np.allclose(model_G(ed["times"][:5]), ed["G"][:5], atol=1e-12)
x10 = analysis.ring_fold((np.arange(10) - 4) / 2, 5)
cache = np.load("data/ridge_overlay_cache.npz")
T8 = np.arange(0.0, 8.01, 0.5)
Wchk = analysis.onesided_ft(T8, x10, model_G(T8), cache["Q0"], cache["Q1S"],
                            8.0 / 3.0, 0.83, 0.5, 0.5)
dchk = np.abs(Wchk - cache["model_boost"]).max() / np.abs(cache["model_boost"]).max()
say(f"[check] model vs fig:ridge cache (sigma_t=8/3, t<=8): max rel dev {dchk:.1e}")

# ============================================================ hardware pipeline
tmpd = tempfile.mkdtemp(prefix="ridge2b_hwpipe_")
argv0 = sys.argv
sys.argv = ["hw_w00_coarse.py", "3", "--out", tmpd]
say("[hw] running scripts/hw_w00_coarse.py 3 in-process (outputs to a temp dir)")
P = runpy.run_path("scripts/hw_w00_coarse.py", run_name="__main__")
sys.argv = argv0
pub = np.load("data/hw_w00_coarse_t3.npz")
d_hw = np.abs(P["W_hw"] - pub["W_hw"]).max()
d_rf = np.abs(P["W_ref"] - pub["W_ref"]).max()
say(f"[check] re-run vs published data/hw_w00_coarse_t3.npz: max|dW_hw| = "
    f"{d_hw:.1e}, max|dW_ref| = {d_rf:.1e}, A = {P['A_hat']:.3f} "
    f"(published {float(pub['A_hat']):.3f})")

times, mask, x0 = P["times"], P["mask"], P["x0"]
q0, q1 = P["q0"], P["q1"]
G_hw, G_err, G_ref = P["G_hw"], P["G_err"], P["G_ref"]   # G_hw is projected
SIG_T, NS, VC, nx = P["SIG_T"], P["NS"], P["VC"], P["lat"].nx
SIG_X_HW = P["sig_x"]
say(f"[hw] times {times.tolist()}, sigma_t {SIG_T}, sigma_x' {SIG_X_HW}, "
    f"masked site-slices {int((~mask).sum())}")


def onesided(G, msk, sig_t, sig_x):
    """hw_w00_coarse.onesided with the spatial width as an argument."""
    wt = analysis.time_window(times, sig_t, "gauss").copy()
    wt[0] *= 0.5
    wx = np.exp(-x0 ** 2 / (2 * sig_x ** 2))[None, :] * msk
    et = np.exp(1j * np.outer(q0, times))
    ex = np.exp(-1j * np.outer(x0, q1))
    return 2 * np.real(P["DT"] * P["DX"] * (et @ ((wt[:, None] * wx) * G) @ ex))


assert np.allclose(onesided(G_hw, mask, SIG_T, SIG_X_HW), P["W_hw"], atol=1e-13)

# ---- model at hardware times, embedded at hardware sites
Gm10 = model_G(times).real
G_mod = np.zeros((len(times), NS))
hw_site = (VC + np.round(2 * x10).astype(int)) % NS
G_mod[:, hw_site] = Gm10
assert np.allclose(x0[hw_site], x10)
supp = np.zeros(NS, bool)
supp[hw_site] = True

# ---- shot-noise Monte Carlo through the same projection (linear in G)
def project(G):
    G = G.copy()
    for i in range(len(times)):
        m = mask[i]
        w2 = G_err[i][m] ** 2
        G[i][m] -= G[i][m].sum() * w2 / w2.sum()   # target fixed -> drops out of noise
    return G


noise = rng.standard_normal((NMC,) + G_err.shape) * G_err[None] * mask[None]
QI = {"+2pi/5": int(np.argmin(np.abs(q1 - 2 * np.pi / 5))),
      "-2pi/5": int(np.argmin(np.abs(q1 + 2 * np.pi / 5))),
      "+4pi/5": int(np.argmin(np.abs(q1 - 4 * np.pi / 5))),
      "-4pi/5": int(np.argmin(np.abs(q1 + 4 * np.pi / 5)))}
cols = np.array(list(QI.values()))
rq = (q0 >= RIDGE[0] - 1e-9) & (q0 <= RIDGE[1] + 1e-9)


def mc_cuts(sig_x):
    """Shot-noise samples of the four cuts over the ridge range (NMC, nq0, 4)."""
    out = np.empty((NMC, rq.sum(), 4))
    wt = analysis.time_window(times, SIG_T, "gauss").copy()
    wt[0] *= 0.5
    wx = np.exp(-x0 ** 2 / (2 * sig_x ** 2))
    et = np.exp(1j * np.outer(q0[rq], times))
    ex = np.exp(-1j * np.outer(x0, q1[cols]))
    for s in range(0, NMC, 2000):
        dG = np.array([project(n) for n in noise[s:s + 2000]])
        F = np.einsum("t,stx,tx,xk->stk", wt, dG, mask * wx[None], ex)
        out[s:s + 2000] = 2 * np.real(P["DT"] * P["DX"]
                                      * np.einsum("qt,stk->sqk", et, F))
    return out


# F-domain: what a cut at fixed q1 actually contains (6 complex numbers per
# q1, the +q1 and -q1 cuts are the same numbers since G is real)
def fdom(G, sig_x):
    wx = np.exp(-x0 ** 2 / (2 * sig_x ** 2))
    ex = np.exp(-1j * np.outer(x0, q1[[QI["+2pi/5"], QI["+4pi/5"]]]))
    F = (G * mask * wx[None]) @ ex                    # (t, 2)
    return np.concatenate([F.real.ravel(), F.imag.ravel()])


def peak(cut):
    """q0 of the maximum over the ridge range, parabolic refinement."""
    qq, y = q0[rq], cut
    i = int(np.argmax(y))
    if 0 < i < len(y) - 1:
        a, b, c = y[i - 1], y[i], y[i + 1]
        den = a - 2 * b + c
        off = 0.5 * (a - c) / den if den != 0 else 0.0
        return qq[i] + off * (qq[1] - qq[0])
    return qq[i]


odd = lambda W: 0.5 * (W - W[:, ::-1])
reg = asymmetry.region_mask(q0)

results = {}
VARIANTS = (("hw", SIG_X_HW), ("five", 0.83))
for name, sx in VARIANTS:
    W_h = onesided(G_hw, mask, SIG_T, sx)
    W_r = onesided(G_ref, mask, SIG_T, sx)
    W_m = onesided(G_mod, mask, SIG_T, sx)
    # MPS restricted to the model's ten sites, same window: isolates the
    # sites the model lacks from the model's own error
    W_r10 = onesided(G_ref, mask & supp[None], SIG_T, sx)
    # MPS restricted to |x| <= 1 (the volume-independent five sites)
    W_r5 = onesided(G_ref, mask & (np.abs(x0) <= 1.0)[None], SIG_T, sx)
    W_m5 = onesided(G_mod, mask & (np.abs(x0) <= 1.0)[None], SIG_T, sx)
    band = np.ptp(np.stack([onesided(G_hw, mask, fct * SIG_T, sx)
                            for fct in (0.75, 1.0, 1.5)]), axis=0)
    mc = mc_cuts(sx)
    sd = mc.std(0)                                    # shot sd, (nq0, 4)
    # analytic coherent bound used for the paper's bands (P['werr'] at sx)
    wt = analysis.time_window(times, SIG_T, "gauss").copy(); wt[0] *= 0.5
    wxx = np.exp(-x0 ** 2 / (2 * sx ** 2))[None, :] * mask
    W_e = 2 * P["DT"] * P["DX"] * np.sqrt(((wt[:, None] * wxx) ** 2 * G_err ** 2).sum())
    r = dict(W_h=W_h, W_r=W_r, W_m=W_m, W_r10=W_r10, W_r5=W_r5, W_m5=W_m5,
             band=band, sd=sd, W_e=W_e, mc=mc)
    # ---- matched-filter amplitude A of the model (MPS template, wedge)
    Tm = odd(W_r)[reg]
    den = float((Tm * Tm).sum())
    r["A_model"] = float((Tm * odd(W_m)[reg]).sum()) / den
    r["A_hw"] = float((Tm * odd(W_h)[reg]).sum()) / den
    results[name] = r

say("")
say("=" * 78)
for name, sx in VARIANTS:
    r = results[name]
    say(f"[{name}] sigma_t = {SIG_T}, sigma_x' = {sx:.2f}, ridge range q0 in "
        f"[{RIDGE[0]}, {RIDGE[1]}], analytic coherent shot bound W_err = {r['W_e']:.4f}")
    say("  rms over the ridge range in units of the MPS ridge peak (same pipeline);")
    say("  rms(m-hw)/hw-peak in brackets.  chi2d/N: diagonal, per q0 point (points")
    say("  strongly correlated, indicative only); 'shot' = MC shot sd through the")
    say("  projection, 'band' = paper band W_err + window band/2; s_fit = model scale")
    say(f"  {'q1':>7} {'pk hw':>6} {'pk MPS':>6} {'pk mod':>6} {'rms(m-hw)':>15} "
        f"{'rms(m-MPS)':>10} {'rms(hw-MPS)':>11} {'chi2d/N shot':>12} {'chi2d/N band':>12} "
        f"{'s_fit':>6} {'chi2d/N shot,sfit':>17}")
    r["rows"] = {}
    for k, (lab, j) in enumerate(QI.items()):
        h, mo, rf = r["W_h"][rq, j], r["W_m"][rq, j], r["W_r"][rq, j]
        pk_h, pk_r = h.max(), rf.max()
        rms_mh = np.sqrt(np.mean((mo - h) ** 2)) / pk_r
        rms_mh_h = np.sqrt(np.mean((mo - h) ** 2)) / pk_h
        rms_mr = np.sqrt(np.mean((mo - rf) ** 2)) / pk_r
        rms_hr = np.sqrt(np.mean((h - rf) ** 2)) / pk_r
        sd = r["sd"][:, k]
        bnd = r["W_e"] + r["band"][rq, j] / 2          # paper's band
        n = len(h)
        c_s1 = float(np.sum(((h - mo) / sd) ** 2)) / n
        c_bd = float(np.sum(((h - mo) / bnd) ** 2)) / n
        s_fit = float(np.sum(h * mo / sd ** 2) / np.sum(mo ** 2 / sd ** 2))
        c_sf = float(np.sum(((h - s_fit * mo) / sd) ** 2)) / (n - 1)
        r["rows"][lab] = dict(rms_mh=rms_mh, rms_mh_h=rms_mh_h, rms_mr=rms_mr,
                              rms_hr=rms_hr, c_s1=c_s1, c_bd=c_bd, s_fit=s_fit,
                              c_sf=c_sf)
        say(f"  {lab:>7} {pk_h:6.3f} {pk_r:6.3f} {mo.max():6.3f} "
            f"{rms_mh:7.3f} [{rms_mh_h:5.3f}] {rms_mr:10.3f} {rms_hr:11.3f} "
            f"{c_s1:12.1f} {c_bd:12.2f} {s_fit:6.2f} {c_sf:17.1f}")
    # ---- peak positions and splittings.  For a real integrand the one-sided
    # transform obeys W(q0,-q1) = W(-q0,q1) exactly, so peak(-q1) = -peak(+q1)
    # and the splitting is twice the offset of the +q1 peak from q0 = 0.
    for pair in (("+2pi/5", "-2pi/5"), ("+4pi/5", "-4pi/5")):
        jp, jm = QI[pair[0]], QI[pair[1]]
        kp, km = list(QI).index(pair[0]), list(QI).index(pair[1])
        line = f"  peaks {pair[0]}/{pair[1]}:"
        for tag, W in (("hw", r["W_h"]), ("model", r["W_m"]), ("MPS", r["W_r"])):
            pp, pm = peak(W[rq, jp]), peak(W[rq, jm])
            r.setdefault("peaks", {})[(tag, pair[0])] = (pp, pm)
            line += f"  {tag} {pp:+.3f} / {pm:+.3f} (split {pm - pp:+.3f})"
        # shot spread of the hardware peak positions and splitting
        base_p = r["W_h"][rq, jp]; base_m = r["W_h"][rq, jm]
        sp = np.array([peak(base_p + r["mc"][s, :, kp]) for s in range(0, NMC, 10)])
        sm = np.array([peak(base_m + r["mc"][s, :, km]) for s in range(0, NMC, 10)])
        r["peaks"][("hw_sd", pair[0])] = (sp.std(), sm.std(), (sm - sp).std())
        say(line)
        say(f"     hw shot sd: peak(+) {sp.std():.3f}, peak(-) {sm.std():.3f}, "
            f"split {(sm - sp).std():.3f}")
    say(f"  matched-filter A (MPS template, wedge {asymmetry.WEDGE}): "
        f"model {r['A_model']:.3f}, hw {r['A_hw']:.3f}, MPS 1")
    # volume / support diagnostics
    for lab, j in QI.items():
        pk = r["W_r"][rq, j].max()
        say(f"  {lab}: MPS from model's 10 sites only: rms dev "
            f"{np.sqrt(np.mean((r['W_r10'][rq, j] - r['W_r'][rq, j]) ** 2)) / pk:.3f}; "
            f"|x|<=1 only: MPS-vs-model rms "
            f"{np.sqrt(np.mean((r['W_m5'][rq, j] - r['W_r5'][rq, j]) ** 2)) / np.abs(r['W_r5'][rq, j]).max():.3f}")
    say("")

# ---- F-domain chi2 (full shot covariance): the cut content at q1 = 2pi/5, 4pi/5
say("F-domain chi2 (full shot covariance; F_t(q1) = sum_x w_x m_tx e^{-i q1 x} G(t,x),")
say("  q1 = 2pi/5, 4pi/5, Re and Im, t = 0..3; the +-q1 cuts are both functions of it)")
for name, sx in VARIANTS:
    Fn = np.array([fdom(project(n), sx) for n in noise[:8000]])
    C = np.cov(Fn.T)
    ev, U = np.linalg.eigh(C)
    keep = ev > 1e-10 * ev.max()
    Ci = (U[:, keep] / ev[keep]) @ U[:, keep].T
    dv = fdom(G_hw, sx) - fdom(G_mod, sx)
    dr = fdom(G_hw, sx) - fdom(G_ref, sx)
    mv = fdom(G_mod, sx)
    c1 = float(dv @ Ci @ dv)
    c2 = float(dr @ Ci @ dr)
    s = float((fdom(G_hw, sx) @ Ci @ mv) / (mv @ Ci @ mv))
    cs = float((fdom(G_hw, sx) - s * mv) @ Ci @ (fdom(G_hw, sx) - s * mv))
    results[name]["fchi2"] = (c1, c2, s, cs, int(keep.sum()))
    say(f"  [{name}] ndof {keep.sum()}: chi2(hw vs model) = {c1:.0f}, "
        f"chi2(hw vs MPS) = {c2:.0f}, scale fit s = {s:.2f} -> chi2 = {cs:.0f}")

# ---- time-domain view of the volume dependence at the model sites
Gr_at = G_ref[:, hw_site]
say("")
say("time domain, model vs MPS at the model's ten sites (hardware times):")
for xv in sorted(set(np.abs(x10))):
    sel = np.abs(x10) == xv
    say(f"  |x| = {xv:.1f}: max|G_2b - G_MPS| = "
        f"{np.abs(Gm10[:, sel] - Gr_at[:, sel]).max():.4f} "
        f"(max|G_MPS| there {np.abs(Gr_at[:, sel]).max():.4f})")
out_supp = ~supp
say(f"  MPS weight outside the model's ten sites: sum_t sum_x |G| = "
    f"{np.abs(G_ref[:, out_supp]).sum():.3f} vs inside {np.abs(G_ref[:, supp]).sum():.3f}")

# ============================================================ save
sv = {}
for name, _ in VARIANTS:
    r = results[name]
    for k in ("W_h", "W_r", "W_m", "W_r10", "W_r5", "W_m5", "band"):
        sv[f"{name}_{k}"] = r[k]
    sv[f"{name}_sd_cuts"] = r["sd"]
    sv[f"{name}_W_err"] = r["W_e"]
    sv[f"{name}_A_model"] = r["A_model"]
np.savez(OUT + ".npz", q0=q0, q1=q1, times=times, mask=mask, x0=x0,
         sig_t=SIG_T, sig_x_hw=SIG_X_HW, sig_x_five=0.83, ridge=RIDGE,
         cut_idx=cols, cut_labels=np.array(list(QI)), q0_ridge=q0[rq],
         G_model=G_mod, G_hw=G_hw, G_ref=G_ref, G_err=G_err, **sv)
with open(OUT + ".txt", "w") as fh:
    fh.write(__doc__ + "\n" + "\n".join(log) + "\n")
say(f"wrote {OUT}.npz, {OUT}.txt")

# ============================================================ figure
from paper_style import dev  # noqa: E402
fig, axs = plt.subplots(2, 4, figsize=(7.1, 3.9), sharex=True,
                        constrained_layout=True)
lbl = {"+2pi/5": r"$q^1=+2\pi/5$", "-2pi/5": r"$q^1=-2\pi/5$",
       "+4pi/5": r"$q^1=+4\pi/5$", "-4pi/5": r"$q^1=-4\pi/5$"}
qsel = rq & (np.abs((q0 - RIDGE[0]) / 0.2 - np.round((q0 - RIDGE[0]) / 0.2)) < 1e-6)
for row, (name, sx) in enumerate(VARIANTS):
    r = results[name]
    for k, (lab, j) in enumerate(QI.items()):
        a = axs[row, k]
        col = OI[0] if lab.startswith("+") else OI[1]
        bnd = r["W_e"] + r["band"][:, j] / 2
        a.fill_between(q0[rq], (r["W_h"][:, j] - bnd)[rq], (r["W_h"][:, j] + bnd)[rq],
                       color=col, alpha=0.15, lw=0)
        sdq = np.interp(q0[qsel], q0[rq], r["sd"][:, k])
        a.errorbar(q0[qsel], r["W_h"][qsel, j], yerr=sdq, fmt="o", color=col,
                   mec="white", mew=0.6, ms=4.2, elinewidth=0.8, capsize=0,
                   zorder=5)
        a.plot(q0[rq], r["W_m"][rq, j], "-", color="0.1", lw=1.2, zorder=4)
        a.plot(q0[rq], r["W_r"][rq, j], "--", color=col, lw=1.1, zorder=3)
        a.axhline(0, color="0.6", lw=0.6)
        a.set_xlim(RIDGE)
        if row == 0:
            a.set_title(lbl[lab], fontsize=9)
        if row == 1:
            a.set_xlabel(r"$q^0$")
    axs[row, 0].set_ylabel(r"$W^{00}$" + (r", $\sigma_x'=N_x/2$" if name == "hw"
                                          else r", $\sigma_x'=0.83$"))
from matplotlib.lines import Line2D  # noqa: E402
hd = [Line2D([], [], marker="o", ls="", color=OI[0], mec="white",
             label=dev("kingston")),
      Line2D([], [], color="0.1", lw=1.2, label="two-band model"),
      Line2D([], [], color=OI[0], ls="--", lw=1.1, label="MPS, same pipeline")]
axs[0, 0].legend(handles=hd, fontsize=6.2, loc="upper right", handlelength=1.6)
fig.savefig(FIG + ".pdf", dpi=200)
fig.savefig(FIG + ".png", dpi=200)
say(f"wrote {FIG}.pdf/.png")
