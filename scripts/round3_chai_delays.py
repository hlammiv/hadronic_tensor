"""Round 3, items 3, 6, 15, 16: momentum convention, collision energies and
the delay table for the published collisions of Chai, Guo, Kuhn
(arXiv:2505.21240), plus the scoping of our own narrow-packet collision.

Part A  convention and collision energies.
        Their label k = j x 2pi/L (L = 30 staggered sites) is the phase of
        the one-site charge-conjugation shift C, C|k,c> = c e^{-ik}|k,c>,
        and C^2 is the translation by two staggered sites, so the momentum
        per physical cell is K = 2k mod 2pi.  Tested here against THEIR OWN
        published energies (Fig. 2, data/cgk_spectrum_compare.npz, read
        from the vector paths of the arXiv-source figure): our exact
        dispersion evaluated at K = 2k and at K = k.  Then E_cm = 2E(kbar),
        group velocity, free crossing time and the pair-energy distribution
        of their packets (discrete Gaussian on their momentum set Lambda*)
        for every published collision.
Part B  rasters.  Reads the density rasters embedded in the arXiv-source
        figures (figure/scattering_with_string.pdf, Fig. 5, and
        figure/scattering_with_string_eps1.0.pdf, Fig. 4), calibrates both
        axes from the tick marks drawn in the same PDFs, and stores the
        decoded arrays in data/round3_chai_delays.npz.  The source is not
        in the repository; get it with
            --fetch DIR   (downloads arxiv.org/e-print/2505.21240v2)
        or point --src at an unpacked copy.  Without either flag the script
        reuses the arrays already stored in data/round3_chai_delays.npz.
Part C  re-runs the two existing estimators on those rasters:
          * Smith dwell time (port of scripts/chai_dwell_time.py), once with
            the time axes that script assumed (T = 40, 50, 80, 80, 80) and
            once with the calibrated axes;
          * trajectory delay (port of scripts/chai_elastic_delay.py) for the
            elastic collision, and the same estimator on the kbar = 4
            raster;
        measures the incoming packet speed, and reads the meson numbers
        rho_c(t) of their Fig. 5(q-t) from the vector paths.
Part D  tau_pred with the convention of Part A (elastic point: slope of the
        levels; kbar = 4: read back from data/round2_delays.json).
Part E  scoping of our own collision: pair-energy widths and folded Wigner
        delays for sigma_x = 0.75 ... 3 cells, ring size and evolution time
        for clean incoming and outgoing windows, wall-clock scaled from the
        logged N_s = 40, chi = 256 runs.  Nothing is simulated.

  PYTHONPATH=. .venv/bin/python scripts/round3_chai_delays.py [--src DIR | --fetch DIR]
Writes data/round3_chai_delays.json and data/round3_chai_delays.npz.
"""
import io
import json
import os
import sys
import tarfile
import urllib.request
from collections import defaultdict

import numpy as np
from scipy.optimize import curve_fit

OUTJ = "data/round3_chai_delays.json"
OUTZ = "data/round3_chai_delays.npz"
L = 30
KU = 2 * np.pi / L
out = {}


# ====================================================================== A
def bands(tag, ns_list=(12, 14, 16, 18, 20)):
    """Lower branch b1 and folded branch b2 per |K| (largest volume wins);
    multiplicity-aware as in scripts/cgk_spectrum_compare.py."""
    b1, b2 = {}, {}
    for ns in ns_list:
        d = np.load(f"data/deep_levels_{tag}_ns{ns}.npz")
        cl = defaultdict(list)
        for g, p in zip(d["gaps"], d["phases"]):
            if g > 0.05:
                cl[abs(round(float(p), 4))].append(float(g))
        for k, gs in cl.items():
            gs = sorted(gs)
            mult = 1 if (k < 1e-3 or abs(k - np.pi) < 1e-3) else 2
            b1[k] = (ns, gs[0])
            if len(gs) > mult:
                b2[k] = (ns, gs[mult])
    return b1, b2


def dispersion(tag, J=10):
    """One dispersion over the doubled zone: u = K/2 on the lower branch,
    u = pi - K/2 on the folded branch (u is the momentum per staggered
    site).  E(u)^2 as a cosine series."""
    b1, b2 = bands(tag)
    u = [k / 2 for k in b1] + [np.pi - k / 2 for k in b2]
    e = [v[1] for v in b1.values()] + [v[1] for v in b2.values()]
    u, e = np.array(u), np.array(e)
    A = np.cos(np.outer(u, np.arange(J + 1)))
    c, *_ = np.linalg.lstsq(A, e ** 2, rcond=None)
    rms = float(np.sqrt(np.mean((np.sqrt(A @ c) - e) ** 2)))

    def E(x):
        x = np.asarray(x, float)
        return np.sqrt(np.cos(np.multiply.outer(x, np.arange(J + 1))) @ c)

    def dE(x, h=1e-5):
        return (E(np.asarray(x) + h) - E(np.asarray(x) - h)) / (2 * h)
    return E, dE, rms, len(u), b1, b2


DISP = {t: dispersion(t) for t in ("cgkel", "cgkinA", "cgkinB")}
cg = np.load("data/cgk_spectrum_compare.npz")
CHAI = {"cgkel": dict(vec=cg["panel_a"], sca=np.zeros((0, 2))),
        "cgkinA": dict(vec=cg["panel_c"], sca=cg["scalar_c"])}

A = dict(statement=(
    "Chai et al. Sec. II: C xi_n C^-1 = (-1)^n xi^dag_{n+1} (Eq. 3); 'C^2 "
    "corresponds to a translation by two staggered lattice sites'; "
    "'C|k,c> = c e^{-ika}|k,c>' with 'k in Lambda = (2pi/aL){-L/2,...,"
    "L/2-1}'.  L = 30 matter sites, N = 60 qubits, xbar = 8, 23, sigma_k = "
    "2pi/L (Sec. IV).  Hence k is per staggered site and the two-site "
    "translation has phase e^{-2ik}: K = 2k mod 2pi."), fit={}, test={})
print("[A] dispersion fits (cosine series in u, N_s = 12..20):")
for tag, (E, dE, rms, n, b1, b2) in DISP.items():
    A["fit"][tag] = dict(rms=rms, npts=n, M=float(E(0.0)),
                         E_zone_boundary=float(E(np.pi / 2)),
                         Mprime=float(E(np.pi)))
    print(f"    {tag:7s} {n} points, rms {rms:.1e}; M = {E(0.0):.4f}, "
          f"E(K=pi) = {E(np.pi/2):.4f}, M' = {E(np.pi):.4f}")
print("[A] their published energies against ours:")
for tag, dat in CHAI.items():
    E = DISP[tag][0]
    j, e = dat["vec"][:, 0], dat["vec"][:, 1]
    u2 = KU * np.abs(j)                  # K = 2k  <=>  u = k
    u1 = KU * np.abs(j) / 2              # K = k   <=>  u = k/2
    r2 = float(np.sqrt(np.mean((e - E(u2)) ** 2)))
    r1 = float(np.sqrt(np.mean((e - E(u1)) ** 2)))
    row = dict(n_vector=len(j), rms_K_eq_2k=r2, rms_K_eq_k=r1,
               mean_offset_K_eq_2k=float(np.mean(e - E(u2))))
    if len(dat["sca"]):
        js, es = dat["sca"][:, 0], dat["sca"][:, 1]
        row["rms_scalar_as_folded_branch"] = float(np.sqrt(np.mean(
            (es - E(np.pi - KU * np.abs(js))) ** 2)))
    A["test"][tag] = row
    print(f"    {tag:7s} {len(j)} vector points: rms {r2:.4f} for K = 2k, "
          f"{r1:.4f} for K = k"
          + (f"; scalar points as u = pi - k: rms "
             f"{row['rms_scalar_as_folded_branch']:.4f}"
             if len(dat["sca"]) else ""))

# collisions: (tag, their (m, eps), kbar, Lambda* of the vector meson)
COLL = [("cgkel", (0.1, 1.0), 6, (-13, 14)),
        ("cgkinA", (0.1, 0.2), 4, (-9, 9)),
        ("cgkinA", (0.1, 0.2), 6, (-9, 9)),
        ("cgkinA", (0.1, 0.2), 8, (-9, 9)),
        ("cgkinB", (0.2, 0.2), 8, None)]
A["collisions"] = {}
print("[A] collision energies (2E at the packet centre):")
print("    case              K=2k   2E(K=2k)  2E(Chai Fig.2)  2E(K=k)   "
      "v(st/t)  t_free   <E_pair> +- rms")
for tag, (m, eps), kb, lam in COLL:
    E, dE = DISP[tag][0], DISP[tag][1]
    u = kb * KU
    row = dict(m=m, eps=eps, kbar=kb, k_staggered=float(u),
               K_cell=float((2 * u + np.pi) % (2 * np.pi) - np.pi),
               branch="lower" if u <= np.pi / 2 else "folded",
               E_cm_K_eq_2k=float(2 * E(u)), E_cm_K_eq_k=float(2 * E(u / 2)),
               v_staggered_K_eq_2k=float(dE(u)))
    # K = k reading: u = k/2 and one "site" of that reading is a cell,
    # i.e. two staggered sites: v = 2 dE/dK = dE/du at u = k/2
    row["v_staggered_K_eq_k"] = float(dE(u / 2))
    row["t_free_K_eq_2k"] = float(7.5 / row["v_staggered_K_eq_2k"])
    row["t_free_K_eq_k"] = float(7.5 / row["v_staggered_K_eq_k"])
    if tag in CHAI:
        v = CHAI[tag]["vec"]
        ej = {int(a): float(b) for a, b in v}
        row["E_cm_chai_fig2"] = 2 * ej[kb]
        if kb + 1 in ej:
            row["v_chai_fig2"] = (ej[kb + 1] - ej[kb - 1]) / (2 * KU)
    # packet: |phi(k)|^2 ~ exp(-(k-kbar)^2 / 2 sigma_k^2), sigma_k = 2pi/L,
    # on the integer momenta of Lambda*
    for lab, rng in (("lambda_star", lam), ("untruncated", (-14, 15))):
        if rng is None:
            continue
        jj = np.arange(rng[0], rng[1] + 1)
        w = np.exp(-(jj - kb) ** 2 / 2.0)
        w /= w.sum()
        e1 = E(KU * np.abs(jj))
        v1 = dE(KU * jj)
        m1 = float((w * e1).sum())
        s1 = float(np.sqrt((w * (e1 - m1) ** 2).sum()))
        Ep = (e1[:, None] + e1[None, :]).ravel()
        W = (w[:, None] * w[None, :]).ravel()
        row[lab] = dict(range=list(rng), mean_j=float((w * jj).sum()),
                        rms_j=float(np.sqrt((w * (jj - (w * jj).sum()) ** 2).sum())),
                        pair_E_mean=2 * m1, pair_E_rms=float(np.sqrt(2) * s1),
                        mean_v=float((w * v1).sum()),
                        weight_above_2Mprime=float(W[Ep > 2 * E(np.pi)].sum()))
    A["collisions"][f"{tag}_kbar{kb}"] = row
    p = row.get("lambda_star", row["untruncated"])
    print(f"    {tag:7s} kbar={kb}  {row['K_cell']:+.3f}  "
          f"{row['E_cm_K_eq_2k']:.4f}    "
          f"{row.get('E_cm_chai_fig2', float('nan')):.4f}        "
          f"{row['E_cm_K_eq_k']:.4f}    {row['v_staggered_K_eq_2k']:.3f}   "
          f"{row['t_free_K_eq_2k']:5.1f}   {p['pair_E_mean']:.3f} +- "
          f"{p['pair_E_rms']:.3f}")
EA = DISP["cgkinA"][0]
A["kbar8_candidates_for_2p84"] = dict(
    twoE_folded_branch=float(2 * EA(8 * KU)),
    twoE_lower_branch_same_K=float(2 * EA(np.pi - 8 * KU)),
    twoE_zone_boundary=float(2 * EA(np.pi / 2)),
    E_zone_boundary_plus_Mprime=float(EA(np.pi / 2) + EA(np.pi)),
    two_Mprime=float(2 * EA(np.pi)),
    packet_mean_lambda_star=A["collisions"]["cgkinA_kbar8"]["lambda_star"]
    ["pair_E_mean"])
print("[A] kbar = 8, (0.1, 0.2): candidates for the manuscript's 2.84:",
      {k: round(v, 4) for k, v in A["kbar8_candidates_for_2p84"].items()})
out["A_convention"] = A


# ====================================================================== B
PANELS = ["kbar4_m0.1", "kbar6_m0.1", "kbar8_m0.1", "kbar8_m0.2", "elastic"]
T_OLD = dict(zip(PANELS, (40.0, 50.0, 80.0, 80.0, 80.0)))  # chai_dwell_time
TAIL = dict(zip(PANELS, (None, "exp", "lin", "lin", None)))
RHO_XTICKS = [(0, 20, 40), (0, 25, 50), (0, 50), (0, 50, 100)]


def fetch(dest):
    os.makedirs(dest, exist_ok=True)
    url = "https://arxiv.org/e-print/2505.21240v2"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    raw = urllib.request.urlopen(req, timeout=120).read()
    tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz").extractall(dest)
    return dest


def decode(rgb, cmap):
    import matplotlib as mpl
    lut = mpl.colormaps[cmap](np.linspace(0, 1, 256))[:, :3].astype(np.float32)
    flat = (rgb.reshape(-1, 3) / 255.0).astype(np.float32)
    idx = np.empty(len(flat), dtype=np.int16)
    for a in range(0, len(flat), 50_000):
        blk = flat[a:a + 50_000]
        idx[a:a + 50_000] = np.argmin(
            ((blk[:, None, :] - lut[None]) ** 2).sum(-1), axis=1)
    return (idx / 255.0).reshape(rgb.shape[:2])


def extract(src):
    """Rasters, axis calibrations and rho_c(t) from the source figures."""
    import fitz
    Z = {}

    def page(name):
        return fitz.open(os.path.join(src, "figure", name))

    def images(doc):
        pg = doc[0]
        res = []
        for im in pg.get_image_info(xrefs=True):
            if im["width"] < 50:
                continue                         # colour bars
            pix = fitz.Pixmap(doc, im["xref"])
            if pix.colorspace is None or pix.colorspace.n != 3 or pix.alpha:
                pix = fitz.Pixmap(fitz.csRGB, pix)
            arr = np.frombuffer(pix.samples, np.uint8).reshape(
                pix.height, pix.width, pix.n)[:, :, :3].copy()
            res.append((im["bbox"], arr))
        return res

    def axes(pg, bbox):
        x0, y0, x1, y1 = bbox
        ys, frame = set(), None
        for g in pg.get_drawings():
            r = g["rect"]
            if (abs(r.height) < 1.5 and 1.5 < r.width < 8
                    and x0 - 9 < r.x0 < x0 + 6 and y0 - 3 < r.y0 < y1 + 3):
                ys.add(round((r.y0 + r.y1) / 2, 3))
            if (abs(r.x0 - x0) < 3 and abs(r.y0 - y0) < 3 and r.width > 50
                    and r.height > 50):
                frame = (r.x0, r.y0, r.x1, r.y1)
        return sorted(ys, reverse=True), frame

    def calibrate(key, pg, bbox, rgb, cmap):
        yt, fr = axes(pg, bbox)
        tv = 20.0 * np.arange(len(yt))           # ticks 0, 20, 40, ...
        s, y00 = np.polyfit(tv, yt, 1)           # y = y00 + s t  (s < 0)
        H, W = rgb.shape[:2]
        ypix = bbox[1] + (np.arange(H) + 0.5) * (bbox[3] - bbox[1]) / H
        xpix = bbox[0] + (np.arange(W) + 0.5) * (bbox[2] - bbox[0]) / W
        tpix = ((ypix - y00) / s)[::-1]
        npix = -0.5 + L * (xpix - fr[0]) / (fr[2] - fr[0])
        Z[key + "_val"] = decode(rgb, cmap)[::-1].astype(np.float32)
        Z[key + "_t"] = tpix
        Z[key + "_n"] = npix
        Z[key + "_cal"] = np.array([(fr[3] - y00) / s, (fr[1] - y00) / s,
                                    -1.0 / s, len(yt)])
        Z[key + "_ticks_pt"] = np.array(yt)

    d5 = page("scattering_with_string.pdf")
    im5 = sorted(images(d5), key=lambda b: (round(b[0][1] / 50), b[0][0]))
    for c in range(4):
        calibrate(PANELS[c] + "_chi", d5[0], im5[c][0], im5[c][1], "Purples")
        calibrate(PANELS[c] + "_X", d5[0], im5[4 + c][0], im5[4 + c][1],
                  "Oranges")
    d4 = page("scattering_with_string_eps1.0.pdf")
    im4 = images(d4)
    calibrate("elastic_chi", d4[0], im4[0][0], im4[0][1], "Purples")

    # rho_c(t), Fig. 5(q-t): polyline vertices are the plotted data points
    dr = d5[0].get_drawings()
    xt, yt = defaultdict(set), set()
    for g in dr:
        r = g["rect"]
        if r.y0 < 540:
            continue
        if abs(r.width) < 1.5 and 1.5 < r.height < 8:
            xt[int(r.x0 // 161.28)].add(round(r.x0, 3))
        if abs(r.height) < 1.5 and 1.5 < r.width < 8:
            yt.add(round(r.y0, 3))
    yt = sorted(yt, reverse=True)[:3]            # rho = 0, 1, 2
    sy, y0 = np.polyfit([0, 1, 2], yt, 1)
    for g in dr:
        r = g["rect"]
        if (g["type"] != "s" or r.y0 < 540 or len(g["items"]) < 10
                or g.get("color") is None):
            continue
        col = tuple(round(v, 1) for v in g["color"])
        lab = {(0.1, 0.5, 0.7): "vec", (1.0, 0.5, 0.1): "sca"}.get(col)
        if lab is None:
            continue
        c = int(r.x0 // 161.28)
        xs = sorted(xt[c])
        sx, x0 = np.polyfit(RHO_XTICKS[c][:len(xs)], xs, 1)
        pts = [g["items"][0][1]] + [it[2] for it in g["items"]]
        Z[f"{PANELS[c]}_rho_{lab}"] = np.array(
            [((p.x - x0) / sx, (p.y - y0) / sy) for p in pts])
    return Z


if "--fetch" in sys.argv:
    RAST = extract(fetch(sys.argv[sys.argv.index("--fetch") + 1]))
elif "--src" in sys.argv:
    RAST = extract(sys.argv[sys.argv.index("--src") + 1])
elif os.path.exists(OUTZ):
    RAST = dict(np.load(OUTZ))
    print("[B] rasters reused from", OUTZ)
else:
    sys.exit("no rasters: run with --fetch DIR or --src DIR")

B = dict(source="arXiv:2505.21240v2 e-print, figure/scattering_with_string"
         ".pdf (Fig. 5) and figure/scattering_with_string_eps1.0.pdf "
         "(Fig. 4); identical files in v1", panels={})
print("[B] axis calibration from the tick marks (frame edges in data units):")
for p in PANELS:
    t0, t1, s, nt = RAST[p + "_chi_cal"]
    v = RAST[p + "_chi_val"]
    B["panels"][p] = dict(
        pixels=list(v.shape), t_frame=[float(t0), float(t1)],
        n_time_ticks=int(nt), t_pixel_first_last=[float(RAST[p + "_chi_t"][0]),
                                                  float(RAST[p + "_chi_t"][-1])],
        site_pixel_first_last=[float(RAST[p + "_chi_n"][0]),
                               float(RAST[p + "_chi_n"][-1])],
        T_assumed_by_chai_dwell_time=T_OLD[p],
        time_scale_error_of_old_axis=float(T_OLD[p] / (t1 - t0)),
        saturated_fraction=float((v > 0.97).mean()))
    print(f"    {p:11s} {v.shape[0]} x {v.shape[1]} px, t in [{t0:+.2f}, "
          f"{t1:.2f}] ({int(nt)} ticks); chai_dwell_time.py assumed "
          f"[0, {T_OLD[p]:.0f}]: scale {T_OLD[p]/(t1-t0):.3f}; saturated "
          f"pixels {100*(v > 0.97).mean():.0f}%")
out["B_rasters"] = B


# ====================================================================== C
def to_sites(val):
    W = val.shape[1]
    edges = np.linspace(0, W, L + 1)
    return np.stack([val[:, int(a):max(int(a) + 1, int(b))].mean(1)
                     for a, b in zip(edges[:-1], edges[1:])], axis=1)


def ring_d(x, c):
    return (x - c + L / 2) % L - L / 2


XBARS = (8.0, 23.0)


def dwell(dens, fdens, times, tail, clip_free=False):
    """Port of the estimator of scripts/chai_dwell_time.py; `times` is the
    only thing that differs between the two calls."""
    x = np.arange(L, dtype=float)
    early = np.zeros(len(times), bool)
    g1, g2 = XBARS
    for i in range(len(times)):
        for k, g in ((0, g1), (1, g2)):
            d = ring_d(x, g)
            m = np.abs(d) <= 5
            wgt = np.clip(dens[i, m], 0, None)
            if wgt.sum() > 0:
                if k == 0:
                    g1 = g + (wgt * d[m]).sum() / wgt.sum()
                else:
                    g2 = g + (wgt * d[m]).sum() / wgt.sum()
        early[i] = np.abs(ring_d(np.array([g1]), g2))[0] > 8
        if not early[i]:
            break
    packs = []
    for x0 in XBARS:
        cs, ws, amps, ts = [], [], [], []
        g = x0
        for i in np.flatnonzero(early):
            d = ring_d(x, g)
            m = np.abs(d) <= 5
            wgt = np.clip(dens[i, m], 0, None)
            if wgt.sum() <= 0:
                continue
            c = g + (wgt * d[m]).sum() / wgt.sum()
            w2 = (wgt * (d[m] - (c - g)) ** 2).sum() / wgt.sum()
            cs.append(c); ws.append(np.sqrt(max(w2, 0.3)))
            amps.append(wgt.sum()); ts.append(times[i])
            g = c
        cs = np.unwrap(np.array(cs), period=L)
        ts, ws, amps = np.array(ts), np.array(ws), np.array(amps)
        v, b = np.polyfit(ts, cs, 1)
        bet2, s02 = np.polyfit(ts ** 2, ws ** 2, 1)
        packs.append((v, b, max(s02, 0.25), max(bet2, 0.0), np.median(amps)))

    def free_density(t):
        o = np.zeros(L)
        for v, b, s02, bet2, area in packs:
            prof = np.exp(-0.5 * (ring_d(x, v * t + b)
                                  / np.sqrt(s02 + bet2 * t * t)) ** 2)
            o += area * prof / prof.sum()
        return np.minimum(o, 1.0) if clip_free else o

    N0 = np.mean([np.clip(dens[i], 0, None).sum()
                  for i in np.flatnonzero(early)[2:]])
    (v1, b1, *_), (v2, b2, *_) = packs
    sep = np.abs(ring_d(v1 * times + b1, v2 * times + b2))
    half = times < 0.5 * times[-1]
    t_cross = times[half][int(np.argmin(sep[half]))]
    t_cross_lin = (b2 - b1) / (v1 - v2)
    after = times > t_cross + 0.3 * (L / 2) / max(abs(v1), 1e-3)
    twrap = times[after][sep[after] < 3.5][0] if (sep[after] < 3.5).any() \
        else times[-1]
    ti = times <= twrap
    if fdens is not None:
        NF = np.mean([np.clip(fdens[i], 0, None).sum()
                      for i in np.flatnonzero(early)[2:]])
    taus, traps, rates, satC, cuts = [], [], [], [], []
    for w in (3, 4, 5):
        inC = np.abs(ring_d(x, (XBARS[0] + XBARS[1]) / 2)) <= w
        PF = np.array([free_density(t)[inC].sum() for t in times]) / N0
        Pm = np.clip(dens, 0, None)[:, inC].sum(1) / N0
        PC = Pm if fdens is None else 0.5 * (
            Pm + np.clip(fdens, 0, None)[:, inC].sum(1) / NF)
        satC.append(float((dens[:, inC][ti] > 0.97).mean()))
        run = np.cumsum((PC - PF) * np.gradient(times))
        cuts.append(float(run[ti][-1]))
        if tail == "exp":
            fm = (times >= t_cross + 6) & ti

            def _exp(t, a, A_, g):
                return a - A_ * np.exp(-g * (t - times[fm][0]))
            popt, _ = curve_fit(_exp, times[fm], run[fm],
                                p0=[run[ti][-1] * 1.3, run[ti][-1], 0.05],
                                maxfev=20000)
            taus.append(popt[0]); rates.append(popt[2])
            traps.append(float(np.mean((PC - PF)[fm][-10:])))
        elif tail == "lin":
            fm = (times >= times[ti][-1] - 25) & ti
            sl, ic = np.polyfit(times[fm], run[fm], 1)
            taus.append(ic + sl * t_cross); traps.append(sl)
        else:
            taus.append(run[ti][-1])
            late = times >= times[ti][-1] - 8.0
            traps.append(float(np.mean((PC - PF)[late & ti])))
    return dict(tau_by_w=[float(t) for t in taus], tau=float(np.mean(taus)),
                tau_spread=float(np.std(taus)), P_tr=float(np.mean(traps)),
                P_tr_spread=float(np.std(traps)),
                release_rate=[float(r) for r in rates],
                integral_at_cutoff=cuts,
                t_wrap=float(twrap), t_cross_free=float(t_cross_lin),
                v_in=[float(v1), float(v2)],
                saturated_fraction_in_C=float(np.mean(satC)))


C = dict(dwell={}, speeds={})
print("[C] dwell times, estimator of chai_dwell_time.py "
      "(mean +- spread over w = 3, 4, 5):")
for p in PANELS:
    dens = to_sites(RAST[p + "_chi_val"])
    fd = to_sites(RAST[p + "_X_val"]) if p + "_X_val" in RAST else None
    H = dens.shape[0]
    old = dwell(dens, fd, np.linspace(0, T_OLD[p], H), TAIL[p])
    new = dwell(dens, fd, RAST[p + "_chi_t"], TAIL[p])
    C["dwell"][p] = dict(old_axis=old, calibrated_axis=new)
    print(f"    {p:11s} old axis: tau = {old['tau']:+.2f}({old['tau_spread']:.2f})"
          f" P_tr = {old['P_tr']:+.2f}({old['P_tr_spread']:.2f}) | "
          f"calibrated: tau = {new['tau']:+.2f}({new['tau_spread']:.2f}) "
          f"P_tr = {new['P_tr']:+.2f}({new['P_tr_spread']:.2f}), free "
          f"crossing {new['t_cross_free']:.1f}, cutoff {new['t_wrap']:.1f}, "
          f"saturated in C {100*new['saturated_fraction_in_C']:.0f}%"
          + (f", release rate {np.mean(new['release_rate']):.4f} "
             f"(old {np.mean(old['release_rate']):.4f}), integral at the "
             f"cutoff {np.mean(new['integral_at_cutoff']):+.1f}"
             f"({np.std(new['integral_at_cutoff']):.1f})"
             if new["release_rate"] else ""))
dens = to_sites(RAST["elastic_chi_val"])
cl = dwell(dens, None, RAST["elastic_chi_t"], None, clip_free=True)
C["dwell"]["elastic"]["calibrated_axis_free_model_clipped"] = cl
print(f"    elastic, free model clipped at the colour-bar maximum like the "
      f"raster: tau = {cl['tau']:+.2f}({cl['tau_spread']:.2f})")

# incoming speed against the two readings of kbar
print("[C] incoming speed (staggered sites per unit time), calibrated axes:")
for p, key in zip(PANELS, ("cgkinA_kbar4", "cgkinA_kbar6", "cgkinA_kbar8",
                           "cgkinB_kbar8", "cgkel_kbar6")):
    v = np.mean(np.abs(C["dwell"][p]["calibrated_axis"]["v_in"]))
    r = A["collisions"][key]
    pk = r.get("lambda_star", r["untruncated"])
    C["speeds"][p] = dict(measured=float(v),
                          K_eq_2k=r["v_staggered_K_eq_2k"],
                          K_eq_2k_packet_mean=pk["mean_v"],
                          K_eq_k=r["v_staggered_K_eq_k"],
                          t_cross_measured=C["dwell"][p]["calibrated_axis"]
                          ["t_cross_free"],
                          t_cross_K_eq_2k=r["t_free_K_eq_2k"],
                          t_cross_K_eq_k=r["t_free_K_eq_k"])
    print(f"    {p:11s} measured {v:.3f}; dE/dk at kbar {r['v_staggered_K_eq_2k']:.3f}"
          f" (packet mean {pk['mean_v']:.3f}) for K = 2k, "
          f"{r['v_staggered_K_eq_k']:.3f} for K = k")


def ring_two_gauss(x, a1, x1, s1, a2, x2, s2):
    o = 0.0
    for k in (-L, 0, L):
        o = o + a1 * np.exp(-((x - x1 + k) ** 2) / (2 * s1 ** 2)) \
              + a2 * np.exp(-((x - x2 + k) ** 2) / (2 * s2 ** 2))
    return o


def trajectory(rho, tgrid, ncoord, V0, TC0, windows, skip=6.0, step=4,
               floor=0.02):
    """Port of scripts/chai_elastic_delay.py."""
    tt, xl, xr = [], [], []
    for i in range(0, rho.shape[0], step):
        t = tgrid[i]
        row = rho[i] - np.median(rho[i])
        if row.max() < floor:
            continue
        if t < TC0 - skip:
            g1, g2 = 8 + V0 * t, 23 - V0 * t
        elif t > TC0 + skip:
            g1, g2 = 15.5 - V0 * (t - TC0), 15.5 + V0 * (t - TC0)
        else:
            continue
        try:
            po, _ = curve_fit(ring_two_gauss, ncoord, row,
                              p0=(row.max(), g1, 2.5, row.max(), g2, 2.5),
                              maxfev=8000)
        except Exception:
            continue
        xs = sorted([po[1] % L, po[4] % L])
        tt.append(t); xl.append(xs[0]); xr.append(xs[1])
    tt, xl, xr = map(np.array, (tt, xl, xr))
    res = []
    for w_in, w_out in windows:
        mi = (tt >= w_in[0]) & (tt <= w_in[1])
        mo = (tt >= w_out[0]) & (tt <= w_out[1])
        if mi.sum() < 3 or mo.sum() < 3:
            continue
        li, ri = np.polyfit(tt[mi], xl[mi], 1), np.polyfit(tt[mi], xr[mi], 1)
        lo, ro = np.polyfit(tt[mo], xl[mo], 1), np.polyfit(tt[mo], xr[mo], 1)
        t_c = (ri[1] - li[1]) / (li[0] - ri[0])
        v = 0.5 * (abs(li[0]) + abs(ri[0]))
        res.append(dict(w_in=list(w_in), w_out=list(w_out), t_c=float(t_c),
                        v_in=float(v),
                        v_out=float(0.5 * (abs(lo[0]) + abs(ro[0]))),
                        tau_L=float((np.polyval(lo, t_c)
                                     - np.polyval(li, t_c)) / v),
                        tau_R=float(-(np.polyval(ro, t_c)
                                      - np.polyval(ri, t_c)) / v)))
    taus = [r[k] for r in res for k in ("tau_L", "tau_R")]
    return dict(windows=res, tau=float(np.mean(taus)),
                tau_spread=float(np.std(taus)), n=len(taus))


C["trajectory"] = {}
WEL = [((5, 28), (46, 68)), ((8, 30), (48, 72)), ((5, 26), (44, 66))]
val = RAST["elastic_chi_val"] * 0.20
Wd = val.shape[1]
tr_old = trajectory(val, np.linspace(0, 80.0, val.shape[0]),
                    (np.arange(Wd) + 0.5) * L / Wd, 0.26, 36.0, WEL)
tr_new = trajectory(val, RAST["elastic_chi_t"], RAST["elastic_chi_n"],
                    0.26, 36.0, WEL)
C["trajectory"]["elastic"] = dict(as_chai_elastic_delay=tr_old,
                                  calibrated_axis=tr_new)
print(f"[C] trajectory delay, elastic: {tr_old['tau']:+.2f}"
      f"({tr_old['tau_spread']:.2f}) as in chai_elastic_delay.py, "
      f"{tr_new['tau']:+.2f}({tr_new['tau_spread']:.2f}) on the calibrated "
      f"axes; v_in = {np.mean([r['v_in'] for r in tr_new['windows']]):.3f}, "
      f"t_c = {np.mean([r['t_c'] for r in tr_new['windows']]):.1f}")
# kbar = 4: the script that produced +3.9(14) is not in the repository.
# Same estimator, windows clear of the overlap and of the second
# encounter at the seam (t ~ 3 t_c).
val = RAST["kbar4_m0.1_chi_val"] * 0.20
tc4 = C["dwell"]["kbar4_m0.1"]["calibrated_axis"]["t_cross_free"]
v4 = np.mean(np.abs(C["dwell"]["kbar4_m0.1"]["calibrated_axis"]["v_in"]))
W4 = [((0, a), (b, c)) for a in (7, 9) for b in (25, 28) for c in (38, 42)]
tr4 = {}
for skip in (6.0, 8.0):
    tr4[f"skip{skip:.0f}"] = trajectory(
        val, RAST["kbar4_m0.1_chi_t"], RAST["kbar4_m0.1_chi_n"], v4, tc4, W4,
        skip=skip, step=2)
C["trajectory"]["kbar4_m0.1"] = tr4
for k, r in tr4.items():
    print(f"[C] trajectory delay, kbar = 4 ({k}): {r['tau']:+.2f}"
          f"({r['tau_spread']:.2f}) over {r['n']} leg fits, range "
          f"{min(min(w['tau_L'], w['tau_R']) for w in r['windows']):+.1f} .. "
          f"{max(max(w['tau_L'], w['tau_R']) for w in r['windows']):+.1f}")


def to_grid(key):
    """Raster averaged onto the simulation grid: integer sites 0..29 and
    integer times (the frames span [-0.5, T - 0.5], one cell per unit)."""
    v, t, n = RAST[key + "_val"], RAST[key + "_t"], RAST[key + "_n"]
    T = int(round(t[-1])) + 1
    G = np.zeros((T, L))
    for ti in range(T):
        rt = np.abs(t - ti) < 0.5
        for s_ in range(L):
            G[ti, s_] = v[np.ix_(rt, np.abs(n - s_) < 0.5)].mean()
    return G


GRID = {p: to_grid(p + "_chi") for p in PANELS}
MIRROR = XBARS[0] + XBARS[1]            # site s <-> 31 - s


def centroid_track(G, side, t_list, start, hw=4):
    """Self-tracking windowed centroid of one packet; side = +1 follows the
    packet on the right half.  Returns positions on the unwrapped line."""
    xs, g = [], start
    x = np.arange(L, dtype=float)
    for ti in t_list:
        for _ in range(4):
            d = ring_d(x, g)
            m = np.abs(d) <= hw
            w = np.clip(G[ti, m], 0, None)
            g = g + (w * d[m]).sum() / w.sum()
        xs.append(g)
    return np.array(xs)


def edge_track(G, t_list, level):
    """Outer left and right crossings of `level` (units of the colour-bar
    maximum), linear interpolation between sites, scanning from the seam
    inwards.  Unaffected by the overlap of the packets at the centre."""
    xl, xr = [], []
    for ti in t_list:
        row = G[ti]
        ext = np.concatenate([row[-8:], row])        # sites -8 .. 29
        j0 = int(np.argmin(ext[:12]))
        j = j0
        while ext[j + 1] < level:
            j += 1
        xl.append(j - 8 + (level - ext[j]) / (ext[j + 1] - ext[j]))
        ext = np.concatenate([row, row[:8]])[::-1]   # sites 37 .. 0
        j0 = int(np.argmin(ext[:12]))
        j = j0
        while ext[j + 1] < level:
            j += 1
        xr.append(37 - (j + (level - ext[j]) / (ext[j + 1] - ext[j])))
    return np.array(xl), np.array(xr)


def delay_centroid(G, w_in, w_out):
    """Self-tracked centroids of each mover before and after.  Two
    estimates: (i) free line from the incoming leg alone, tau = mean lag
    of the outgoing centroid / v_in; (ii) one speed for both legs,
    x_in = a + v t, x_out = a + v (t - tau)."""
    ti = np.arange(w_in[0], w_in[1] + 1)
    to = np.arange(w_out[0], w_out[1] + 1)
    half = {+1: np.arange(16, 30), -1: np.arange(1, 16)}
    res = []
    for sgn_, x0 in ((+1, XBARS[0]), (-1, XBARS[1])):
        xin = centroid_track(G, sgn_, ti, x0)
        hs = half[sgn_]
        start = float(hs[np.argmax(G[to[0], hs])])
        xo = centroid_track(G, sgn_, to, start)
        if sgn_ < 0:                                 # make it a right-mover
            xin, xo = MIRROR - xin, MIRROR - xo
        v, a = np.polyfit(ti, xin, 1)
        lag = (a + v * to - xo) / v
        vo = np.polyfit(to, xo, 1)[0]
        Am = np.zeros((len(ti) + len(to), 3))
        Am[:, 0] = 1
        Am[:, 1] = np.concatenate([ti, to])
        Am[len(ti):, 2] = -1
        (a_c, v_c, c_c), *_ = np.linalg.lstsq(
            Am, np.concatenate([xin, xo]), rcond=None)
        res.append(dict(v_in=float(v), v_out=float(vo), tau=float(lag.mean()),
                        tau_first_last=[float(lag[0]), float(lag[-1])],
                        v_common=float(v_c), tau_common=float(c_c / v_c),
                        shift_sites_common=float(c_c)))
    return res


C["grid_estimators"] = {}
# --- elastic: saturated raster, use the outer edges (no fit inside the
#     overlap) and compare widths before and after
G = GRID["elastic"]
rows = []
for lev_ in (0.25, 0.5, 0.75):
    for w_in, w_out in (((0, 16), (56, 72)), ((2, 20), (52, 70)),
                        ((0, 24), (48, 72))):
        ti = np.arange(w_in[0], w_in[1] + 1)
        to = np.arange(w_out[0], w_out[1] + 1)
        li, ri = edge_track(G, ti, lev_)
        lo, ro = edge_track(G, to, lev_)
        for xin, xout in ((li, lo), (MIRROR - ri, MIRROR - ro)):
            # free packets of equal width: x_in = a + v t, x_out = a + 15
            # - v t; a delay tau moves the outgoing line by + v tau
            v, a = np.polyfit(ti, xin, 1)
            vo, ao = np.polyfit(to, xout, 1)         # vo < 0
            # joint fit with one speed for both legs
            Am = np.zeros((len(ti) + len(to), 3))
            Am[:len(ti), 0], Am[:len(ti), 2] = 1, ti
            Am[len(ti):, 1], Am[len(ti):, 2] = 1, -to
            (a_c, ao_c, v_c), *_ = np.linalg.lstsq(
                Am, np.concatenate([xin, xout]), rcond=None)
            rows.append(dict(level=lev_, w_in=list(w_in), w_out=list(w_out),
                             v_in=float(v), v_out=float(-vo),
                             v_common=float(v_c),
                             v_tau=float(ao_c - a_c - 15.0),
                             tau=float((ao_c - a_c - 15.0) / v_c),
                             tau_free_speeds=float(
                                 (ao - a - 15.0) / (0.5 * (v - vo))),
                             t_turn=float((ao_c - a_c) / (2 * v_c))))
ta = np.array([r["tau"] for r in rows])
C["grid_estimators"]["elastic_outer_edge"] = dict(
    rows=rows, tau=float(ta.mean()), tau_spread=float(ta.std()),
    tau_range=[float(ta.min()), float(ta.max())],
    v_in=float(np.mean([r["v_in"] for r in rows])),
    v_out=float(np.mean([r["v_out"] for r in rows])),
    v_common=float(np.mean([r["v_common"] for r in rows])),
    tau_free_speeds=float(np.mean([r["tau_free_speeds"] for r in rows])),
    tau_free_speeds_spread=float(np.std([r["tau_free_speeds"] for r in rows])),
    v_tau_sites=float(np.mean([r["v_tau"] for r in rows])),
    t_turn=float(np.mean([r["t_turn"] for r in rows])))
e_ = C["grid_estimators"]["elastic_outer_edge"]
print(f"[C] elastic, outer-edge lines (levels 0.25, 0.5, 0.75; 3 window "
      f"pairs; both sides): tau = {e_['tau']:+.2f}({e_['tau_spread']:.2f}), "
      f"range {e_['tau_range'][0]:+.1f} .. {e_['tau_range'][1]:+.1f}; "
      f"with separately fitted speeds {e_['tau_free_speeds']:+.2f}"
      f"({e_['tau_free_speeds_spread']:.2f}); "
      f"v_in = {e_['v_in']:.3f}, v_out = {e_['v_out']:.3f}, shift "
      f"{e_['v_tau_sites']:+.2f} sites, turning point t = {e_['t_turn']:.1f}")
# widths before and after (FWHM at the 0.5 level)
fw = {}
for ti_ in (0, 4, 72, 76):
    l5, r5 = edge_track(G, [ti_], 0.5)
    row = G[ti_]
    # inner edges: scan outwards from the centre
    c = 15
    j = c
    while row[j] < 0.5:
        j -= 1
    inner = j + (0.5 - row[j]) / (row[j + 1] - row[j])
    fw[ti_] = float(inner - l5[0])
C["grid_estimators"]["elastic_fwhm_left_packet"] = fw
print("[C] elastic, width of the left packet at the 0.5 level:",
      {k: round(v, 2) for k, v in fw.items()})

# --- centroid tracker, both rasters
for p, wins in (("elastic", [((0, 10), (60, 74)), ((0, 12), (58, 76)),
                             ((2, 12), (62, 76))]),
                ("kbar4_m0.1", [(wi, wo) for wi in ((0, 4), (0, 5), (0, 6))
                                for wo in ((32, 42), (34, 44), (36, 46),
                                           (32, 46))])):
    rows = []
    for w_in, w_out in wins:
        for r in delay_centroid(GRID[p], w_in, w_out):
            r.update(w_in=list(w_in), w_out=list(w_out))
            rows.append(r)
    ta = np.array([r["tau"] for r in rows])
    tc_ = np.array([r["tau_common"] for r in rows])
    C["grid_estimators"][p + "_centroid"] = dict(
        rows=rows, tau=float(ta.mean()), tau_spread=float(ta.std()),
        tau_range=[float(ta.min()), float(ta.max())],
        tau_common=float(tc_.mean()), tau_common_spread=float(tc_.std()),
        tau_common_range=[float(tc_.min()), float(tc_.max())],
        v_in=float(np.mean([r["v_in"] for r in rows])),
        v_out=float(np.mean([r["v_out"] for r in rows])),
        v_common=float(np.mean([r["v_common"] for r in rows])))
    c_ = C["grid_estimators"][p + "_centroid"]
    print(f"[C] {p}, self-tracking centroid ({len(rows)} leg pairs): free "
          f"line from the incoming leg: tau = {c_['tau']:+.2f}"
          f"({c_['tau_spread']:.2f}), range {c_['tau_range'][0]:+.1f} .. "
          f"{c_['tau_range'][1]:+.1f}, v_in = {c_['v_in']:.3f}, v_out = "
          f"{c_['v_out']:.3f}; one speed for both legs: tau = "
          f"{c_['tau_common']:+.2f}({c_['tau_common_spread']:.2f}), range "
          f"{c_['tau_common_range'][0]:+.1f} .. {c_['tau_common_range'][1]:+.1f}"
          f", v = {c_['v_common']:.3f}")
# kbar = 4: time about which the collision is symmetric, from the density
# at the two central sites (maxima either side of the dip)
G = GRID["kbar4_m0.1"]
cen = G[:, 15:17].mean(1)
i_dip = 12 + int(np.argmin(cen[12:26]))
i_a = int(np.argmax(cen[:i_dip]))
i_b = i_dip + int(np.argmax(cen[i_dip:36]))
r4 = A["collisions"]["cgkinA_kbar4"]
C["grid_estimators"]["kbar4_m0.1_symmetry"] = dict(
    t_first_max=i_a, t_dip=i_dip, t_second_max=i_b,
    t_sym=0.5 * (i_a + i_b),
    t_free_dispersion=[7.5 / r4["v_staggered_K_eq_2k"],
                       7.5 / r4["lambda_star"]["mean_v"]],
    tau=[2 * (0.5 * (i_a + i_b) - 7.5 / r4["v_staggered_K_eq_2k"]),
         2 * (0.5 * (i_a + i_b) - 7.5 / r4["lambda_star"]["mean_v"])])
print("[C] kbar = 4, central density: maxima at t =", i_a, "and", i_b,
      ", dip at", i_dip, "-> symmetric about", 0.5 * (i_a + i_b),
      "; 2 (t_sym - t_free) =",
      [round(x, 1) for x in C["grid_estimators"]["kbar4_m0.1_symmetry"]["tau"]],
      "for t_free from dE/dk at kbar and from the packet-mean speed")

C["rho"] = {}
for p in PANELS[:4]:
    rv, rs = RAST[p + "_rho_vec"], RAST[p + "_rho_sca"]
    late = rs[:, 0] >= rs[-1, 0] - 20
    C["rho"][p] = dict(t_last=float(rs[-1, 0]), dt=float(rs[1, 0] - rs[0, 0]),
                       rho_scalar_late=float(rs[late, 1].mean()),
                       rho_vector_late=float(rv[late, 1].mean()),
                       rho_vector_min=float(rv[:, 1].min()),
                       t_of_min=float(rv[np.argmin(rv[:, 1]), 0]),
                       half_rho_scalar_late=float(rs[late, 1].mean() / 2))
    print(f"[C] rho_c(t) {p}: points every {rs[1,0]-rs[0,0]:.2f} to t = "
          f"{rs[-1,0]:.1f}; last 20 units: rho_scalar = "
          f"{rs[late,1].mean():.3f}, rho_vector = {rv[late,1].mean():.3f}; "
          f"vector minimum {rv[:,1].min():.2f} at t = "
          f"{rv[np.argmin(rv[:,1]),0]:.0f}")
out["C_estimators"] = C


# ====================================================================== D
ere = np.load("data/round2_ere.npz")
pts = ere["cgkel_ref"]
pts = pts[np.argsort(pts[:, 1])]
dl = np.where((pts[:, 1] > 4.95) & (pts[:, 4] > 0), pts[:, 4] - np.pi,
              pts[:, 4])
D = dict(elastic={}, kbar4={})
rowel = A["collisions"]["cgkel_kbar6"]
for lab, (lo, hi) in (("levels_5.00-5.15", (5.00, 5.15)),
                      ("levels_4.78-4.95", (4.78, 4.95))):
    s = (pts[:, 1] > lo) & (pts[:, 1] < hi)
    D["elastic"][lab] = dict(n=int(s.sum()), two_ddelta_dE=float(
        2 * np.polyfit(pts[s, 1], dl[s], 1)[0]))
# packet average of the local slope: quadratic through the levels above
# the crossing, weighted with the pair-energy distribution
s = (pts[:, 1] > 4.95) & (pts[:, 1] < 5.15)
q = np.polyfit(pts[s, 1], dl[s], 2)
jj = np.arange(-13, 15)
w = np.exp(-(jj - 6) ** 2 / 2.0)
w /= w.sum()
e1 = DISP["cgkel"][0](KU * np.abs(jj))
Ep = (e1[:, None] + e1[None, :]).ravel()
Wp = (w[:, None] * w[None, :]).ravel()
D["elastic"]["quadratic_4.95-5.15"] = dict(
    n=int(s.sum()), at_E_cm=float(2 * np.polyval(np.polyder(q), rowel["E_cm_K_eq_2k"])),
    packet_average=float((Wp * 2 * np.polyval(np.polyder(q), Ep)).sum()),
    pair_weight_above_highest_level=float(Wp[Ep > pts[s, 1].max()].sum()),
    pair_weight_above_MMprime=float(Wp[Ep > float(ere["cgkel_thr"])].sum()),
    pair_weight_below_crossing=float(Wp[Ep < float(ere["cg_cross"])].sum()))
D["elastic"]["E_cm"] = rowel["E_cm_K_eq_2k"]
r2 = json.load(open("data/round2_delays.json"))["A_cgkA_kbar4"]
D["kbar4"] = dict(E_cm=r2["E_cm"], unfolded=r2["unfolded_primary"],
                  unfolded_range=r2["unfolded_range"],
                  folded=r2["folded_momentum_primary"],
                  folded_range=r2["folded_momentum_range"],
                  weight_above_highest_level=r2["weight_above_highest_level"],
                  source="data/round2_delays.json (K = 2k)")
print(f"[D] elastic point, E_cm = {D['elastic']['E_cm']:.3f}: 2 ddelta/dE = "
      f"{D['elastic']['levels_5.00-5.15']['two_ddelta_dE']:+.2f} (5 levels), "
      f"quadratic at E_cm {D['elastic']['quadratic_4.95-5.15']['at_E_cm']:+.2f}, "
      f"packet average {D['elastic']['quadratic_4.95-5.15']['packet_average']:+.2f}; "
      f"if K = k: {D['elastic']['levels_4.78-4.95']['two_ddelta_dE']:+.2f}")
out["D_tau_pred"] = D


# ====================================================================== E
R = json.load(open("data/round2_resonance.json"))
Ea, dEa = DISP["cgkinA"][0], DISP["cgkinA"][1]
E1 = lambda K: Ea(np.asarray(K, float) / 2)          # lower branch, K in [0, pi]
M_ = float(E1(0.0))
STH = 4 * M_ * M_
E2 = lambda p: 2 * E1(p)


def _K(p, t, order, var):
    s = E2(p) ** 2 if var != "p" else p * p
    x = s - (STH if var != "p" else 0.0)
    poly = t[2] + t[3] * x + (t[4] * x * x if order == 3 else 0.0)
    pref = p * E2(p) if var == "sr" else p
    return pref * (t[0] - s), t[1] + poly * (t[0] - s)


MODELS = dict(
    K2s=lambda p, t: _K(p, t, 2, "s"), K3s=lambda p, t: _K(p, t, 3, "s"),
    K2sr=lambda p, t: _K(p, t, 2, "sr"), K3sr=lambda p, t: _K(p, t, 3, "sr"),
    K2p=lambda p, t: _K(p, t, 2, "p"), K3p=lambda p, t: _K(p, t, 3, "p"),
    ERE3=lambda p, t: (p * (t[0] + t[1] * p**2 + t[2] * p**4 + t[3] * p**6),
                       1.0 + 0 * p),
    ERE4=lambda p, t: (p * (t[0] + t[1] * p**2 + t[2] * p**4 + t[3] * p**6
                            + t[4] * p**8), 1.0 + 0 * p))
PG = np.linspace(1e-4, np.pi - 1e-4, 40001)
EG = E2(PG)


def tau_curve(name):
    N, Dn = MODELS[name](PG, np.array(R["fits_B"][name]["theta"]))
    d = np.unwrap(2 * (np.arctan2(Dn, N) % np.pi)) / 2
    return 2 * np.gradient(d, EG)


TC = {n: tau_curve(n) for n in R["accepted"]}
chk = float(np.interp(r2["E_cm"], EG, TC[R["primary"]]))
assert abs(chk - r2["unfolded_primary"]) < 0.05, (chk, r2["unfolded_primary"])
lev = np.load("data/round2_resonance.npz", allow_pickle=True)
E_HI = float(lev["E"][lev["ns"] >= 14].max())

Epk = dict(packets={}, geometry={}, cost={})
kg = np.linspace(-6, 6, 241)
g0 = np.exp(-kg ** 2 / 2)
g0 /= g0.sum()
print("[E] our packets at (0.1, 0.4, 1.0): pair energy and folded Wigner "
      "delay (K per cell)")
print("    K      sigma_x  sigma_E   <E>     tau_fold (range over forms)   "
      "v_g    sigma_v  weight>E_hi")
for Kc, lab in ((2 * np.pi / 5, "resonant"), (4 * np.pi / 15, "control")):
    for sx in (0.75, 1.19, 1.5, 2.0, 3.0):
        sk = 1 / (2 * sx)
        K1 = np.abs(Kc + sk * kg)
        K1 = np.where(K1 > np.pi, 2 * np.pi - K1, K1)
        e1 = E1(K1)
        Ep = (e1[:, None] + e1[None, :]).ravel()
        Wp = (g0[:, None] * g0[None, :]).ravel()
        Em = float((Wp * Ep).sum())
        sE = float(np.sqrt((Wp * (Ep - Em) ** 2).sum()))
        fold = {n: float((Wp * np.interp(Ep, EG, TC[n])).sum()) for n in TC}
        vg = dEa(K1 / 2) / 2                # dE/dK = (1/2) dE/du, cells per time
        vm = float((g0 * vg).sum())
        sv = float(np.sqrt((g0 * (vg - vm) ** 2).sum()))
        Epk["packets"][f"{lab}_sigx{sx}"] = dict(
            K=float(Kc), sigma_x_cells=sx, sigma_k=sk, pair_E_mean=Em,
            pair_E_rms=sE, tau_fold_primary=fold[R["primary"]],
            tau_fold_range=[min(fold.values()), max(fold.values())],
            tau_unfolded_at_mean=float(np.interp(Em, EG, TC[R["primary"]])),
            v_g_mean=vm, v_g_rms=sv,
            weight_above_highest_level=float(Wp[Ep > E_HI].sum()))
        print(f"    {Kc:.3f}  {sx:4.2f}    {sE:.3f}    {Em:.3f}   "
              f"{fold[R['primary']]:+5.2f} ({min(fold.values()):+.2f} .. "
              f"{max(fold.values()):+.2f})        {vm:.3f}  {sv:.3f}    "
              f"{Wp[Ep > E_HI].sum():.2f}")

# ring geometry: packets launched d cells apart on N_x cells meet at
# t1 = d / 2v and again at t2 = t1 + N_x / 2v.  "Clean" means centres more
# than nsig sigma_x(t) apart, sigma_x(t)^2 = sigma_x^2 + (sigma_v t)^2.
W_IN, W_OUT, TAU_MAX = 10.0, 20.0, 10.0
print(f"[E] ring size for an incoming window of {W_IN:.0f} and an outgoing "
      f"window of {W_OUT:.0f} time units (allowing a delay of {TAU_MAX:.0f}):")
for sx in (0.75, 1.5, 2.0, 3.0):
    pk = Epk["packets"][f"resonant_sigx{sx}"]
    v, sv = pk["v_g_mean"], pk["v_g_rms"]
    sig = lambda t: np.sqrt(sx ** 2 + (sv * t) ** 2)
    for nsig in (4.0, 6.0):
        t1 = W_IN
        for _ in range(200):
            t1 = W_IN + nsig * sig(t1) / (2 * v)
        d = 2 * v * t1
        key = f"sigx{sx}_nsig{nsig:.0f}"
        if nsig * sv / (2 * v) >= 0.95:
            Epk["geometry"][key] = dict(no_clean_window=True,
                                        nsig_sigma_v_over_2v=float(
                                            nsig * sv / (2 * v)))
            print(f"    sigma_x = {sx:4.2f}, {nsig:.0f} sigma: none (the "
                  f"packets spread as fast as they separate, "
                  f"{nsig:.0f} sigma_v / 2v = {nsig*sv/(2*v):.2f})")
            continue
        nx = d
        for _ in range(2000):
            t2 = t1 + nx / (2 * v)
            need = (W_OUT + TAU_MAX + nsig * sig(t1) / (2 * v)
                    + nsig * sig(t2) / (2 * v))
            nx = 2 * v * need
        nx_i = int(np.ceil(max(nx, d + nsig * sx)))
        t2 = t1 + nx_i / (2 * v)
        t_end = t2 - nsig * sig(t2) / (2 * v)
        Epk["geometry"][key] = dict(
            separation_cells=float(d), t_first=float(t1), N_x_min=nx_i,
            N_s_min=2 * nx_i, qubits=4 * nx_i + 1, t_second=float(t2),
            t_end_of_clean_window=float(t_end),
            width_at_t_end_cells=float(sig(t_end)),
            shift_per_unit_delay_cells=float(v))
        print(f"    sigma_x = {sx:4.2f}, {nsig:.0f} sigma: launch {d:4.1f} "
              f"cells apart, first meeting t = {t1:4.1f}; N_x >= {nx_i} "
              f"(N_s = {2*nx_i}, {4*nx_i+1} qubits), evolve to t = {t_end:.0f}")

# wall-clock, from the logged solo-packet runs at N_s = 40, chi = 256, one
# core (data/stageB_j3{L,R}_run.log, file times of the outputs):
#   j3L: 90 units in 6.60 h (264 s per unit); j3R: 10.25 h (410 s per unit)
PER_UNIT_40 = (264.0, 410.0)
for key, g in Epk["geometry"].items():
    if g.get("no_clean_window"):
        continue
    hrs = [pu * (g["N_s_min"] / 40.0) * g["t_end_of_clean_window"] / 3600
           for pu in PER_UNIT_40]
    Epk["cost"][key] = dict(
        hours_per_run_chi256=hrs,
        hours_per_run_chi384=[h * (384 / 256) ** 3 for h in hrs],
        hours_per_run_chi512=[h * 8 for h in hrs])
g = Epk["cost"]["sigx1.5_nsig4"]
print(f"[E] wall-clock per single-core run, sigma_x = 1.5, 4 sigma: "
      f"{g['hours_per_run_chi256'][0]:.1f}-{g['hours_per_run_chi256'][1]:.1f} h "
      f"at chi = 256, {g['hours_per_run_chi384'][0]:.0f}-"
      f"{g['hours_per_run_chi384'][1]:.0f} h at 384, "
      f"{g['hours_per_run_chi512'][0]:.0f}-{g['hours_per_run_chi512'][1]:.0f} h "
      f"at 512 (linear in N_s and t, cubic in chi)")
Epk["cost"]["basis"] = dict(
    per_unit_seconds_ns40_chi256=list(PER_UNIT_40),
    source="data/stageB_j3L_run.log, data/stageB_j3R_run.log and the "
           "modification times of data/stageB_colldens_j3{L,R}_chi256_ns40"
           ".npz (2026-08-02/03); solo packets, dt = 0.25, one core each",
    scaling="linear in N_s and in t, chi^3; not measured beyond N_s = 40")
out["E_scoping"] = Epk

json.dump(out, open(OUTJ, "w"), indent=1)
np.savez_compressed(OUTZ, **RAST)
print("wrote", OUTJ, "and", OUTZ)
