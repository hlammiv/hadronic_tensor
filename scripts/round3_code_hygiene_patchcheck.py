"""Round-3 code hygiene: does paper/round3/findings/code_hygiene.patch do what
the findings file says?  Nothing in the repository is modified: the library,
the scripts and the small data files are copied to a temporary directory, the
patch is applied there, the patched scripts are run there, and their outputs
are compared with the round-2 reference numbers.

Checks (about one minute):

  apply        the patch applies cleanly to the current working tree
  phase        patched phase_shifts_v2.py against data/round2_ere.npz
  tables       patched predict_tables.py: thresholds, number of elastic
               points, cgkel points against data/round2_ere.npz, the two
               delay slopes of chai_elastic_delay.py
  rtlevels     patched rt_levels_luscher.py against data/round2_rtlevels.json
  factor       patched factorization.py: K-matrix parameters against
               data/round2_resonance.npz, marker scatter
  figure       patched cgkel_phase_figure.py runs
  gf           patched gf_engine.gf_band: Gram defect and f_1M, three calls
               at N_s = 16 and 20
  sv           patched exact.lowest_physical_states / spectroscopy.meson_band
               at N_s = 6, 8

  ns10         (only with --ns10, about 3.5 minutes) patched
               spectroscopy.meson_band at N_s = 10: band Gram defect, f_1M,
               and the site scatter of A(k', k) that scripts/ridge_model.py
               stores as `scatter`

  PYTHONPATH=. .venv/bin/python scripts/round3_code_hygiene_patchcheck.py [--ns10] [--keep]

Writes data/round3_code_hygiene_patchcheck.json.  The two-band ridge model
with and without the fix is in scripts/round3_code_hygiene.py, stage `sv`
(the fix emulated by monkey-patching); the test suite is run by hand (see
the findings file).
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PATCH = os.path.join(ROOT, "paper/round3/findings/code_hygiene.patch")
OUT = os.path.join(ROOT, "data/round3_code_hygiene_patchcheck.json")
PY = sys.executable
res = {}


def run(tmp, *cmd, **kw):
    env = dict(os.environ, PYTHONPATH=tmp, MPLBACKEND="Agg",
               OMP_NUM_THREADS=os.environ.get("OMP_NUM_THREADS", "4"))
    return subprocess.run(cmd, cwd=tmp, env=env, capture_output=True, text=True, **kw)


def fold(d):
    return (np.asarray(d) + np.pi / 2) % np.pi - np.pi / 2


tmp = tempfile.mkdtemp(prefix="r3_patchcheck_")
try:
    for d in ("htensor", "scripts"):
        shutil.copytree(os.path.join(ROOT, d), os.path.join(tmp, d),
                        ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copy(os.path.join(ROOT, "scripts_helpers_ridge.py"), tmp)
    shutil.copytree(os.path.join(ROOT, "data"), os.path.join(tmp, "data"),
                    ignore=shutil.ignore_patterns("work", "hw", "*.pkl", "*.png"))
    subprocess.run(["git", "init", "-q", "."], cwd=tmp, check=True)
    r = subprocess.run(["git", "apply", PATCH], cwd=tmp, capture_output=True, text=True)
    res["apply"] = dict(ok=r.returncode == 0, stderr=r.stderr.strip())
    print(f"apply: {'clean' if r.returncode == 0 else r.stderr}")
    if r.returncode:
        raise SystemExit(1)

    # ---------------------------------------------------------------- phase
    r = run(tmp, PY, "scripts/phase_shifts_v2.py")
    new = np.load(os.path.join(tmp, "data/phase_shifts_6vol.npz"))
    old = np.load(os.path.join(ROOT, "data/phase_shifts_6vol.npz"))
    ref = np.load(os.path.join(ROOT, "data/round2_ere.npz"))
    res["phase"] = dict(
        returncode=r.returncode, n_rows=int(len(new["rows"])),
        max_abs_diff_vs_round2_ere=float(np.abs(new["rows"] - ref["prod_ref"]).max()),
        max_delta_shift_vs_stored=float(np.abs(new["rows"][:, 4] - old["rows"][:, 4]).max()),
        M=float(new["M"]), MPRIME=float(new["MPRIME"]))
    print("phase:", res["phase"])

    # --------------------------------------------------------------- tables
    r = run(tmp, PY, "scripts/predict_tables.py")
    pt = np.load(os.path.join(tmp, "data/predict_tables.npz"), allow_pickle=True)
    po = np.load(os.path.join(ROOT, "data/predict_tables.npz"), allow_pickle=True)
    tb = dict(returncode=r.returncode)
    for tag in ("dhk", "cgkel", "cgkinA", "cgkinB"):
        tb[tag] = dict(thr_patched=float(pt[f"{tag}_thr"]), thr_stored=float(po[f"{tag}_thr"]),
                       n_points_patched=int(len(pt[f"{tag}_points"])),
                       n_points_stored=int(len(po[f"{tag}_points"])))
    cg, cref = pt["cgkel_points"], ref["cgkel_ref"]
    tb["cgkel"]["max_abs_delta_diff_vs_round2_ere"] = float(
        np.abs(fold(cg[:, 3] - cref[:, 4])).max()) if len(cg) == len(cref) else None
    for lab, P in (("patched", cg), ("stored", po["cgkel_points"])):
        dl = np.where((P[:, 1] > 4.95) & (P[:, 3] > 0), P[:, 3] - np.pi, P[:, 3])
        tb["cgkel"][f"two_ddelta_dE_{lab}"] = {
            f"{a:.2f}-{b:.2f}": float(2 * np.polyfit(P[(P[:, 1] > a) & (P[:, 1] < b), 1],
                                                     dl[(P[:, 1] > a) & (P[:, 1] < b)], 1)[0])
            for a, b in ((4.78, 4.95), (5.00, 5.15))}
    tb["dhk"]["sub_threshold_lines"] = [l.strip() for l in r.stdout.splitlines()
                                        if "sub-threshold level" in l][:2]
    res["tables"] = tb
    print("tables:", json.dumps(tb, indent=1))

    # ------------------------------------------------------------- rtlevels
    r = run(tmp, PY, "scripts/rt_levels_luscher.py")
    jn = json.load(open(os.path.join(tmp, "data/rt_levels_luscher.json")))
    jo = json.load(open(os.path.join(ROOT, "data/rt_levels_luscher.json")))
    j2 = json.load(open(os.path.join(ROOT, "data/round2_rtlevels.json")))
    res["rtlevels"] = dict(returncode=r.returncode, rms_patched=jn["rms_delta_diff_p0"],
                           rms_stored=jo["rms_delta_diff_p0"], rms_round2=j2["rms_delta_diff_p0"])
    print("rtlevels:", res["rtlevels"])

    # --------------------------------------------------------------- factor
    r = run(tmp, PY, "scripts/factorization.py")
    fn = np.load(os.path.join(tmp, "data/factorization_cgkA.npz"))
    fo = np.load(os.path.join(ROOT, "data/factorization_cgkA.npz"))
    th = np.load(os.path.join(ROOT, "data/round2_resonance.npz"), allow_pickle=True)["theta"]
    kline = [l for l in r.stdout.splitlines() if l.startswith("K-matrix fit")]

    def scatter(c):
        s = c["ns"] >= 14
        o = np.argsort(c["E"][s])
        x, y = c["E"][s][o], c["F2"][s][o]
        rr = (y - np.polyval(np.polyfit(x, y, 4), x)) / y
        return [float(np.sqrt(np.mean(rr ** 2))), float(np.abs(rr).max())]

    res["factor"] = dict(returncode=r.returncode, kmatrix_line=kline[0] if kline else None,
                         round2_theta=[float(x) for x in th],
                         marker_scatter_rms_max_patched=scatter(fn),
                         marker_scatter_rms_max_stored=scatter(fo),
                         used_raw_spectra=sorted(f for f in os.listdir(os.path.join(tmp, "data"))
                                                 if f.startswith("fact_raw_ns")))
    print("factor:", res["factor"])

    # --------------------------------------------------------------- figure
    r = run(tmp, PY, "scripts/cgkel_phase_figure.py")
    res["figure"] = dict(returncode=r.returncode, stdout=r.stdout.strip().splitlines()[-2:])
    print("figure:", res["figure"])

    # ------------------------------------------------------------ gf and sv
    code = r"""
import json, numpy as np
from htensor import Z2Lattice, exact, spectroscopy
from htensor import gf_engine as gfe
M0, G2, ETA = 0.7, 1.1, 1.3
def gram(vs):
    S = np.array(vs); return float(np.abs(S.conj() @ S.T - np.eye(len(S))).max())
z = np.load("data/wp10reg_params_k1.26_L3.npz", allow_pickle=True)
out = {"gf": {}, "sv": {}}
for ns in (16, 20):
    sp = gfe.GFSpace(Z2Lattice(ns, pbc=True)); rows = []
    for rep in range(3):
        band = gfe.gf_band(sp, M0, G2, ETA)
        mem = [band["vacuum"]] + [s for ms in band["multiplets"] for s in ms]
        mix = gfe.gf_optimize_interpolator(sp, band, k0=float(z["k0"]), sigma_x=float(z["sigma"]), x0=ns // 4)
        rows.append(dict(gram=gram(mem), f1M=float(mix["band_fraction"])))
    out["gf"][ns] = rows
for ns in (6, 8):
    lat = Z2Lattice(ns, pbc=True)
    e, v = exact.lowest_physical_states(lat, M0, G2, ETA, k=2 * lat.nx + 4)
    band = spectroscopy.meson_band(lat, M0, G2, ETA)
    T2 = [spectroscopy.translate(s, lat) for s in band["states"]]
    out["sv"][ns] = dict(eigsh_gram=gram(list(v.T)), band_gram=gram([band["vacuum"]] + band["states"]),
                         t2_residual=max(float(np.linalg.norm(t - np.vdot(s, t) * s))
                                         for s, t in zip(band["states"], T2)))
print("JSON" + json.dumps(out))
"""
    r = run(tmp, PY, "-c", code)
    line = [l for l in r.stdout.splitlines() if l.startswith("JSON")]
    res["library"] = json.loads(line[0][4:]) if line else dict(error=r.stderr[-2000:])
    print("library:", json.dumps(res["library"], indent=1))

    # ------------------------------------------- N_s = 10 statevector (--ns10)
    # the 'structural checks' block of scripts/ridge_model.py with the patched
    # library (one matrix-free eigsh at 21 qubits, about 3.5 minutes)
    if "--ns10" in sys.argv:
        code10 = r"""
import json, numpy as np
from htensor import Z2Lattice, exact, spectroscopy
from htensor import currents as cur
M0, G2, ETA = 0.7, 1.1, 1.3
lat = Z2Lattice(10, pbc=True); vc = 4
band = spectroscopy.meson_band(lat, M0, G2, ETA, n_states=14, matrix_free=True)
sts = band["states"]
S = np.array([band["vacuum"]] + sts)
Mv = np.array([[[np.vdot(sp, exact.apply_pauli_sum(cur.charge_density(lat, v), s)) for s in sts]
                for sp in sts] for v in range(lat.ns)])
out = {"band_gram": float(np.abs(S.conj() @ S.T - np.eye(len(S))).max())}
for name, k0 in (("rest", 0.0), ("boosted", 2 * np.pi / 5)):
    mix = spectroscopy.optimize_interpolator(lat, band, k0=k0, sigma_x=0.75, x0=2)
    out["f1M_" + name] = float(mix["band_fraction"])
    if name == "rest":
        wp0, _ = spectroscopy.meson_wavepacket(lat, band, k0=0.0, sigma_x=0.75, x0=2, mix=mix["mix"])
f0 = np.array([np.vdot(s, wp0) for s in sts]); U = np.exp(1j * np.angle(f0))
ks = band["k"]; x_v = (np.arange(lat.ns) - vc) / 2
Am = np.array([(-1) ** v * np.exp(-1j * (ks[None, :] - ks[:, None]) * x_v[v])
               * (np.conj(U)[:, None] * Mv[v] * U[None, :]) for v in range(lat.ns)])
Amean = Am.mean(axis=0)
out["v_scatter"] = float(np.abs(Am - Amean).max() / np.abs(Amean).max())
out["A_diag_times_nx"] = [float(x) for x in np.real(np.diag(Amean)) * lat.nx]
print("JSON" + json.dumps(out))
"""
        r = run(tmp, PY, "-c", code10)
        line = [l for l in r.stdout.splitlines() if l.startswith("JSON")]
        res["ns10"] = json.loads(line[0][4:]) if line else dict(error=r.stderr[-2000:])
        res["ns10"]["stored_v_scatter"] = float(
            np.load(os.path.join(ROOT, "data/ridge_model_ns10.npz"))["scatter"])
        print("ns10:", res["ns10"])
finally:
    if "--keep" in sys.argv:
        print(f"kept {tmp}")
    else:
        shutil.rmtree(tmp, ignore_errors=True)

json.dump(res, open(OUT, "w"), indent=1)
print(f"wrote {OUT}")
