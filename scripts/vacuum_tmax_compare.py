"""Compare the ns=50 vacuum tensor at t_max = 6 (published) and t_max = 8.

Inputs: the published raw file data/w00_vac_ns50.npz and an extension file
from run_w00_vacuum_ns50_extend.py.  Two things are done to the published
rows before use:

  * The July id-term repair (fix_id_term.py) used probe column 24, but this
    run inserts at site vc = 25.  The stored rows therefore carry
    id_b[j] * (d25 - d24) where d_v = <J0_v(t)> - <J0_v(0)>.  It is undone
    exactly from the stored one-point data (checked against recomputed
    slices to 4e-5).
  * Nothing else.

Prints the meson-line peak positions at q1 = pi/2 and pi with the window-
scan spread (the numbers quoted in the paper), the size of the imaginary
part, the equal-time sum rule at the three smallest momenta, and writes the
merged raw file.

  PYTHONPATH=. .venv/bin/python scripts/vacuum_tmax_compare.py EXT.npz OUT_MERGED.npz
"""
import sys
from pathlib import Path

import numpy as np

from htensor import Z2Lattice, analysis

ext_path, out_path = sys.argv[1], sys.argv[2]
if Path(out_path).exists():
    raise SystemExit(f"refusing to overwrite {out_path}")
b = dict(np.load("data/w00_vac_ns50.npz"))
ns, vc = int(b["ns"]), int(b["vc"])
lat = Z2Lattice(ns, pbc=True)
idb = 0.5 * (-1.0) ** np.arange(ns)
op = b["probe_1pt"]
delta = (op[:, 24] - op[0, 24]) - (op[:, vc] - op[0, vc])
corr6 = b["corr"] + delta[:, None] * idb[None, :]
print("id-term column repair, delta(t):", np.round(delta.real, 5))

e = np.load(ext_path)
times8 = np.concatenate([b["times"], e["times"]])
corr8 = np.concatenate([corr6, e["corr"]], axis=0)
one8 = np.concatenate([op, e["probe_1pt"]], axis=0)
assert np.allclose(np.diff(times8), 0.5)

x = analysis.ring_fold((np.arange(ns) - vc) / 2, lat.nx)
FACT = (0.75, 1.0, 1.5)


def report(tag, times, corr, one):
    c = analysis.subtract(corr, None, one, complex(b["insert_1pt"]))
    tf, cf = analysis.complete_time(analysis.CorrelatorGrid(times, x, c))
    st, sx = times[-1] / 3.0, lat.nx / 6.0
    q0 = np.arange(2.0, 4.0001, 0.001)
    print(f"--- {tag}: {len(times)} slices, t_max = {times[-1]}, "
          f"sigma_t = {st:.3f} (sigma_E = {1/st:.3f})")
    for name, q in (("pi/2", np.pi / 2), ("pi", np.pi)):
        pk = []
        for f in FACT:
            w = analysis.windowed_ft(tf, x, cf, q0, np.array([q]), f * st, f * sx).real[:, 0]
            pk.append(q0[np.argmax(w)])
        print(f"  q1 = {name}: peak q0 = {pk[1]:.4f}, window scan {min(pk):.4f}..{max(pk):.4f} "
              f"(half range {np.ptp(pk)/2:.4f})")
    q0g = np.arange(-0.5, 5.501, 0.04)
    q1g = 2 * np.pi * np.arange(0, lat.nx // 2 + 1) / lat.nx
    W, sp = analysis.window_scan(tf, x, cf, q0g, q1g, st, sx)
    print(f"  max|Im W| / max Re W = {np.abs(W.imag).max()/W.real.max():.1e}")
    # full width at half maximum of the line at the zone boundary
    w = W.real[:, -1]
    above = q0g[w > w.max() / 2]
    print(f"  line FWHM at q1 = {q1g[-1]:.2f}: {above.max()-above.min():.2f}")
    q1s = 2 * np.pi * np.array([1, 2, 3]) / lat.nx
    q0f = np.arange(-8.0, 8.001, 0.02)
    Wf = analysis.windowed_ft(tf, x, cf, q0f, q1s, st, sx)
    lhs = np.trapezoid(Wf.real, q0f, axis=0) / (2 * np.pi)
    rhs = np.array([np.sum(0.5 * np.exp(-1j * q * x) * np.exp(-x**2 / (2 * sx**2)) * c[0]).real
                    for q in q1s])
    print("  sum rule ratio at the three smallest q1:", np.round(lhs / rhs, 5))
    return q0g, q1g, W, sp


report("published rows as stored", b["times"], b["corr"], op)
report("published rows, column repair", b["times"], corr6, op)
report("extended", times8, corr8, one8)
np.savez(out_path, times=times8, corr=corr8, probe_1pt=one8,
         insert_1pt=b["insert_1pt"], ns=ns, vc=vc, m0=b["m0"], g2=b["g2"],
         eta=b["eta"], dt_target=b["dt_target"], trunc=b["trunc"],
         thetas=b["thetas"], idfix=np.int64(2))
print("wrote", out_path)
