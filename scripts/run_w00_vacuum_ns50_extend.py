"""Extend the ns=50 vacuum-polarization run to later times.

Reuses the stored vacuum angles of an existing run (no re-optimization) and
computes only the requested time slices with the same settings as
run_w00_vacuum_ns50.py.  --check recomputes one stored slice first and prints
the largest deviation from the stored row, so the extension is known to
continue the same calculation before any new slice is trusted.  --merge
writes a combined file (stored slices followed by the new ones).

  PYTHONPATH=. .venv/bin/python scripts/run_w00_vacuum_ns50_extend.py \
      data/w00_vac_ns50.npz --times 6.5 7.0 7.5 8.0 --check 0.5 \
      --out data/mps/runs/vacuum/<dir>/w00_vac_ns50_ext.npz \
      --merge data/mps/runs/vacuum/<dir>/w00_vac_ns50_tmax8.npz

Output files must not already exist.
"""

import argparse
import time
from pathlib import Path

import numpy as np

from htensor import Z2Lattice, stateprep, backends
from htensor import currents as cur

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("base")
p.add_argument("--times", type=float, nargs="*", default=[])
p.add_argument("--check", type=float, default=None)
p.add_argument("--out", required=True)
p.add_argument("--merge", default=None)
args = p.parse_args()
for f in (args.out, args.merge):
    if f and Path(f).exists():
        raise SystemExit(f"refusing to overwrite {f}")
Path(args.out).parent.mkdir(parents=True, exist_ok=True)

b = np.load(args.base)
M0, G2, ETA = float(b["m0"]), float(b["g2"]), float(b["eta"])
NS, vc = int(b["ns"]), int(b["vc"])
DT_TARGET, TRUNC = float(b["dt_target"]), float(b["trunc"])
thetas = b["thetas"]

lat = Z2Lattice(NS, pbc=True)
prep = stateprep.vacuum_ansatz(lat, thetas)
probes = [cur.charge_density(lat, v) for v in range(NS)]
insert = cur.charge_density(lat, vc)
t0 = time.time()


def slice_(t):
    return backends.hadamard_correlator_aer(
        lat, prep, insert, probes, M0, G2, ETA, [t], dt_target=DT_TARGET,
        method="matrix_product_state", mps_trunc=TRUNC,
        stationary_1pt=False if t == 0.0 else True)


if args.check is not None:
    i = int(np.argmin(np.abs(b["times"] - args.check)))
    d = slice_(float(b["times"][i]))
    dc = np.max(np.abs(d.correlator[0] - b["corr"][i]))
    dp = np.max(np.abs(d.probe_expect[0] - b["probe_1pt"][i]))
    print(f"[{time.time()-t0:6.0f}s] check t={b['times'][i]:.1f}: "
          f"max|dcorr| = {dc:.2e}, max|d1pt| = {dp:.2e}, "
          f"d insert_1pt = {abs(d.insert_expect - complex(b['insert_1pt'])):.2e}",
          flush=True)

rows = []
for t in args.times:
    d = slice_(t)
    rows.append(d)
    print(f"[{time.time()-t0:6.0f}s] t={t:4.1f} done  "
          f"C(t, x=0) = {d.correlator[0, vc]:.6f}", flush=True)
    np.savez(args.out + ".partial.npz", times=np.array(args.times[:len(rows)]),
             corr=np.concatenate([r.correlator for r in rows], axis=0),
             probe_1pt=np.concatenate([r.probe_expect for r in rows], axis=0))

if rows:
    times = np.array(args.times)
    corr = np.concatenate([r.correlator for r in rows], axis=0)
    one = np.concatenate([r.probe_expect for r in rows], axis=0)
    meta = dict(insert_1pt=rows[0].insert_expect, ns=NS, vc=vc, m0=M0, g2=G2,
                eta=ETA, dt_target=DT_TARGET, trunc=TRUNC, thetas=thetas)
    np.savez(args.out, times=times, corr=corr, probe_1pt=one, **meta)
    print(f"[{time.time()-t0:6.0f}s] saved {args.out}", flush=True)
    if args.merge:
        np.savez(args.merge, times=np.concatenate([b["times"], times]),
                 corr=np.concatenate([b["corr"], corr], axis=0),
                 probe_1pt=np.concatenate([b["probe_1pt"], one], axis=0),
                 insert_1pt=b["insert_1pt"], ns=NS, vc=vc, m0=M0, g2=G2,
                 eta=ETA, dt_target=DT_TARGET, trunc=TRUNC, thetas=thetas,
                 idfix=np.int64(1), base=str(args.base))
        print(f"saved {args.merge}", flush=True)
