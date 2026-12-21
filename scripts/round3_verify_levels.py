"""Round-3 verifier, stage 1: (R, S)-resolved P = 0 levels and the one-meson
band from the independent exact diagonalization of round3_verify_ed.py.
Writes data/round3_verify_scattering_levels.npz.

  OMP_NUM_THREADS=4 .venv/bin/python scripts/round3_verify_levels.py [prod|chai] [ns ...]
"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from round3_verify_ed import meson_band, p0_sectors          # noqa: E402

OUTF = "data/round3_verify_scattering_levels.npz"
COUP = dict(prod=(0.7, 1.1, 1.3), chai=(0.1, 0.4, 1.0))
NLEV = dict(prod=30, chai=44)
tags = [a for a in sys.argv[1:] if a in COUP] or ["prod", "chai"]
vols = [int(a) for a in sys.argv[1:] if a.isdigit()] or [8, 10, 12, 14, 16, 18, 20, 22]
t0 = time.time()
for tag in tags:
    for ns in vols:
        out = dict(np.load(OUTF)) if os.path.exists(OUTF) else {}
        if f"{tag}_ns{ns}_R+1_S+1" in out and "--force" not in sys.argv:
            continue
        lev, chk, e0 = p0_sectors(ns, COUP[tag], NLEV[tag])
        new = {}
        for key, w in lev.items():
            new[f"{tag}_ns{ns}_R{key[0]:+d}_S{key[1]:+d}"] = w
        print(tag, ns, "dim", chk["dim"], "vacuum sector", chk["vacuum_sector_R_S"],
              "[H,S]", chk["comm_H_S"], "[H,R]", chk["comm_H_R"],
              f"{time.time() - t0:.1f}s", flush=True)
        if ns >= 12:
            xs, Es, _ = meson_band(ns, COUP[tag])
            new[f"{tag}_band_x_ns{ns}"] = xs
            new[f"{tag}_band_E_ns{ns}"] = Es
            print("   band done", f"{time.time() - t0:.1f}s", flush=True)
        out = dict(np.load(OUTF)) if os.path.exists(OUTF) else {}
        out.update(new)
        np.savez(OUTF, **out)
