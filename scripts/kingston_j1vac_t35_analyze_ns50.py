"""Kingston t=3.5 (N_s=50 J1J1 ext, jobs dck8v4s/dck8v5s): kappa at the insertion, calibrated zero-momentum
sum over |b-c|<=3 vs the ideal circuit, shot error. Same estimator as scripts/kingston_j1vac_figure.py."""
import glob, sys
import numpy as np
from htq_hw import circuits as Cc
from htq_hw.analyze import FAMILY_COEFF, IdealGrid, load_job_bits, pub_name
from htq_hw.model import Lattice
cname, ns, DT, WIN = "kgv_j1_ns50_x25_ext", 50, 0.5, 3
card = Cc.load_card(cname); eta = card["couplings"]["eta"]; c = card["center"]
g = {f: IdealGrid(f"htq_hw/cards/{cname}/ideal_{f}.npz") for f in ("j1p1", "j1p2")}
d = np.array([((b - c + ns // 2) % ns) - ns // 2 for b in range(ns)]); win = np.abs(d) <= WIN
for T in sys.argv[1:]:
    t = float(T)
    files = ["data/hw/htq_bits_dck8v4sf4m3s73cfrdig.npz", "data/hw/htq_bits_dck8v5sf4m3s73cfrdjg.npz"]
    jobs = [load_job_bits(p, Lattice(ns), eta=eta, card=cname) for p in files]
    C, V, ks, Cr = np.zeros(ns), np.zeros(ns), [], np.zeros(ns)
    for s in ("XYA", "XYB"):
        for job in jobs:
            mn = pub_name("j1p1", t, True, s, "X", DT)
            if not job.has(mn):
                continue
            m = job.est(mn, s)
            a = g["j1p1"].sx_ideal0("J1", int(m["term"][c]))[c]
            k, ke = m["xT"][c] / a, m["xT_err"][c] / abs(a)
            ks.append((s, k, ke))
            for f in g:
                p = job.est(pub_name(f, t, False, s, "X", DT), s)
                co = FAMILY_COEFF[f] * eta * eta / 4 * np.where(p["term"] == 1, 1.0, -1.0)
                C += co * p["xT"] / k
                Cr += co * p["xT"]
                V += co ** 2 * (p["xT_err"] ** 2 + (p["xT"] * ke / k) ** 2) / k ** 2
    Ce = sum(FAMILY_COEFF[f] * eta * eta / 4 * (g[f].vec("XT1", t) - g[f].vec("XT2", t)) for f in g)
    S, Se, Sx, Sr = C[win].sum(), np.sqrt(V[win].sum()), Ce[win].sum(), Cr[win].sum()
    print(f"t={t}: kappa {[(s, round(k,3), round(ke,3)) for s,k,ke in ks]}")
    print(f"   sum|b-c|<=3: cal {S:+.4f} +- {Se:.4f}   raw {Sr:+.4f}   ideal {Sx:+.4f}   cal/ideal {S/Sx:.3f}   raw/ideal {Sr/Sx:.3f}")
    print(f"   per-bond cal-ideal rms {np.sqrt(np.mean((C-Ce)[win]**2)):.4f}, max|ideal| {np.abs(Ce[win]).max():.4f}")
