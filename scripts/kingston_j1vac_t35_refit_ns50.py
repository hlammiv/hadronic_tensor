"""Refit the N_s=50 q=0 J1J1 damped cosine with the 2026-12-21 t=3.5 Kingston point appended.
The t=3.5 point (cal -0.1549 +- 0.0148, ideal -0.3422) is from scripts/kingston_j1vac_t35_analyze_ns50.py,
the same estimator as kingston_j1vac_figure.per_bond."""
import glob, sys
import numpy as np
sys.path.insert(0, "scripts")
import kingston_j1vac_figure as K
cname, pat = K.RUNS[50]
Cm, Vm, Ce, d = K.per_bond(cname, 50, sorted(glob.glob(f"{K.RAW}/{pat}")))
win = np.abs(d) <= K.WIN
G, Ge, Gx = Cm[:, win].sum(1), np.sqrt(Vm[:, win].sum(1)), Ce[:, win].sum(1)
for lab, ts, y, e, yx in (("t<=3 ", K.TS, G, Ge, Gx),
                          ("t<=3.5", np.append(K.TS, 3.5), np.append(G, -0.1549), np.append(Ge, 0.0148), np.append(Gx, -0.3422))):
    K.TS = ts
    p, sw, cv = K.fit(y, e, cov=True)
    pe, _ = K.fit(yx, None)
    print(f"{lab}: omega {p[1]:.3f}({sw:.3f})  gamma {p[3]:.3f}({np.sqrt(cv[3,3]):.3f})  A {p[0]:.3f}   ideal-circuit omega {pe[1]:.3f}")
    print("   hw/ideal per t:", " ".join(f"{t:.1f}:{a/b:.2f}" for t, a, b in zip(ts, y, yx)))
