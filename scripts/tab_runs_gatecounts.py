"""Two-qubit gate counts of the submitted hardware circuits behind Table III
(tab:runs of paper/main_v4.tex), and linear fits gates = a*n + b with
n = t/dt Trotter steps (dt = 0.5 on hardware).

Sources (read only):
  data/hw/gate_audit.json                         packet runs (kingston/marrakesh/fez)
  data/hw/runs/kingston/2026-12-20/jobs/*/*.json  December vacuum runs (n2q per pub)

Output: data/tab_runs_gatecounts.txt
"""
import collections
import glob
import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "data", "tab_runs_gatecounts.txt")
DT = 0.5
lines = []


def say(s=""):
    print(s)
    lines.append(s)


def fit(name, pts):
    """pts: list of (n, gates).  Least-squares line, residuals in gates and %."""
    n = np.array([p[0] for p in pts], float)
    g = np.array([p[1] for p in pts], float)
    a, b = np.polyfit(n, g, 1)
    r = g - (a * n + b)
    rel = np.abs(r) / g
    say(f"  {name:44s} a={a:7.1f}  b={b:7.1f}  max|res|={np.abs(r).max():5.1f} gates"
        f" ({100 * rel.max():.2f}%)  pts={[(int(x), int(y)) for x, y in pts]}")
    return a, b


# ---------------------------------------------------------------- vacuum
say("== Vacuum runs, kingston 2026-12-20 (n2q of every pub; evolved and mirror)")
vac = collections.defaultdict(set)
for f in sorted(glob.glob(os.path.join(ROOT, "data/hw/runs/kingston/2026-12-20/jobs/*/*.json"))):
    d = json.load(open(f))
    cur = "J1J1" if d["tag"].startswith("j1") else "J0J0"
    for p in d["pubs"].values():
        vac[(cur, d["ns"], p["n_steps"], p["mirror"], p["family"])].add(p["n2q"])
for k in sorted(vac):
    say(f"  {k}: {sorted(vac[k])}")
say()
say("  Mirrors have the same count as the evolved circuit (+-1 gate in J0J0 'plain').")
for cur in ("J1J1", "J0J0"):
    for ns in (20, 50):
        ev = {}
        for (c, s, n, m, fam), v in vac.items():
            if c == cur and s == ns and not m and fam != "plain":
                ev[n] = max(v)
        ns_list = sorted(ev)
        say(f"  {cur} Ns={ns}: steps {ns_list}, t = {[n * DT for n in ns_list]}")
        fit(f"{cur} Ns={ns}, n>=1", [(n, ev[n]) for n in ns_list if n >= 1])
        a, b = np.polyfit([n for n in ns_list if n >= 1], [ev[n] for n in ns_list if n >= 1], 1)
        say(f"    n=0 (insertion only): {ev[0]}, formula gives {b:.0f}, offset {ev[0] - b:+.0f}")
say()

# ---------------------------------------------------------------- packet runs
say("== Packet runs (data/hw/gate_audit.json): evolved circuits t*, unique per job")
ga = json.load(open(os.path.join(ROOT, "data/hw/gate_audit.json")))
seen = set()
cz_pts, rzz_pts, rzz_only = [], [], []
for r in ga:
    names = r["name"] if isinstance(r["name"], list) else [r["name"]]
    for nm in names:
        if not isinstance(nm, str):
            continue
        key = (r["tag"], nm)
        if key in seen:
            continue
        seen.add(key)
        ops = r["ops"]
        frac = "rzz" in ops
        say(f"  {r['tag'][:32]:32s} {r['backend'][4:]:9s} {nm:5s} shots={r['shots']:6d} n2q={r['n2q']:5d}"
            f" cz={ops.get('cz', 0):5d} rzz={ops.get('rzz', 0):5d} depth2q={r['depth2q']}")
        if nm.startswith("t") and nm != "t0.0":
            n = int(round(float(nm[1:]) / DT))
            (rzz_pts if frac else cz_pts).append((n, r["n2q"]))
            if frac:
                rzz_only.append((n, ops["rzz"]))
say()
say("== Fits gates = a n + b, n = t/0.5 (packet, evolved circuits, n >= 1)")
fit("packet CZ basis (E and S, all jobs)", cz_pts)
fit("packet CZ basis, E jobs only (1964,2714,4232)", [(1, 1964), (2, 2714), (4, 4232)])
fit("packet fractional basis, total 2q", rzz_pts)
fit("packet fractional basis, RZZ only", rzz_only)
say("  packet CZ at n=0 (prep + insertion gadget): 1064;  preparation alone: 1024")
say()
say("Per-step slopes: vacuum 9 N_s exactly (180, 450); packet CZ ~15 N_s; fractional ~12 N_s.")

open(OUT, "w").write("\n".join(lines) + "\n")
print(f"\nwrote {OUT}")
