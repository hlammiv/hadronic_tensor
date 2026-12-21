"""Read-only: date, backend, primitive, runtime options and physical layout of every hardware job.

Companion to hw_gate_audit.py (which stores the gate counts of the submitted circuits).  Fetches each
job listed in data/hw/*.json from the IBM account and records what the paper's Sec. VII states about
mitigation and layout.  Nothing is submitted and no QPU time is used.

  PYTHONPATH=. .venv/bin/python scripts/hw_job_metadata.py OUT.json
"""
import glob
import json
import os
import sys

from qiskit_ibm_runtime import QiskitRuntimeService

out_path = sys.argv[1]
if os.path.exists(out_path):
    sys.exit(f"{out_path} exists; not overwriting")

jobs = []
for path in sorted(glob.glob("data/hw/*.json")):
    if "gate_audit" in path or "job_metadata" in path:
        continue
    try:
        d = json.load(open(path))
    except Exception:
        continue
    if not isinstance(d, dict):
        continue
    tag = os.path.basename(path).replace(".json", "")
    if "job_id" in d:
        jobs.append((tag, d["job_id"]))
    for sub in d.get("jobs", []):
        if isinstance(sub, dict) and "job_id" in sub:
            jobs.append((f"{tag}:{'+'.join(sub.get('names', []))}", sub["job_id"]))

svcs = []
for name in (None, "edu", "prev-2025"):
    try:
        svcs.append((name or "default", QiskitRuntimeService(name=name) if name else QiskitRuntimeService()))
    except Exception as e:
        print(f"  (account {name}: {type(e).__name__})")


def plain(o, depth=0):
    """JSON-safe copy of an options tree."""
    if depth > 6:
        return str(type(o).__name__)
    if isinstance(o, dict):
        return {str(k): plain(v, depth + 1) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [plain(v, depth + 1) for v in o][:20]
    if isinstance(o, (str, int, float, bool)) or o is None:
        return o
    return str(o)[:80]


def active(circ):
    used = set()
    for inst in circ.data:
        if inst.operation.name in ("barrier", "delay"):
            continue
        for q in inst.qubits:
            used.add(circ.find_bit(q).index)
    return sorted(used)


out = []
for tag, jid in jobs:
    job = acct = None
    for nm, s in svcs:
        try:
            job, acct = s.job(jid), nm
            break
        except Exception:
            pass
    if job is None:
        print(f"{tag:40s} {jid}  UNAVAILABLE")
        out.append(dict(tag=tag, job_id=jid, available=False))
        continue
    rec = dict(tag=tag, job_id=jid, available=True, account=acct)
    try:
        rec["created"] = str(job.creation_date)
        rec["backend"] = job.backend().name if job.backend() else None
        rec["program"] = getattr(job, "program_id", None) or getattr(job, "primitive_id", None)
        rec["status"] = str(job.status())
    except Exception as e:
        rec["meta_error"] = type(e).__name__
    try:
        inp = job.inputs
        rec["options"] = plain(inp.get("options", {}))
        pubs = inp.get("pubs", [])
        rec["n_pubs"] = len(pubs)
        lay = []
        for p in pubs:
            c = p[0] if isinstance(p, (list, tuple)) else getattr(p, "circuit", p)
            a = active(c)
            meas = sorted(c.find_bit(i.qubits[0]).index for i in c.data if i.operation.name == "measure")
            lay.append(dict(n_active=len(a), active=a, n_measured=len(meas), shots=(p[-1] if isinstance(p, (list, tuple)) and isinstance(p[-1], int) else None)))
        same = all(l["active"] == lay[0]["active"] for l in lay) if lay else None
        rec["same_layout_all_pubs"] = same
        rec["layout"] = lay[0]["active"] if lay else None
        rec["pub_layouts"] = None if same else [l["active"] for l in lay]
        rec["n_active"] = [l["n_active"] for l in lay]
        rec["pub_shots"] = [l["shots"] for l in lay]
    except Exception as e:
        rec["inputs_error"] = f"{type(e).__name__}: {str(e)[:120]}"
    o = rec.get("options", {})
    print(f"{tag[:40]:40s} {rec.get('created','?')[:16]} {rec.get('backend')} {rec.get('program')} pubs={rec.get('n_pubs')} "
          f"twirl={json.dumps(o.get('twirling'))} dd={json.dumps(o.get('dynamical_decoupling'))} res={json.dumps(o.get('resilience'))}")
    out.append(rec)
json.dump(out, open(out_path, "w"), indent=1)
print("wrote", out_path, len(out), "jobs")
