"""Round-3 code hygiene, part (c): which data files can no script regenerate?

Static scan, nothing is executed.  For every file under data/ (data/work/
excluded: working state by data/README.md) it looks for a script in the
repository that names the file in a string literal, f-strings included
(`f"data/deep_levels_{tag}_ns{ns}.npz"` matches every instance), and
classifies each mention:

  writer   the literal sits in a statement that writes (savez, save, dump,
           savefig, to_csv, write_text, open(..., "w"), or an assignment
           whose name is later passed to one of those)
  reader   the literal sits only in loads
  mention  docstring / comment / print

A file with no writer is a candidate for "cannot be regenerated"; the list
is then reviewed by hand in paper/round3/findings/code_hygiene.md (the scan
cannot see writers that build names from argv).

  PYTHONPATH=. .venv/bin/python scripts/round3_code_hygiene_provenance.py

Writes data/round3_code_hygiene_provenance.json.  Reads only.
"""
import ast
import json
import os
import re
import subprocess

ROOTS = ["scripts", "htensor", "htq_hw", "tests", "."]
WRITE_CALLS = {"savez", "savez_compressed", "save", "dump", "savefig",
               "to_csv", "write_text", "write_bytes", "savetxt", "write",
               "write_record", "copy", "copyfile", "move", "replace",
               "rename", "tofile"}
READ_CALLS = {"load", "loads", "read_text", "loadtxt", "open", "exists",
              "read_csv", "imread", "genfromtxt", "read_bytes", "isfile"}


def py_files():
    out = []
    for r in ROOTS:
        if r == ".":
            out += [f for f in os.listdir(".") if f.endswith(".py")]
            continue
        for d, _, fs in os.walk(r):
            if "__pycache__" in d or ".venv" in d:
                continue
            out += [os.path.join(d, f) for f in fs if f.endswith(".py")]
    return sorted(out)


def literal_regex(node):
    """Regex for a Str / f-string node, or None."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return re.escape(node.value), node.value
    if isinstance(node, ast.JoinedStr):
        rx, txt = "", ""
        for v in node.values:
            if isinstance(v, ast.Constant):
                rx += re.escape(str(v.value)); txt += str(v.value)
            else:
                rx += r"[^/]*?"; txt += "{}"
        return rx, txt
    return None


def stmt_kind(stmt, names_written):
    """writer / reader / other for the statement containing a literal."""
    calls = [c for c in ast.walk(stmt) if isinstance(c, ast.Call)]
    fn = set()
    for c in calls:
        f = c.func
        fn.add(f.attr if isinstance(f, ast.Attribute)
               else getattr(f, "id", ""))
        if getattr(f, "id", "") == "open" or (isinstance(f, ast.Attribute)
                                              and f.attr == "open"):
            modes = [a.value for a in c.args[1:2]
                     if isinstance(a, ast.Constant)]
            modes += [k.value.value for k in c.keywords if k.arg == "mode"
                      and isinstance(k.value, ast.Constant)]
            if any(isinstance(m, str) and ("w" in m or "a" in m) for m in modes):
                fn.add("__openw__")
    if fn & WRITE_CALLS or "__openw__" in fn:
        return "writer"
    if isinstance(stmt, (ast.Assign, ast.AnnAssign)):
        tg = stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target]
        for t in tg:
            for n in ast.walk(t):
                if isinstance(n, ast.Name) and n.id in names_written:
                    return "writer"
    if fn & READ_CALLS:
        return "reader"
    return "other"


def scan(path):
    src = open(path).read()
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return []
    # names passed (anywhere) to a write call: OUT = "..."; np.savez(OUT, ..)
    names_written = set()
    for c in ast.walk(tree):
        if not isinstance(c, ast.Call):
            continue
        f = c.func
        nm = f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", "")
        is_w = nm in WRITE_CALLS
        if nm == "open":
            modes = [a.value for a in c.args[1:2] if isinstance(a, ast.Constant)]
            is_w = any(isinstance(m, str) and ("w" in m or "a" in m) for m in modes)
        if is_w:
            for a in list(c.args) + [k.value for k in c.keywords]:
                for n in ast.walk(a):
                    if isinstance(n, ast.Name):
                        names_written.add(n.id)
    # argparse / function defaults that become output names
    doc_nodes = set()
    for n in ast.walk(tree):
        if isinstance(n, (ast.Module, ast.FunctionDef, ast.ClassDef)) and n.body:
            b = n.body[0]
            if isinstance(b, ast.Expr) and isinstance(b.value, ast.Constant) \
                    and isinstance(b.value.value, str):
                doc_nodes.add(id(b.value))
    out = []
    stmts = [s for s in ast.walk(tree) if isinstance(s, ast.stmt)]
    # innermost statement for each literal
    for s in stmts:
        if isinstance(s, (ast.FunctionDef, ast.ClassDef, ast.If, ast.For,
                          ast.While, ast.With, ast.Try, ast.Module)):
            kids = []
            for fld in ("test", "iter", "items"):
                v = getattr(s, fld, None)
                if v is not None:
                    kids += v if isinstance(v, list) else [v]
            nodes = [n for k in kids for n in ast.walk(k)]
            if isinstance(s, ast.FunctionDef):
                nodes += [n for d in s.args.defaults + s.args.kw_defaults
                          if d is not None for n in ast.walk(d)]
        else:
            nodes = list(ast.walk(s))
        inner_js = {id(v) for n in nodes if isinstance(n, ast.JoinedStr)
                    for v in ast.walk(n) if v is not n}
        for n in nodes:
            if id(n) in inner_js or id(n) in doc_nodes:
                continue
            lr = literal_regex(n)
            if lr is None:
                continue
            rx, txt = lr
            if not re.search(r"\.(npz|npy|json|pdf|png|csv|pkl|txt|md|log|svg)", txt) \
                    and "data/" not in txt:
                continue
            kind = stmt_kind(s, names_written) if isinstance(s, ast.stmt) else "other"
            out.append((rx, txt, kind, getattr(n, "lineno", 0)))
    # docstring / comment mentions (weak evidence)
    return out, src


def main():
    files = subprocess.run(["git", "ls-files", "data"], capture_output=True,
                           text=True).stdout.split()
    untracked = subprocess.run(
        ["git", "ls-files", "--others", "--exclude-standard", "data"],
        capture_output=True, text=True).stdout.split()
    files = sorted(f for f in set(files + untracked)
                   if not f.startswith("data/work/"))
    lits, srcs = {}, {}
    for p in py_files():
        r = scan(p)
        if r:
            lits[p], srcs[p] = r
    res = {}
    for f in files:
        base = os.path.basename(f)
        hits = {}
        for p, ll in lits.items():
            for rx, txt, kind, line in ll:
                if len(txt.replace("{}", "")) < 4:
                    continue
                full = re.compile(r"(^|.*/)" + rx + r"$")
                # literal may be the full relative path, the basename, or a
                # stem that the script completes with an extension
                if full.match(f) or full.match(base) or \
                        (kind != "other" and not os.path.splitext(txt)[1]
                         and re.match(r"(^|.*/)" + rx + r"\.[a-z]+$", f)):
                    best = hits.get(p)
                    rank = {"writer": 2, "reader": 1, "other": 0}
                    if best is None or rank[kind] > rank[best[0]]:
                        hits[p] = (kind, line, txt)
        mentions = [p for p, s in srcs.items() if p not in hits
                    and os.path.splitext(base)[0] in s]
        res[f] = dict(
            writers=sorted(f"{p}:{v[1]}" for p, v in hits.items() if v[0] == "writer"),
            readers=sorted(f"{p}:{v[1]}" for p, v in hits.items() if v[0] == "reader"),
            other=sorted(f"{p}:{v[1]}" for p, v in hits.items() if v[0] == "other"),
            mentions=sorted(mentions))
    nowriter = {f: v for f, v in res.items() if not v["writers"]}
    json.dump(dict(n_files=len(res), n_without_writer=len(nowriter),
                   files=res), open("data/round3_code_hygiene_provenance.json", "w"),
              indent=1)
    print(f"{len(res)} data files scanned, {len(nowriter)} without a literal writer")
    for f, v in sorted(nowriter.items()):
        print(f"  {f}\n      readers {v['readers'][:4]} other {v['other'][:3]} "
              f"mentions {v['mentions'][:4]}")


if __name__ == "__main__" and "closure" not in __import__("sys").argv[1:]:
    main()


# ---------------------------------------------------------------- closure
# Second pass (python scripts/round3_code_hygiene_provenance.py closure):
# start from the scripts that make the manuscript's figures and the round-2
# numbers, follow data file -> writer script -> its inputs, and report every
# input reached that has no writer.  Reads data/round3_code_hygiene_provenance.json
# and adds the key `closure` to it.
SEEDS = {
    "fig cgkel_phase, phase_shift_collapse": "scripts/round2_fixfigs.py",
    "fig rt_levels_luscher": "scripts/round2_rtlevels.py",
    "fig factorization_cgkA": "scripts/round2_resonance.py",  # paper file == data/round2_resonance.pdf
    "fig hw_certificates": "scripts/hw_figure.py",
    "fig hwsf_figure": "scripts/hw_structure_factor.py",
    "fig hw_sigma_term": "scripts/hw_sigma_term.py",
    "fig hw_t3_slices": "scripts/hw_t3_figure.py",
    "fig hw_t3_tensor": "scripts/hw_t3_pubfigs.py",   # data/hw_t3_figB.pdf, copied under the figure name
    "fig postdictions": "scripts/rt_wvac_fig10.py",        # paper file == data/rt_wvac_fig10_candidate.pdf
    "fig sigma_vac_ns50": "scripts/kubo_conductivity.py",
    "fig synthesis_merged": "scripts/synthesis_merged.py",
    "fig w00_vac_ns50": "scripts/plot_w00_vacuum.py",
    "fig w_meson_ns50_k*_v3_W": "scripts/analyze_w_meson.py",
    "fig w_ridge_final": "scripts/final_ridge_overlay.py",
    "numbers ere": "scripts/round2_ere.py",
    "numbers ptan": "scripts/round2_ptan.py",
    "numbers mstar": "scripts/round2_mstar.py",
    "numbers resonance": "scripts/round2_resonance.py",
    "numbers prep": "scripts/round2_prep.py",
    "numbers bands": "scripts/round2_spectrum_bands.py",
    "numbers sumrules": "scripts/round2_sumrules.py",
    "numbers hwonly_corr": "scripts/round2_hwonly_corr_rerun.py",
    "numbers collision": "scripts/round2_collision.py",
    "numbers seam": "scripts/round2_seam_bulk.py",
    "numbers delays": "scripts/round2_delays.py",
    "numbers ridge A(k,k)": "scripts/ridge_model.py",
    "tables export": "scripts/export_tables.py",
}


def closure():
    import collections
    path = "data/round3_code_hygiene_provenance.json"
    J = json.load(open(path))
    d = J["files"]
    reads, writes = collections.defaultdict(set), collections.defaultdict(set)
    for f, v in d.items():
        for w in v["writers"]:
            writes[w.split(":")[0]].add(f)
        for r in v["readers"] + v["other"]:
            reads[r.split(":")[0]].add(f)
    out = {}
    for seed, script in SEEDS.items():
        seen_s, seen_f, todo, chain = set(), set(), [script], {}
        while todo:
            s = todo.pop()
            if s in seen_s:
                continue
            seen_s.add(s)
            for f in sorted(reads[s] - writes[s]):
                if f in seen_f:
                    continue
                seen_f.add(f)
                chain[f] = s
                for w in d[f]["writers"]:
                    todo.append(w.split(":")[0])
        nowriter = sorted(f for f in seen_f if not d[f]["writers"])
        out[seed] = dict(script=script, exists=os.path.exists(script),
                         n_scripts=len(seen_s), n_inputs=len(seen_f),
                         inputs_without_writer={f: chain[f] for f in nowriter})
        print(f"{seed} [{script}{'' if os.path.exists(script) else ' MISSING'}]: "
              f"{len(seen_s)} scripts, {len(seen_f)} inputs, {len(nowriter)} without a writer")
    union = sorted({f for v in out.values() for f in v["inputs_without_writer"]})
    print(f"union: {len(union)} inputs without a literal writer (candidates only: the scan "
          f"over-matches f-string readers and misses argv-named writers; the hand-reviewed "
          f"list is in paper/round3/findings/code_hygiene.md)")
    J["closure"] = out
    J["closure_union_without_writer"] = union
    json.dump(J, open(path, "w"), indent=1)


if __name__ == "__main__" and "closure" in __import__("sys").argv[1:]:
    closure()
