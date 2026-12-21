"""Round-2 review item TD-16: rerun scripts/reanalysis_hwonly_corr.py
unchanged, with its output redirected to data/round2_hwonly_corr.json so the
pre-existing data/reanalysis_hwonly_corr.json is not touched, then compare
the two files key by key.

  PYTHONPATH=. .venv/bin/python scripts/round2_hwonly_corr_rerun.py
"""
import builtins
import json
import runpy

SRC, DST = "data/reanalysis_hwonly_corr.json", "data/round2_hwonly_corr.json"
_open = builtins.open


def _redirect(f, *a, **k):
    return _open(DST if f == SRC else f, *a, **k)


builtins.open = _redirect
try:
    runpy.run_path("scripts/reanalysis_hwonly_corr.py", run_name="__main__")
finally:
    builtins.open = _open

old, new = json.load(_open(SRC)), json.load(_open(DST))
print(f"\nrerun written to {DST}; comparison with stored {SRC}:")
worst = 0.0
for tag in old:
    if tag == "diagnostics":
        continue
    dv = abs(old[tag]["corr"] - new[tag]["corr"])
    worst = max(worst, dv)
    print(f"  {tag:4s} stored {old[tag]['corr']:.6f}  rerun "
          f"{new[tag]['corr']:.6f}  |diff| {dv:.1e}")
print(f"  masked per slice (rerun): {new['diagnostics']['masked_per_slice']}"
      f" -> {sum(new['diagnostics']['masked_per_slice'].values())} of "
      f"{50 * len(new['diagnostics']['times'])} site-slices")
print(f"  max |diff| in correlations: {worst:.1e}")
