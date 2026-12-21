"""Hardware W00 tensor with charge conservation imposed by a uniform shift.

Variant of the published assembly (scripts/hw_w00_coarse.py) for option (b)
of audit-board card RH-01: the sum rule is restored on each slice by the same
shift at every unmasked site, with target zero, in place of the
error-weighted shift whose target contains the MPS values at masked sites.
Everything else (slices, mask, windows, filter, error propagation, window
scan with the template held fixed) is the published procedure, taken from
scripts/asymmetry_robustness.py.

  PYTHONPATH=. .venv/bin/python scripts/hw_w00_uniform_shift.py OUTDIR

writes OUTDIR/hw_w00_coarse_t3_uniform.npz (same keys as
data/hw_w00_coarse_t3.npz) and refuses to overwrite.  Plot it with
  scripts/hw_t3_pubfigs.py --tensor OUTDIR/hw_w00_coarse_t3_uniform.npz --out OUTDIR/figs
"""
import os
import sys

import numpy as np

sys.path.insert(0, "scripts")
import asymmetry_robustness as ar

out = os.path.join(sys.argv[1], "hw_w00_coarse_t3_uniform.npz")
assert not os.path.exists(out), f"{out} exists; not overwriting"
times, G, G_err, mask, G_ref, kap, anc = ar.load_slices()
K = ar.kernel(mask, times, G_ref)
for mode in ar.MODES:
    Gp = ar.project(G, G_err, mask, G_ref, mode)
    W, Wr = ar.onesided(Gp, mask, times), ar.onesided(G_ref, mask, times)
    print(f"{mode:10s} A = {ar.amp(Gp, K):.4f}   corr(hw, MPS) over the stored grid = "
          f"{np.corrcoef(W.ravel(), Wr.ravel())[0, 1]:.4f}   max W_hw {W.max():.3f}")
Gp = ar.project(G, G_err, mask, G_ref, "uniform")
W_hw, W_ref = ar.onesided(Gp, mask, times), ar.onesided(G_ref, mask, times)
scan = [ar.onesided(Gp, mask, times, sig_t=f * ar.SIG_T) for f in (0.75, 1.0, 1.5)]
band = np.ptp(np.stack(scan), axis=0)
wt = ar.analysis.time_window(times, ar.SIG_T, "gauss").copy()
wt[0] *= 0.5
wx = np.exp(-ar.x0 ** 2 / (2 * ar.sig_x ** 2))[None, :] * mask
W_err = 2 * ar.DT * ar.DX * np.sqrt(((wt[:, None] * wx) ** 2 * G_err ** 2).sum())
A_hat = ar.amp(Gp, K)
A_err = ar.proj_jacobian_err(K, G_err, mask, "uniform")
A_sys = 0.5 * np.ptp([ar.amp(Gp, ar.kernel(mask, times, G_ref, sig_t=f * ar.SIG_T, sig_t_template=ar.SIG_T))
                      for f in (0.75, 1.0, 1.5)])
np.savez(out, q0=ar.q0, q1=ar.q1, W_hw=W_hw, W_ref=W_ref, W_err=W_err, band=band, times=times,
         sig_t=ar.SIG_T, A_hat=A_hat, A_err=A_err, A_sys=A_sys)
st = np.load("data/hw_w00_coarse_t3.npz")
print(f"uniform shift: A = {A_hat:.4f} +- {A_err:.4f} (shot) +- {A_sys:.4f} (window, template fixed); "
      f"W_err {W_err:.4f} (published file {float(st['W_err']):.4f}); max |W_ref - published W_ref| "
      f"{np.abs(W_ref - st['W_ref']).max():.1e}")
print("wrote", out)
