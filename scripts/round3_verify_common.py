"""Round-3 verifier: shared helpers (dispersion series, phase inversion)."""
import numpy as np
from scipy.optimize import brentq

LEV = "data/round3_verify_scattering_levels.npz"


def load(tag):
    L = dict(np.load(LEV))
    return {k[len(tag) + 1:]: v for k, v in L.items() if k.startswith(tag + "_")}


def band_points(L, vols):
    xs, Es = [], []
    for ns in vols:
        xs.append(L[f"band_x_ns{ns}"]); Es.append(L[f"band_E_ns{ns}"])
    xs, Es = np.concatenate(xs), np.concatenate(Es)
    xr = np.round(xs, 9)
    _, i = np.unique(xr, return_index=True)
    # where a momentum occurs at several volumes keep the largest volume (last)
    keep = [np.flatnonzero(xr == v)[-1] for v in np.unique(xr)]
    return xs[keep], Es[keep]


class Disp:
    """E(x) = sum_m c_m cos(m x), x the doubled-zone momentum per staggered site."""

    def __init__(self, xs, Es, ncos, square=False):
        self.square = square
        y = Es ** 2 if square else Es
        A = np.cos(np.outer(xs, np.arange(ncos)))
        self.c, *_ = np.linalg.lstsq(A, y, rcond=None)
        self.resid = float(np.abs(A @ self.c - y).max())
        self.m = np.arange(ncos)

    def __call__(self, x):
        x = np.asarray(x)
        v = np.cos(np.multiply.outer(x, self.m)) @ self.c
        return np.sqrt(v) if self.square else v

    def d(self, x):
        x = np.asarray(x, dtype=float)
        v = -(np.sin(np.multiply.outer(x, self.m)) * self.m) @ self.c
        return v / (2 * self(x)) if self.square else v
