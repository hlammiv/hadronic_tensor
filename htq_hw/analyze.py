"""Bitstring analysis: per-shot estimators, mirror calibration, four-component
correlator slices.

Estimators follow the reference implementation htensor/readout.py (not
imported) and the tier-3 calibration of scripts/ibm_hardware.py:346-380 and
scripts/losch_t3_pool.py:58-151:

  Z setting     : J0_v = (-1)^v/2 - z_v/2, xJ0_v = x_anc J0_v,
                  Gauss syndromes G_n = (-1)^n z_n x_{l-} x_{l+}
  XY settings   : T_b = s_a s_l s_b (x seam_sign on the seam bond); XYA reads
                  term 1 (Y_a X_b) on even bonds and term 2 (X_a Y_b) on odd
                  bonds, XYB the complement; <X J1_b> = (eta/4)(<X T1_b> - <X T2_b>)
  calibration   : per probe per readout basis from the same-job mirror,
                  kappa = sx_mirror / sx_ideal(0), guard |sx_ideal(0)| > 0.02
                  else median fill, mask kappa < 0.05; EXCEPT the J1 probes
                  that share a qubit with the insertion, whose equal-time
                  ideal vanishes by anticommutation: they take the same-job
                  j0 Z-mirror kappa at the insertion site, the one anchor
                  that is blind to the prepared state (Z^2 = 1), times the
                  probe-weight law (`prep_blind_fill`); J0 probes also get
                  beta = (B_m - 0.5)/(B_i0 - 0.5), b_cal = 0.5 + (B_p - 0.5)/beta
                  (published +0.5 anchor at every site), wing anchor per parity
                  for the 00 component; chi2-inflated inverse-variance merge
                  across jobs.

Ideal grids per family: npz files written by scripts/hw_cal_grids.py (or
``python -m htq_hw ideal``): keys times, probes, bonds, id_a, c_a, insert_1pt,
one_pt_J0, one_pt_J1, XB_v/YB_v/B_v, XT1_b/YT1_b/T1_b, XT2_b/YT2_b/T2_b, X, Y.

Output per slice: data/hw/slice_{comp}_t{T:.1f}.npz with the tier-3 key set
(times, probes, C, C_cal, C_err, kappa_v, beta_v, b_cal, id_a, c_a, id_b,
tier, backend, nshot, merged_jobs) plus component and t; consumed by
scripts/hw_w_tensor.py.
"""

import json
import os

import numpy as np

from . import DT, ETA
from .campaign import QuarterTime, parse_pub_name, pub_name, split_prefix
from . import circuits as C
from .model import Lattice

KAP_GUARD = 0.02
KAP_MASK = 0.05
WING_MIN = 6
# Prep-blind fill for the J1 probes adjacent to the insertion (see
# `prep_blind_fill`): relative model error on the transferred kappa, and the
# per-unit-time rate of the probe-weight damping law kappa_w ~ kappa_1
# exp(-WEIGHT_RATE (w - 1) t) measured on kingston (test
# `test_kappa_never_transferred_between_probe_weights`); a J1 probe is weight 3.
PREP_BLIND_MODEL_ERR = 0.10
WEIGHT_RATE = 0.05
READOUTS = ("Z", "XYA", "XYB")
COMPONENTS = ("00", "10", "01", "11")
# component -> (insertion families, probe kind)
COMPONENT_LAYOUT = {"00": (("j0",), "J0"), "10": (("j0",), "J1"),
                    "01": (("j1p1", "j1p2"), "J0"), "11": (("j1p1", "j1p2"), "J1"),
                    # dither control: the SAME 00 observable with the insertion moved to
                    # site CENTER+1.  Its id_a, c_a, A0 and wing-anchor target come from
                    # the j0d ideal grid (id_a = -1/2 at the odd site, insert_1pt of its
                    # own insertion); the damping still comes from the j0 mirror it shares
                    # a job with, so kappa keeps using the j0 grid's t=0 row.  Not in
                    # COMPONENTS: request it with --components 00d.
                    "00d": (("j0d",), "J0"), "10d": (("j0d",), "J1")}
FAMILY_COEFF = {"j0": -0.5, "j0d": -0.5, "j1p1": +0.25, "j1p2": -0.25}   # c_a (x eta for j1)


# ------------------------------------------------------------------ per-shot estimators
def signs_from_bits(bits) -> np.ndarray:
    """0/1 (shots, qubits), column q = logical qubit q -> +-1 (htensor/readout.py:68-70)."""
    return 1.0 - 2.0 * np.asarray(bits, dtype=np.float64)


def j1_term_in_setting(bond: int, setting: str) -> int:
    """1 = Y_a X_b (coeff +eta/4), 2 = X_a Y_b (coeff -eta/4) (htensor/readout.py:57-65)."""
    a_even = bond % 2 == 0
    if setting == "XYA":
        return 1 if a_even else 2
    if setting == "XYB":
        return 2 if a_even else 1
    raise ValueError(setting)


def estimate_probes(bits, lat: Lattice, setting: str, eta: float = ETA) -> dict:
    """Per-shot estimators from one readout setting (htensor/readout.py:73-104).

    Z:  J0, J0_err, xJ0, xJ0_err (ns,), id_b, gauss (ns,) = <G_n>, gauss_err
    XY: T, T_err, xT, xT_err (ns,) for the term read on each bond, term (ns,)
    both: xa = <x_anc>, xa_err, N, and sx/sxe = the connected ancilla signal
          sx = xJ0 - id_b <x_anc> (J0) or xT (J1), with per-shot errors."""
    s = signs_from_bits(bits)
    anc = lat.ancilla
    xa = s[:, anc]
    N = len(s)
    out = {"xa": float(xa.mean()), "xa_err": float(xa.std() / np.sqrt(N)), "N": N,
           "setting": setting}
    if setting == "Z":
        z = s[:, [lat.site_qubit(v) for v in range(lat.ns)]]
        idb = np.array([(-1) ** v / 2 for v in range(lat.ns)])
        J0 = idb[None, :] - z / 2
        xJ0 = xa[:, None] * J0
        conn = xJ0 - idb[None, :] * xa[:, None]
        x_links = s[:, [lat.link_qubit(n) for n in range(lat.ns)]]
        G = np.array([(-1) ** n * z[:, n] * x_links[:, (n - 1) % lat.ns] * x_links[:, n]
                      for n in range(lat.ns)]).T
        out.update(J0=J0.mean(0), J0_err=J0.std(0) / np.sqrt(N),
                   xJ0=xJ0.mean(0), xJ0_err=xJ0.std(0) / np.sqrt(N), id_b=idb,
                   sx=conn.mean(0), sxe=conn.std(0) / np.sqrt(N),
                   B=J0.mean(0), Be=J0.std(0) / np.sqrt(N),
                   gauss=G.mean(0), gauss_err=G.std(0) / np.sqrt(N))
        return out
    T = np.empty((N, lat.ns))
    term = np.empty(lat.ns, int)
    for b in range(lat.ns):
        a, bb, l = lat.bond_qubits(b)
        sign = lat.seam_sign if lat.is_seam(b) else 1
        T[:, b] = sign * s[:, a] * s[:, l] * s[:, bb]
        term[b] = j1_term_in_setting(b, setting)
    xT = xa[:, None] * T
    out.update(T=T.mean(0), T_err=T.std(0) / np.sqrt(N),
               xT=xT.mean(0), xT_err=xT.std(0) / np.sqrt(N), term=term,
               sx=xT.mean(0), sxe=xT.std(0) / np.sqrt(N))
    return out


def combine_j1(resA: dict, resB: dict, eta: float = ETA):
    """<X J1_b> = (eta/4)(<X T1_b> - <X T2_b>) from the two XY settings
    (htensor/readout.py:107-116) -> (value, err)."""
    ns = len(resA["term"])
    val, err = np.empty(ns), np.empty(ns)
    for b in range(ns):
        r1, r2 = (resA, resB) if resA["term"][b] == 1 else (resB, resA)
        val[b] = eta / 4 * (r1["xT"][b] - r2["xT"][b])
        err[b] = eta / 4 * np.hypot(r1["xT_err"][b], r2["xT_err"][b])
    return val, err


def term_split(resA: dict, resB: dict) -> tuple[dict, dict]:
    """Regroup two XY-setting results by TERM: -> (term-1 result, term-2
    result), each with xT, xTe, T, Te (ns,) ordered by bond."""
    ns = len(resA["term"])
    out = []
    for k in (1, 2):
        d = {key: np.empty(ns) for key in ("xT", "xTe", "T", "Te")}
        for b in range(ns):
            r = resA if resA["term"][b] == k else resB
            d["xT"][b], d["xTe"][b] = r["xT"][b], r["xT_err"][b]
            d["T"][b], d["Te"][b] = r["T"][b], r["T_err"][b]
        d["N"] = min(resA["N"], resB["N"])
        out.append(d)
    return out[0], out[1]


# ------------------------------------------------------------------ ideal grids
class IdealGrid:
    """Wrapper around an hw_cal_grids-format npz."""

    def __init__(self, path: str, expect_ns: int | None = None):
        self.path = path
        self.z = np.load(path, allow_pickle=True)
        self.times = np.asarray(self.z["times"], dtype=float)
        self.ns = len(self.z["probes"])
        if expect_ns is not None and self.ns != expect_ns:
            # comparing against a grid of another size silently produces
            # order-one "deviations" that look like a physics failure
            raise ValueError(f"{path}: grid is Ns={self.ns} but Ns={expect_ns} was requested; "
                             f"use the card whose grids match, or --ns {self.ns}")
        self.id_a = float(self.z["id_a"])
        self.c_a = float(self.z["c_a"])
        self.A0 = float(np.real(self.z["insert_1pt"]))
        self.family = str(self.z["family"]) if "family" in self.z.files else None

    def row(self, t: float) -> int:
        i = int(np.argmin(np.abs(self.times - t)))
        if abs(self.times[i] - t) > 1e-6:
            raise KeyError(f"{self.path}: no ideal row at t={t} (have {self.times})")
        return i

    def has_row(self, t: float) -> bool:
        """True when an ideal row exists at t.  Calibration only ever divides
        by the t=0 row; deeper rows are the wing-anchor target, so a short grid
        degrades the anchor (wing_applied=False) rather than blocking a slice."""
        return bool(len(self.times)) and abs(self.times[int(np.argmin(np.abs(self.times - t)))] - t) <= 1e-6

    def has(self, key: str) -> bool:
        return key in self.z.files

    def vec(self, tag: str, t: float) -> np.ndarray:
        """(ns,) of key f'{tag}_{v}' at time t, e.g. tag 'XB', 'B', 'XT1', 'T2'."""
        i = self.row(t)
        return np.array([float(self.z[f"{tag}_{v}"][i]) for v in range(self.ns)])

    def scalar(self, key: str, t: float) -> float:
        return float(self.z[key][self.row(t)])

    def id_b(self) -> np.ndarray:
        return np.array([(-1) ** v / 2 for v in range(self.ns)])

    def s_ideal(self, anc: str, t: float, probe: str = "J0",
                term: int | None = None) -> np.ndarray:
        """Connected ancilla signal at time t in ancilla basis `anc`:
        {anc}B_v - id_b <{anc}> (J0), or {anc}T{term}_b (J1).

        At t = 0 the imaginary branch is identically zero, because the two
        currents commute there and the correlator is real.  That is why
        `kappa_from_mirror` cannot be anchored on Y: see
        `kappa_for_basis` and the test of the same name.
        """
        if probe == "J0":
            return self.vec(f"{anc}B", t) - self.id_b() * self.scalar(anc, t)
        return self.vec(f"{anc}T{term}", t)

    def sx_ideal0(self, probe: str, term: int | None = None) -> np.ndarray:
        """Connected ancilla signal at t=0: XB_v - id_b X (J0) or XT{term}_b (J1)."""
        return self.s_ideal("X", 0.0, probe, term)

    def b_ideal(self, t: float) -> np.ndarray:
        """Probe one-point as the HADAMARD pub measures it: <I_anc (x) J0(v)>,
        the average of the inserted and uninserted branches."""
        return self.vec("B", t)

    def b_plain(self, t: float):
        """Probe one-point as a PLAIN-evolution pub measures it:
        <psi|U+(t) J0(v) U(t)|psi>, with no ancilla and no insertion.
        -> None when the grid predates the plain reference."""
        if "one_pt_J0" not in self.z.files:
            return None
        return np.asarray(self.z["one_pt_J0"][self.row(t)], dtype=float)


def _fmt(template: str, family: str, card: str | None = None) -> str:
    """Fill {family} and, when present, {card} in an ideal-grid template."""
    out = template.replace("{family}", family)
    if "{card}" in out:
        if not card:
            raise ValueError(f"template {template!r} needs a card name")
        out = out.replace("{card}", card)
    return out


def load_ideal_grids(template: str, families, card=None, expect_ns=None) -> dict:
    """{family: IdealGrid} from a template with '{family}'."""
    return {f: IdealGrid(_fmt(template, f, card), expect_ns=expect_ns) for f in families}


# ------------------------------------------------------------------ calibration
def kappa_from_mirror(sx_m, sxe_m, sx_i0):
    """kappa = sx_m / sx_ideal0 with the |sx_ideal0| > 0.02 guard (median
    fill) and its relative error kerr (scripts/losch_t3_pool.py:129-136)."""
    ok = np.abs(sx_i0) > KAP_GUARD
    kap = np.where(ok, sx_m / np.where(ok, sx_i0, 1.0), np.nan)
    if np.all(np.isnan(kap)):
        kap = np.ones_like(sx_m)
    kap = np.where(np.isnan(kap), np.nanmedian(kap), kap)
    kerr = np.where(ok, sxe_m / np.maximum(np.abs(sx_i0), 1e-12),
                    np.median(sxe_m) / KAP_GUARD) / np.maximum(np.abs(kap), 1e-12)
    return kap, kerr


def beta_from_mirror(B_m, b_i0):
    """Published +0.5 anchor at every site (scripts/losch_t3_pool.py:131-133)."""
    ok = np.abs(b_i0 - 0.5) > KAP_GUARD
    return np.where(ok, (B_m - 0.5) / np.where(ok, b_i0 - 0.5, 1.0), 1.0)


def mirror_phase(job, t: float, family: str = "j0", dt: float = DT,
                 sx_i0=None) -> tuple[float, float]:
    """-> (tan phi, err): the ancilla's coherent phase, from the mirror pubs.

    The mirror's IDEAL imaginary signal is exactly zero (`IdealGrid.s_ideal`),
    so whatever its Y pub returns is noise or a coherent ancilla phase, and a
    phase is the one mechanism that mixes the real and imaginary branches:
    measured = R(phi) . true, so on the mirror, where true_y = 0,

        tan(phi) = sy_m / sx_m.

    Pooled over sites by inverse variance, because the per-site sy_m is
    noise-dominated.  (nan, nan) when the job carries no Y mirror.
    On the four archived kingston tier-3 jobs this is 1.2 to 1.7 degrees.
    """
    mx = job.mirror_name(t, "Z", "X", family, dt)
    my = job.mirror_name(t, "Z", "Y", family, dt)
    if mx is None or my is None:
        return float("nan"), float("nan")
    x, y = job.est(mx, "Z"), job.est(my, "Z")
    w = 1.0 / np.maximum(y["sxe"], 1e-12) ** 2
    if sx_i0 is not None:
        w = np.where(np.abs(sx_i0) > KAP_GUARD, w, 0.0)
    den = float(np.sum(w * x["sx"] ** 2))
    if den <= 0:
        return float("nan"), float("nan")
    return float(np.sum(w * y["sx"] * x["sx"]) / den), float(np.sqrt(1.0 / den))


def derotate(re, im, tan_phi):
    """Undo a coherent ancilla phase: true = R(-phi) . measured.

    A nan phase leaves the pair alone, so a job with no Y mirror still
    analyses (uncorrected, with the leakage left in the imaginary part).
    """
    if not np.isfinite(tan_phi):
        return re, im
    c = 1.0 / np.sqrt(1.0 + tan_phi ** 2)
    sn = tan_phi * c
    return c * re + sn * im, c * im - sn * re


def phase_for(job, jobs, t: float, family: str, dt: float, sx_i0=None) -> float:
    """tan(phi) for a slice: from this job's own Z-readout mirrors, else from
    any other job at the same (t, dt) that carries both (the phase is a
    property of the ancilla path, which every readout basis of a slice
    shares), else nan (which `derotate` treats as no correction)."""
    tan, _ = mirror_phase(job, t, family, dt, sx_i0=sx_i0)
    if np.isfinite(tan):
        return float(tan)
    for other in jobs:
        if other is job:
            continue
        tan, _ = mirror_phase(other, t, family, dt, sx_i0=sx_i0)
        if np.isfinite(tan):
            return float(tan)
    return float("nan")


def _im_parts(job, fams, probe, t, ideals, ideal_j0, center, wing, dt, surrogate, log, jobs):
    """The calibrated Y-ancilla part of every insertion family in one job, or
    None when any family is missing.  kappa is the X mirror's (`kappa_for_basis`)."""
    iparts = []
    for fam in fams:
        r = (_calib_J0(job, fam, t, ideals[fam], ideal_j0, center, "Y", wing, dt,
                       surrogate=surrogate, log=log) if probe == "J0"
             else _calib_J1(job, fam, t, ideal_j0, "Y", dt, center, log, jobs))
        if r is None:
            return None
        iparts.append(r)
    return iparts


def kappa_for_basis(job, t: float, family: str, dt: float, anc: str, sx_i0):
    """-> (kappa, kerr) for a slice read in ancilla basis `anc`.

    kappa is the mirror signal over the IDEAL t = 0 signal, and on the
    imaginary branch that denominator vanishes identically, so Y takes
    kappa from the X mirror.  The damping is shared between the branches to
    cos(phi), which the measured phase puts at 0.9997, so this costs 0.03%.
    """
    mname = job.mirror_name(t, "Z", "X" if anc == "Y" else anc, family, dt)
    if mname is None:
        return None, None
    m = job.est(mname, "Z")
    return kappa_from_mirror(m["sx"], m["sxe"], sx_i0)


def wing_scatter(b_cal, b_ideal, center: int):
    """Per-parity wing residual and its scatter -> (delta, s_N), each (ns,)
    broadcast over every site of its parity.

    s_N is what is left uncertain about the anchor after delta is subtracted.
    It is assigned identically to all sites of a parity, so it moves the
    charge sum rule sum_x G coherently rather than in quadrature, and a single
    miscalibrated wing site (a dead qubit reading beta ~ 0) inflates it for
    the whole parity class.
    """
    ns = len(b_cal)
    idx = np.arange(ns)
    wing = np.abs(idx - center) >= WING_MIN
    delta, syst = np.zeros(ns), np.zeros(ns)
    for par in (0, 1):
        s = wing & (idx % 2 == par)
        if s.sum() == 0:
            continue
        res = np.real(np.asarray(b_cal)[s] - np.asarray(b_ideal)[s])
        delta[idx % 2 == par] = np.mean(res)
        syst[idx % 2 == par] = np.std(res) / np.sqrt(s.sum())
    return delta, syst


def wing_anchor(b_cal, b_ideal, center: int):
    """Per-parity wing-residual subtraction + scatter systematic
    (scripts/losch_t3_pool.py:58-67)."""
    delta, syst = wing_scatter(b_cal, b_ideal, center)
    return b_cal - delta, syst


def available_prefixes(bits_paths) -> list[str]:
    """Pub-name prefixes present in a set of bits files, so an empty selection
    can say what WAS there instead of silently writing nothing."""
    out = set()
    for path in bits_paths:
        try:
            z = np.load(path, allow_pickle=True)
        except Exception:
            continue
        for k in z.files:
            if ":" in k:
                out.add(k.split(":", 1)[0] + ":")
    return sorted(out)


def wing_path_for(template: str | None, card: str | None) -> str | None:
    """A wing-surrogate path per card: ``{tag}`` in the template becomes the
    coupling tag ('prod' / 'relA') the card belongs to, ``{card}`` its name.
    A template without either is used as given."""
    if not template:
        return None
    tag = "relA" if (card or "").startswith("relA") else "prod"
    try:
        return str(template).format(tag=tag, card=card or "")
    except (KeyError, IndexError):
        return str(template)


def load_wing_surrogate(path: str | None, eta: float | None = None):
    """Per-parity staggered vacuum breathing (scripts/wing_surrogate.py).

    The wing-anchor target is the IDEAL <J0(v,t)> of the dt=0.5 circuit.  When
    a card's ideal grid stops short in time, that target is still available:
    the wing signal is a bulk vacuum mode, computed exactly on a small ring.
    Validated at the production point against the Ns=50 packet wings and the
    vacuum card to 2e-5 (gate 2e-3).

    ``eta`` is the consuming card's coupling: the breathing is coupling
    specific, so serving a relA card from the production surrogate would bias
    every anchored slice.  Mismatches raise rather than warn."""
    if not path:
        return None
    z = np.load(path, allow_pickle=True)
    cpl = tuple(float(z[k]) for k in ("m0", "g2", "eta")) if "m0" in z.files else None
    if eta is not None and cpl is not None and abs(cpl[2] - float(eta)) > 1e-9:
        raise ValueError(f"wing surrogate {path} is for eta={cpl[2]:g} (m0,g2,eta={cpl}); "
                         f"this card has eta={float(eta):g}. The breathing is coupling specific: "
                         f"build the matching surrogate (scripts/wing_surrogate.py --coupling ...)")
    return {"times": np.asarray(z["times"], float), "even": np.asarray(z["even"], float),
            "odd": np.asarray(z["odd"], float), "path": path, "couplings": cpl}


def wing_target(ideal_fam, t: float, surrogate=None):
    """-> (b_ideal at time t, source) with source in {'grid','surrogate'}, or
    (None, 'unavailable') when neither can supply it and the anchor must be
    skipped."""
    if ideal_fam.has_row(t):
        return ideal_fam.b_ideal(t), "grid"
    if surrogate is not None:
        ts = surrogate["times"]
        i = int(np.argmin(np.abs(ts - t)))
        if abs(ts[i] - t) <= 1e-6:
            b0 = ideal_fam.b_ideal(0.0)
            idx = np.arange(len(b0))
            shift = np.where(idx % 2 == 0, surrogate["even"][i], surrogate["odd"][i])
            return b0 + shift, "surrogate"
    return None, "unavailable"


def b_err_floor(b_cal, t: float, ideal_fam, center: int, surrogate=None):
    """Lower bound on ``b_err`` for a slice written before b_err was saved.

    The wing-anchor scatter is recovered exactly from the SAVED b_cal: the
    anchor subtracts a constant per parity, which leaves the residual's
    scatter over that parity's wing set unchanged.  The 1/beta shot term is
    not recoverable (Be is not saved), so this is a lower bound on b_err, and
    feeding it to `htensor.analysis.g_error` therefore gives a conservative
    (larger) error on G than a re-reduction from the bits would.
    -> (s_N, source) with source in {'grid', 'surrogate'}, or (None, reason).
    """
    tgt, src = wing_target(ideal_fam, float(t), surrogate)
    if tgt is None:
        return None, src
    return wing_scatter(np.asarray(b_cal), tgt, center)[1], src


def rebuild_C(anc, b_cal, id_a, id_b, A0):
    """Full correlator from the calibrated ancilla signal and probe one-point
    (scripts/losch_t3_pool.py:94-95)."""
    return anc + id_a * (b_cal - id_b) + id_b * (A0 - id_a) + id_a * id_b


# ------------------------------------------------------------------ Gauss-law post-selection
def gauss_checks(lat: Lattice, center: int, window: int) -> list[int]:
    """The Gauss checks imposed at ``window``, nearest the insertion first
    (ring distance, so the seam is an ordinary neighbour): window 0 imposes
    nothing, window w imposes the 2w + 1 checks center - w .. center + w.
    Mirrors htensor.postselect.check_ranking."""
    if window <= 0:
        return []
    ns = lat.ns
    return [(center + d) % ns for r in range(window + 1) for d in ((0,) if r == 0 else (-r, r))]


def gauss_keep_mask(bits, lat: Lattice, center: int, window: int) -> np.ndarray:
    """Shots of a Z-setting pub (matter Z, links X) on which every imposed
    Gauss check G_n = (-1)^n Z_n X_{l-} X_{l+} reads +1.  The checks are the
    stabilisers of the [[2 ns, ns, 1]] Gauss-law code and come free with the
    readout; a shot that fails one has left the gauge sector by the end of
    the circuit.  Same formula as the ``gauss`` estimator above and as
    htensor.postselect.keep_mask; window 0 keeps everything."""
    b = np.asarray(bits)
    keep = np.ones(len(b), bool)
    for n in gauss_checks(lat, center, window):
        g = ((1 - 2 * b[:, lat.site_qubit(n)].astype(np.int8))
             * (1 - 2 * b[:, lat.link_qubit((n - 1) % lat.ns)].astype(np.int8))
             * (1 - 2 * b[:, lat.link_qubit(n)].astype(np.int8)))
        keep &= ((-1) ** n * g) > 0
    return keep


class JobBits:
    """One job's bit arrays (name -> (shots, n_logical) uint8) and estimator cache."""

    def __init__(self, bits: dict, lat: Lattice, job_id: str = "", eta: float = ETA,
                 postselect: int = 0, center: int | None = None, rounds: bool = False):
        self.bits = bits
        self.lat = lat
        self.job_id = job_id
        self.eta = eta
        # Gauss post-selection: window > 0 drops, from every Z-setting pub
        # before its estimators are formed, the shots failing the 2w + 1
        # checks around ``center`` (gauss_keep_mask).  XY-setting pubs read
        # the links in Z and carry no checks, so they are never filtered.
        self.postselect = int(postselect)
        self.center = lat.ns // 2 - 1 if center is None else int(center)
        # ``rounds``: a pub of the gauss-midcircuit preset carries, beyond the
        # system and ancilla columns, the five patch syndromes of every
        # mid-circuit extraction round; with ``rounds`` on, shots with any
        # non-trivial syndrome are dropped as well (gauss.acceptance), and the
        # cumulative acceptance per round is kept for the slice.
        self.rounds = bool(rounds)
        self.kept = {}            # Z pub -> (kept, total) once estimated under a window
        self.per_round = {}       # pub -> cumulative acceptance after each syndrome round
        self._cache = {}

    def has(self, name: str) -> bool:
        return name in self.bits

    def syndrome_rounds(self, name: str) -> int:
        """Mid-circuit syndrome rounds a pub carries (columns beyond the wires)."""
        from .gauss import patch_sites
        extra = self.bits[name].shape[1] - self.lat.n_wires
        k = len(patch_sites(self.lat, self.center))
        return extra // k if extra > 0 and extra % k == 0 else 0

    def est(self, name: str, setting: str) -> dict:
        if name not in self._cache:
            b = self.bits[name]
            keep = np.ones(len(b), bool)
            filtered = False
            if self.postselect > 0 and setting == "Z":
                keep &= gauss_keep_mask(b, self.lat, self.center, self.postselect)
                filtered = True
            if self.rounds and setting == "Z" and self.syndrome_rounds(name):
                from .gauss import acceptance, patch_sites
                acc = acceptance(b, self.lat, patch_sites(self.lat, self.center), self.syndrome_rounds(name))
                self.per_round[name] = np.asarray(acc["per_round"], float)
                keep &= acc["accepted"]
                filtered = True
            if filtered:
                self.kept[name] = (int(keep.sum()), int(len(b)))
                if not keep.any():
                    raise ValueError(f"{self.job_id}:{name}: no shot passes the Gauss checks "
                                     f"(window {self.postselect}, rounds {self.rounds})")
                b = b[keep]
            self._cache[name] = estimate_probes(b, self.lat, setting, self.eta)
        return self._cache[name]

    def kept_fraction(self, names) -> float:
        """Kept / total over the named Z pubs already estimated (nan if none)."""
        rows = [self.kept[n] for n in names if n in self.kept]
        return float(sum(k for k, _ in rows) / sum(n for _, n in rows)) if rows else float("nan")

    def mirror_name(self, t: float, readout: str, anc: str, family: str = "j0",
                    dt: float = DT) -> str | None:
        """Mirror pub calibrating (t, readout, dt): the family's own mirror if
        present, else the j0 mirror; the physics pub itself at t = 0."""
        for fam in (family, "j0"):
            n = pub_name(fam, t, True, readout, anc, dt)
            if n in self.bits:
                return n
        return None


def _calib_J0(job: JobBits, family: str, t: float, ideal_fam: IdealGrid, ideal_j0: IdealGrid,
              center: int, anc: str = "X", wing: bool = True, dt: float = DT,
              surrogate=None, log=None) -> dict | None:
    """One job, one family, J0 probes (Z readout): calibrated ancilla signal,
    b_cal, errors (scripts/ibm_hardware.py:358-380, losch_t3_pool.py:124-146)."""
    pname = pub_name(family, t, False, "Z", anc, dt)
    if not job.has(pname):
        return None
    p = job.est(pname, "Z")
    mname = job.mirror_name(t, "Z", anc, family, dt) if t > 0 else pname
    if mname is None:
        return None
    m = job.est(mname, "Z")
    sx_i0 = ideal_j0.sx_ideal0("J0")
    b_i0 = ideal_j0.b_ideal(0.0)
    # Prefer a plain-evolution pub for the probe one-point.  The Hadamard
    # marginal is (B_uninserted + B_inserted)/2, which reaches the connected
    # correlator only through (id_a - A0): 0.023 for a packet but 0.41 for the
    # vacuum, where it is wrong by more than the signal.  Falls back to the
    # marginal when the job carries no plain pub, so older data still analyses.
    bp_name = pub_name("plain", t, False, "Z", anc, dt)
    bp_mirror = pub_name("plain", t, True, "Z", anc, dt) if t > 0 else bp_name
    b_ideal0 = ideal_j0.b_plain(0.0) if ideal_j0.b_plain(0.0) is not None else b_i0
    use_plain = job.has(bp_name) and job.has(bp_mirror) and ideal_j0.b_plain(0.0) is not None
    bsrc, bmir, b_anchor = (job.est(bp_name, "Z"), job.est(bp_mirror, "Z"), b_ideal0) if use_plain \
        else (p, m, b_i0)
    if t > 0:
        kap, kerr = kappa_for_basis(job, t, family, dt, anc, sx_i0)
        if kap is None:
            return None
        if family == "j0d":
            # The dither inserts at center+1, and the Z probe on its own
            # insertion site is prep-blind (Z^2 = 1) exactly like the j0
            # insertion site's; but the shared j0 mirror reads a prep-DEPENDENT
            # equal-time correlator at center+1 (0.6 to 0.7 of the prep-blind
            # one on phoenix), which over-corrected that probe by 1/f.  Same
            # weight, so the j0 insertion site's kappa transfers with no
            # weight law (note sec. 15b).
            site = (center + 1) % lat_ns(job)
            kap, kerr = kap.copy(), kerr.copy()
            kap[site], kerr[site] = kap[center], np.hypot(kerr[center], PREP_BLIND_MODEL_ERR)
        bet = beta_from_mirror(bmir["B"], b_anchor)
    else:   # t = 0 references are reported raw (kappa = beta = 1)
        kap, kerr, bet = np.ones(lat_ns(job)), np.zeros(lat_ns(job)), np.ones(lat_ns(job))
    b_cal = 0.5 + (bsrc["B"] - 0.5) / bet
    sN = np.zeros_like(b_cal)
    wing_source = "off"
    if wing:
        tgt, wing_source = wing_target(ideal_fam, t, surrogate)
        if tgt is not None:
            b_cal, sN = wing_anchor(b_cal, tgt, center)
        elif log:
            log(f"  {family} t={t}: no wing target ({ideal_fam.path} has no row at t={t} and no "
                f"surrogate covers it) -> wing_applied=False, per-parity anchor NOT subtracted")
    c_a = FAMILY_COEFF[family] * (job.eta if family.startswith("j1") else 1.0)
    id_a = ideal_fam.id_a
    anc_cal = c_a * p["sx"] / kap
    anc_raw = c_a * p["sx"]
    # var_anc is the ancilla signal's own error.  The imaginary part of C_cal
    # is anc_cal alone (no b_cal term survives there), so Im needs this and
    # not the probe one-point's contribution.
    var_anc = (c_a / kap) ** 2 * (p["sxe"] ** 2 + p["sx"] ** 2 * kerr ** 2)
    var = var_anc + (id_a * bsrc["Be"] / np.abs(bet)) ** 2 + (id_a * sN) ** 2
    return dict(anc_cal=anc_cal, anc_raw=anc_raw, var=var, var_anc=var_anc,
                kap=kap, bet=bet, b_cal=b_cal,
                b_source="plain" if use_plain else "marginal",
                B=bsrc["B"], Be=bsrc["Be"], bvar=bsrc["Be"] ** 2 / bet ** 2 + sN ** 2, N=p["N"],
                gauss=p["gauss"], gauss_m=m["gauss"], xa=p["xa"], mirror=mname,
                wing_applied=(wing_source in ("grid", "surrogate")), wing_source=wing_source)


def insertion_adjacent_bonds(family: str, center: int, ns: int) -> tuple:
    """Bonds whose J1 probe shares a qubit with the family's insertion: the
    equal-time ideal of such a probe is exactly zero (the two Pauli strings
    anticommute, so their product is anti-Hermitian and has no real part)."""
    if family == "j0":
        return ((center - 1) % ns, center)
    if family == "j0d":
        return (center, (center + 1) % ns)
    if family.startswith("j1"):
        return ((center - 1) % ns, center, (center + 1) % ns)
    return ()


def prep_blind_fill(kap, kerr, job: JobBits, t: float, family: str, dt: float, anc: str,
                    ideal_j0, center: int, log=None, anchor_jobs=None):
    """Give the insertion-adjacent J1 probes the insertion site's own J0
    kappa instead of what the j0 mirror offers -> (kappa, kerr, bonds).

    The mirror carries the j0 insertion for every family, so on the bonds
    that share a qubit with THIS family's insertion it has no valid anchor:
    for j0 and j1p* the bonds through the insertion site have an equal-time
    ideal of exactly zero (median fill), and for j0d and the outer j1p* bond
    the mirror's nonzero anchor is the j0 insertion's correlator, not this
    insertion's.  All adjacent bonds are therefore filled, guard or no guard.

    The mirror kappa of a probe O is the circuit's damping TIMES the ratio of
    the prepared state's equal-time correlator <O P> to the ideal one, and
    that second factor is observable-dependent: on phoenix it is 0.4 to 0.65
    for the XY bond correlators that anchor the J1 probes, while the Z probe
    on the insertion site, whose anchor is <Z Z> = 1 in any state, reads the
    circuit's damping alone (0.78 against a median of 0.39).  The bond
    current on the two bonds containing the insertion qubit has no anchor at
    all and, at the first Trotter step, is sourced by that same Z^2 = 1 term,
    so it is as blind to the prepared state as the site probe is.  Filling it
    with the median of the prep-dependent bonds doubled the J1 components
    (campaign note of 2026-10-22, sec. 14); filling it from the j0 Z mirror
    at the insertion site, times the probe-weight law exp(-WEIGHT_RATE (3 -
    1) t), returns them to the reference.  kerr on the filled bonds is the
    anchor's error plus PREP_BLIND_MODEL_ERR in quadrature.  Falls back to
    the median fill (and says so) when no j0 Z mirror at this t is available.

    The anchor is taken from the job itself when it carries a j0 Z mirror,
    else from the first of `anchor_jobs` that does (the relA packer puts the
    Z readouts in their own group, so a split XY job never has one).  That
    is the one place a mirror crosses a job boundary: the Z mirror's kappa
    at the insertion site is the circuit's damping at this t, not a
    calibration of the XY probe, and the component records which job it
    came from.  -> (kappa, kerr, bonds, anchor_job_id)
    """
    bonds = list(insertion_adjacent_bonds(family, center, lat_ns(job)))
    if not bonds:
        return kap, kerr, [], None
    kanc = "X" if anc == "Y" else anc
    anchor = next((j for j in [job] + [a for a in (anchor_jobs or []) if a is not job]
                   if j.mirror_name(t, "Z", kanc, "j0", dt) is not None), None)
    if anchor is None:
        _log(f"  {job.job_id}: {family} t={t:g} J1 probes on bonds {bonds}: no j0 Z mirror in any "
             "job, prep-blind fill unavailable, median fill kept", log)
        return kap, kerr, [], None
    sx0 = ideal_j0.sx_ideal0("J0")
    if not abs(sx0[center]) > KAP_GUARD:
        return kap, kerr, [], None
    k0, e0 = kappa_for_basis(anchor, t, "j0", dt, anc, sx0)
    if k0 is None:
        return kap, kerr, [], None
    if anchor is not job:
        _log(f"  {job.job_id}: {family} t={t:g} J1 probes on bonds {bonds}: prep-blind kappa "
             f"{k0[center]:.3f} from job {anchor.job_id}'s j0 Z mirror", log)
    w = np.exp(-WEIGHT_RATE * 2 * t)
    kap, kerr = np.array(kap, float), np.array(kerr, float)
    kap[bonds] = k0[center] * w
    kerr[bonds] = np.hypot(e0[center], PREP_BLIND_MODEL_ERR)
    return kap, kerr, bonds, anchor.job_id


def _own_mirror(job: "JobBits", t: float, kanc: str, dt: float, settings=("XYA", "XYB")) -> bool:
    """True when the job calibrates J1 with mirrors carrying the J1 insertion
    (vacuum cards with ``j1_own_mirror``): j1p1 mirrors present, j0 mirrors absent.
    Every earlier preset ships j0 mirrors, so this never fires for them."""
    return t > 0 and all(job.has(pub_name("j1p1", t, True, r, kanc, dt))
                         and not job.has(pub_name("j0", t, True, r, kanc, dt)) for r in settings)


def _own_kappa(m: dict, term_vals, ideal_own: "IdealGrid", center: int, ns: int, term: int):
    """One kappa per Pauli term from the insertion bond of an own-insertion
    mirror (the only bond with an O(1) anchor), applied to every bond."""
    anchor = ideal_own.sx_ideal0("J1", term)[center]
    k = m["xT"][center] / anchor
    ke = m["xTe"][center] / abs(anchor) if "xTe" in m else m["xT_err"][center] / abs(anchor)
    return np.full(ns, k), np.full(ns, abs(ke / k))


def _calib_J1(job: JobBits, family: str, t: float, ideal_j0: IdealGrid, anc: str = "X",
              dt: float = DT, center: int | None = None, log=None, anchor_jobs=None,
              ideal_own: IdealGrid | None = None) -> dict | None:
    """One job, one family, J1 probes (XYA + XYB readouts): calibrated
    <X J1_b> = (eta/4)(xT1/kappa1 - xT2/kappa2), raw one-point <J1_b>.
    With `center`, the insertion-adjacent bonds get the prep-blind fill."""
    names = [pub_name(family, t, False, r, anc, dt) for r in ("XYA", "XYB")]
    if not all(job.has(n) for n in names):
        return None
    pA, pB = (job.est(n, r) for n, r in zip(names, ("XYA", "XYB")))
    p1, p2 = term_split(pA, pB)
    if t > 0:
        # kappa comes from the X mirror even for a Y slice: the ideal
        # imaginary signal at t = 0 is identically zero (kappa_for_basis).
        kanc = "X" if anc == "Y" else anc
        own = ideal_own is not None and center is not None and _own_mirror(job, t, kanc, dt)
        mnames = [pub_name("j1p1", t, True, r, kanc, dt) if own else job.mirror_name(t, r, kanc, family, dt)
                  for r in ("XYA", "XYB")]
        if any(mn is None for mn in mnames):
            return None
        mA, mB = (job.est(n, r) for n, r in zip(mnames, ("XYA", "XYB")))
        m1, m2 = term_split(mA, mB)
    else:
        own = False
        m1, m2, mnames = p1, p2, names
    fill, anchor = [], None
    if own:
        ns_ = lat_ns(job)
        kap1, kerr1 = _own_kappa(m1, None, ideal_own, center, ns_, 1)
        kap2, kerr2 = _own_kappa(m2, None, ideal_own, center, ns_, 2)
    elif t > 0:
        i1, i2 = ideal_j0.sx_ideal0("J1", 1), ideal_j0.sx_ideal0("J1", 2)
        kap1, kerr1 = kappa_from_mirror(m1["xT"], m1["xTe"], i1)
        kap2, kerr2 = kappa_from_mirror(m2["xT"], m2["xTe"], i2)
        if center is not None:
            kap1, kerr1, f1, anchor = prep_blind_fill(kap1, kerr1, job, t, family, dt, anc, ideal_j0,
                                                      center, log, anchor_jobs)
            kap2, kerr2, f2, anchor = prep_blind_fill(kap2, kerr2, job, t, family, dt, anc, ideal_j0,
                                                      center, log, anchor_jobs)
            fill = sorted(set(f1) | set(f2))
    else:
        kap1 = kap2 = np.ones(lat_ns(job))
        kerr1 = kerr2 = np.zeros(lat_ns(job))
    eta = job.eta
    c_a = FAMILY_COEFF[family] * (eta if family.startswith("j1") else 1.0)
    xJ1_cal = eta / 4 * (p1["xT"] / kap1 - p2["xT"] / kap2)
    xJ1_raw = eta / 4 * (p1["xT"] - p2["xT"])
    one = eta / 4 * (p1["T"] - p2["T"])
    one_e = eta / 4 * np.hypot(p1["Te"], p2["Te"])
    var = (c_a * eta / 4) ** 2 * ((p1["xTe"] ** 2 + p1["xT"] ** 2 * kerr1 ** 2) / kap1 ** 2
                                  + (p2["xTe"] ** 2 + p2["xT"] ** 2 * kerr2 ** 2) / kap2 ** 2)
    return dict(anc_cal=c_a * xJ1_cal, anc_raw=c_a * xJ1_raw, var=var, var_anc=var,
                kap=np.minimum(kap1, kap2), kap1=kap1, kap2=kap2, one=one, one_e=one_e,
                N=min(p1["N"], p2["N"]), mirror=mnames, fill=fill, fill_anchor=anchor)


def _calib_J1_setting(job: JobBits, family: str, t: float, setting: str,
                      ideal_j0: IdealGrid, anc: str = "X", dt: float = DT,
                      log=None, center: int | None = None, anchor_jobs=None) -> dict | None:
    """Signed contribution of one XY setting, calibrated in its source job.

    For split jobs the guarded median fill stays within this setting and
    Pauli term: borrowing the other job's mirror would mix calibrations.
    Complete jobs retain the existing per-term fill in `_calib_J1`.  The
    prep-blind fill (`prep_blind_fill`) applies here too, from this job's
    own j0 Z mirror, when `center` is given.
    """
    pname = pub_name(family, t, False, setting, anc, dt)
    if not job.has(pname):
        return None
    mname = job.mirror_name(t, setting, anc, family, dt) if t > 0 else pname
    if mname is None:
        _log(f"  {job.job_id}: {pname} has no same-job mirror; readout excluded", log)
        return None
    p, m = job.est(pname, setting), job.est(mname, setting)
    kap, kerr = np.ones(lat_ns(job)), np.zeros(lat_ns(job))
    fill, anchor = [], None
    if t > 0:
        for term in (1, 2):
            take = p["term"] == term
            kap[take], kerr[take] = kappa_from_mirror(
                m["xT"][take], m["xT_err"][take], ideal_j0.sx_ideal0("J1", term)[take])
        if center is not None:
            kap, kerr, fill, anchor = prep_blind_fill(kap, kerr, job, t, family, dt, anc, ideal_j0,
                                                      center, log, anchor_jobs)
    sign = np.where(p["term"] == 1, 1.0, -1.0)
    c_a = FAMILY_COEFF[family] * (job.eta if family.startswith("j1") else 1.0)
    coeff = c_a * job.eta / 4 * sign
    var = coeff ** 2 * (p["xT_err"] ** 2 + p["xT"] ** 2 * kerr ** 2) / kap ** 2
    return dict(anc_cal=coeff * p["xT"] / kap, anc_raw=coeff * p["xT"],
                var=var, kap=kap, one=job.eta / 4 * sign * p["T"], N=p["N"], fill=fill,
                fill_anchor=anchor)


def _split_J1_slab(jobs: list[JobBits], fams, t: float, ideal_j0: IdealGrid,
                   anc: str = "X", dt: float = DT, log=None,
                   center: int | None = None, anchor_jobs=None) -> dict | None:
    """Merge each split setting once, then add the independent settings.

    Only jobs not already used as a complete component may enter here.
    No Cartesian pairing or raw-count pooling: every physics measurement
    uses its source job's mirrors before repeated settings are averaged.
    """
    by_setting = {}
    have_physics = False
    for setting in ("XYA", "XYB"):
        slabs = []
        for job in jobs:
            have_physics |= any(job.has(pub_name(fam, t, False, setting, anc, dt)) for fam in fams)
            parts = [_calib_J1_setting(job, fam, t, setting, ideal_j0, anc, dt, log, center, anchor_jobs)
                     for fam in fams]
            if any(p is None for p in parts):
                continue
            slabs.append(dict(
                anc_cal=sum(p["anc_cal"] for p in parts),
                anc_raw=sum(p["anc_raw"] for p in parts),
                var=sum(p["var"] for p in parts),
                one=np.mean([p["one"] for p in parts], axis=0),
                fill=sorted({b for p in parts for b in p["fill"]}),
                fill_anchor=sorted({p["fill_anchor"] for p in parts if p["fill_anchor"]}),
                family_kaps={f: p["kap"] for f, p in zip(fams, parts)},
                family_shots={f: p["N"] for f, p in zip(fams, parts)}, job=job.job_id))
        by_setting[setting] = slabs
    missing = [setting for setting, slabs in by_setting.items() if not slabs]
    if missing:
        if have_physics:
            _log(f"  {'+'.join(fams)} J1 probes t={t:g}, dt={dt:g}: no calibrated "
                 f"{'/'.join(missing)} readout covering all insertion families; "
                 "incomplete split-job measurements excluded", log)
        return None
    merged = {}
    for setting, slabs in by_setting.items():
        value, err = _merge(slabs)
        raw, _ = _merge(slabs, key="anc_raw")
        merged[setting] = dict(
            value=value, raw=raw, var=err ** 2,
            one=np.mean([s["one"] for s in slabs], axis=0),
            family_kaps={f: np.mean([s["family_kaps"][f] for s in slabs], axis=0) for f in fams},
            family_shots={f: sum(s["family_shots"][f] for s in slabs) for f in fams})
    a, b = merged["XYA"], merged["XYB"]
    even = np.arange(ideal_j0.ns) % 2 == 0
    kap1 = [np.where(even, a["family_kaps"][f], b["family_kaps"][f]) for f in fams]
    kap2 = [np.where(even, b["family_kaps"][f], a["family_kaps"][f]) for f in fams]
    sources = list(dict.fromkeys(s["job"] for slabs in by_setting.values() for s in slabs))
    return dict(anc_cal=a["value"] + b["value"], anc_raw=a["raw"] + b["raw"],
                var=a["var"] + b["var"], one=a["one"] + b["one"],
                kap1=np.mean(kap1, axis=0), kap2=np.mean(kap2, axis=0),
                kap=np.mean(np.minimum(kap1, kap2), axis=0),
                N=sum(min(a["family_shots"][f], b["family_shots"][f]) for f in fams),
                jobs=sources,
                fill=sorted({b for slabs in by_setting.values() for s in slabs for b in s["fill"]}),
                fill_anchor=sorted({a for slabs in by_setting.values() for s in slabs for a in s["fill_anchor"]}))


# ------------------------------------------------------------------ slices
def _merge(slabs: list[dict], key: str = "anc_cal", var: str = "var"):
    """Chi2-inflated inverse-variance merge (scripts/ibm_hardware.py:405-425)."""
    w = np.array([1.0 / np.maximum(s[var], 1e-18) for s in slabs])
    wsum = w.sum(0)
    mean = sum(w[i] * slabs[i][key] for i in range(len(slabs))) / wsum
    err = 1.0 / np.sqrt(wsum)
    if len(slabs) > 1:
        chi2 = sum(w[i] * np.abs(slabs[i][key] - mean) ** 2 for i in range(len(slabs))) / (len(slabs) - 1)
        err = err * np.sqrt(np.maximum(chi2, 1.0))
    return mean, err


def component_slice(comp: str, t: float, jobs: list[JobBits], ideals: dict, lat: Lattice,
                    center: int, backend: str = "", anc: str = "X", wing: bool = True,
                    dt: float = DT, surrogate=None, log=None, im: bool = False) -> dict | None:
    """Assemble one (component, t, dt) slice from all jobs that carry its pubs.
    t = 0 references are raw: kappa_v = 1 explicitly and raw_reference = True.

    ``im`` also reduces the Y-ancilla pubs, when a job carries them, into the
    imaginary part of ``C_cal``.  The published map keeps only the real part,
    which forces W(-q0, q1) = W(q0, -q1) and makes the negative-q0 half of
    every map a reflection; the imaginary part is what breaks that and gives
    the transform its proper one-sided support.  kappa comes from the X
    mirror (`kappa_for_basis`), beta is basis-independent, and the measured
    (Re, Im) pair is de-rotated by the mirror's own coherent phase
    (`mirror_phase`, `derotate`), which also shifts the real part by
    O(phi . Im/Re).  A job with no Y pubs contributes to the real part only,
    exactly as before."""
    fams, probe = COMPONENT_LAYOUT[comp]
    ideal_j0 = ideals["j0"]
    A0 = ideals[fams[0]].A0
    id_b = ideal_j0.id_b() if probe == "J0" else np.zeros(lat.ns)
    id_a = ideals[fams[0]].id_a
    per_job, complete_jobs = [], set()
    sx_i0_phase = ideal_j0.sx_ideal0("J0") if probe == "J0" else None
    for job in jobs:
        parts = []
        for fam in fams:
            r = (_calib_J0(job, fam, t, ideals[fam], ideal_j0, center, anc, wing, dt,
                           surrogate=surrogate, log=log) if probe == "J0"
                 else _calib_J1(job, fam, t, ideal_j0, anc, dt, center, log, jobs,
                                ideal_own=ideals.get("j1p1")))
            if r is None:
                parts = []
                break
            parts.append(r)
        if not parts:
            if im:
                # a Y-only job (the imaginary tier bought after the real one,
                # `campaign.manifest(im_only=True)`): its kappa is its own X
                # mirror's, its phase its own Y mirror's, and the real branch
                # it is paired with comes from the X run's jobs below
                iparts = _im_parts(job, fams, probe, t, ideals, ideal_j0, center, wing, dt,
                                   surrogate, log, jobs)
                if iparts:
                    per_job.append({"anc_cal_im": sum(p["anc_cal"] for p in iparts),
                                    "var_im": sum(p["var_anc"] for p in iparts),
                                    "tan_phi": phase_for(job, jobs, t, fams[0], dt, sx_i0_phase),
                                    "im_only": True, "N": sum(p["N"] for p in iparts),
                                    "job": job.job_id})
                    complete_jobs.add(id(job))
            continue
        slab = {"anc_cal": sum(p["anc_cal"] for p in parts),
                "fill": sorted({b for p in parts for b in p.get("fill", [])}),
                "fill_anchor": sorted({p["fill_anchor"] for p in parts if p.get("fill_anchor")}),
                "anc_raw": sum(p["anc_raw"] for p in parts),
                "var": sum(p["var"] for p in parts),
                "kap": np.mean([p["kap"] for p in parts], 0),
                "N": sum(p["N"] for p in parts), "job": job.job_id}
        if probe == "J0":
            slab["bet"] = np.mean([p["bet"] for p in parts], 0)
            wb = np.array([1.0 / np.maximum(p["bvar"], 1e-18) for p in parts])
            slab["b_cal"] = sum(wb[i] * parts[i]["b_cal"] for i in range(len(parts))) / wb.sum(0)
            slab["bvar"] = 1.0 / wb.sum(0)
            slab["B"] = np.mean([p["B"] for p in parts], 0)
            slab["gauss"] = np.mean([p["gauss"] for p in parts], 0)
        else:
            slab["kap1"] = np.mean([p["kap1"] for p in parts], 0)
            slab["kap2"] = np.mean([p["kap2"] for p in parts], 0)
            slab["one"] = np.mean([p["one"] for p in parts], 0)
        if im:
            iparts = _im_parts(job, fams, probe, t, ideals, ideal_j0, center, wing, dt,
                               surrogate, log, jobs)
            if iparts:
                tan_phi = phase_for(job, jobs, t, fams[0], dt, sx_i0_phase)
                re_c, im_c = derotate(slab["anc_cal"],
                                      sum(p["anc_cal"] for p in iparts), tan_phi)
                slab["anc_cal"], slab["anc_cal_im"] = re_c, im_c
                slab["var_im"] = sum(p["var_anc"] for p in iparts)
                slab["tan_phi"] = tan_phi
        per_job.append(slab)
        complete_jobs.add(id(job))
    split = None
    if probe == "J1":
        split = _split_J1_slab([job for job in jobs if id(job) not in complete_jobs],
                               fams, t, ideal_j0, anc, dt, log, center, jobs)
        if split is not None:
            per_job.append(split)
            _log(f"  {comp} t={t:g}, dt={dt:g}: combined separately calibrated XY readouts "
                 f"from {len(split['jobs'])} jobs", log)
        if im:
            # the same for Y-only jobs whose XYA and XYB readouts sit in
            # different jobs; `var` here includes the one-point term, which
            # overstates the imaginary error slightly
            isplit = _split_J1_slab([job for job in jobs if id(job) not in complete_jobs],
                                    fams, t, ideal_j0, "Y", dt, log, center, jobs)
            if isplit is not None:
                ph = [phase_for(j, jobs, t, fams[0], dt, None) for j in jobs if j.job_id in isplit["jobs"]]
                ph = [x for x in ph if np.isfinite(x)]
                per_job.append({"anc_cal_im": isplit["anc_cal"], "var_im": isplit["var"],
                                "tan_phi": float(np.mean(ph)) if ph else float("nan"),
                                "im_only": True, "N": isplit["N"], "jobs": isplit["jobs"]})
                _log(f"  {comp} t={t:g}, dt={dt:g}: combined separately calibrated Y-ancilla XY "
                     f"readouts from {len(isplit['jobs'])} jobs", log)
    if not per_job:
        return None
    real = [s for s in per_job if "anc_cal" in s]
    if not real:
        _log(f"  {comp} t={t:g}, dt={dt:g}: only Y-ancilla jobs; the imaginary tier needs the "
             "real branch's jobs in the same analysis", log)
        return None
    anc_cal, err = _merge(real)
    anc_raw, _ = _merge(real, key="anc_raw")
    im_slabs = [s for s in per_job if "anc_cal_im" in s]
    anc_im, err_im, tan_phi = None, None, float("nan")
    if im_slabs:
        anc_im, err_im = _merge(im_slabs, key="anc_cal_im", var="var_im")
        phases = [s["tan_phi"] for s in im_slabs if np.isfinite(s["tan_phi"])]
        tan_phi = float(np.mean(phases)) if phases else float("nan")
        only = [s for s in im_slabs if s.get("im_only")]
        if only and len(only) == len(im_slabs):
            # Y-only jobs carry nothing to de-rotate against, so the merged
            # pair is de-rotated here by the Y jobs' own phase: the imaginary
            # part loses its O(phi . Re) leakage and the X jobs' real part is
            # shifted by O(phi . Im), both with the Y session's phi
            anc_cal, anc_im = derotate(anc_cal, anc_im, tan_phi)
        elif only:
            _log(f"  {comp} t={t:g}, dt={dt:g}: {len(only)} Y-only job(s) merged with jobs carrying "
                 "both ancilla bases; the Y-only part is left un-derotated", log)
        _log(f"  {comp} t={t:g}, dt={dt:g}: imaginary branch from "
             f"{len(im_slabs)}/{len(per_job)} jobs, ancilla phase "
             f"{np.degrees(np.arctan(tan_phi)):+.2f} deg", log)
    kap = np.ones(lat.ns) if t == 0 else np.mean([s["kap"] for s in real], 0)
    out = {"times": np.array([t]), "probes": np.arange(lat.ns), "id_a": id_a, "dt": float(dt),
           "raw_reference": bool(t == 0),
           "c_a": FAMILY_COEFF[fams[0]] * (lat_eta(jobs) if fams[0].startswith("j1") else 1.0),
           "id_b": id_b, "kappa_v": kap[None, :], "C_err": err[None, :],
           "tier": 4, "backend": backend, "nshot": int(sum(s["N"] for s in per_job)),
           "merged_jobs": np.array(list(dict.fromkeys(
               source for s in per_job for source in (s["jobs"] if "jobs" in s else [s["job"]])))),
           "component": comp, "t": float(t), "A0": float(np.real(A0)),
           "mask": (kap < KAP_MASK)[None, :]}
    if any(j.rounds and j.per_round for j in jobs):
        # cumulative acceptance per mid-circuit round of this slice's physics
        # pubs (gauss-midcircuit preset), averaged over the jobs carrying them
        names = [pub_name(f, t, False, "Z", anc, dt) for f in fams]
        rows = [j.per_round[n] for j in jobs for n in names if n in j.per_round]
        if rows:
            out["midcircuit_per_round"] = np.mean(rows, 0)
    if any(j.postselect or j.rounds for j in jobs):
        w = max(j.postselect for j in jobs)
        out["postselect_window"] = int(w)
        out["postselect_rounds"] = bool(any(j.rounds for j in jobs))
        # kept fractions of the physics pubs and of the mirrors that
        # calibrate them, over the jobs that built this slice; a J1 slice's
        # own XY pubs are unfiltered, so only its (j0) mirror is reported
        phys = [pub_name(f, t, False, "Z", anc, dt) for f in fams] if probe == "J0" else []
        mirr = [m for j in jobs for m in (j.mirror_name(t, "Z", anc, f, dt) for f in fams) if m]
        rows = [j.kept[n] for j in jobs for n in phys if n in j.kept]
        out["postselect_kept"] = (float(sum(k for k, _ in rows) / sum(n for _, n in rows))
                                  if rows else float("nan"))
        rows = [j.kept[n] for j in jobs for n in set(mirr) if n in j.kept]
        out["postselect_kept_mirror"] = (float(sum(k for k, _ in rows) / sum(n for _, n in rows))
                                         if rows else float("nan"))
    if anc_im is not None:
        # C_err is the error on Re C_cal; the imaginary part carries no
        # probe one-point term, so its error is the ancilla signal's alone.
        out["C_err_im"] = np.real(err_im)[None, :]
        out["anc_phase"] = np.array([tan_phi])
        out["im_jobs"] = np.array(list(dict.fromkeys(
            source for s in im_slabs for source in (s["jobs"] if "jobs" in s else [s["job"]]))))
    if split is not None:
        out["split_readout_jobs"] = np.array(split["jobs"])
        out["split_readout_calibration"] = "same-job mirrors; median fill per readout and Pauli term"
    if probe == "J1" and t > 0:
        filled = sorted({b for s in per_job for b in s.get("fill", [])})
        anchors = sorted({a for s in per_job for a in s.get("fill_anchor", [])})
        out["kappa_fill"] = (f"prep-blind: J1 probes on bonds {filled} take the j0 Z-mirror kappa at "
                             f"site {center} (jobs {anchors}) times exp(-{WEIGHT_RATE} * 2 * t), model "
                             f"error {PREP_BLIND_MODEL_ERR}; guard failures elsewhere median-filled"
                             if filled else "median fill per readout and Pauli term")
    if probe == "J0":
        b_cal, b_err = _merge(real, key="b_cal", var="bvar")
        C_cal = rebuild_C(anc_cal, b_cal, id_a, id_b, A0)
        C_raw = rebuild_C(anc_raw, np.mean([s["B"] for s in real], 0), id_a, id_b, A0)
        # b_err is the error on the probe one-point itself.  C_err carries it
        # with weight id_a, but G = C_cal - b_cal A0 carries it with weight
        # (id_a - A0), so a consumer needs the two separately: see
        # htensor.analysis.g_error.
        if anc_im is not None:
            C_cal = C_cal + 1j * anc_im
        out.update(C=(C_raw + 0j)[None, :], C_cal=(C_cal + 0j)[None, :], b_cal=(b_cal + 0j)[None, :],
                   b_err=np.real(b_err)[None, :],
                   beta_v=np.mean([s["bet"] for s in real], 0)[None, :],
                   gauss=np.mean([s["gauss"] for s in real], 0)[None, :])
    else:
        one = np.mean([s["one"] for s in real], 0)
        C_cal = anc_cal + id_a * one + id_b * (A0 - id_a) + id_a * id_b
        if anc_im is not None:
            C_cal = C_cal + 1j * anc_im
        C_raw = anc_raw + id_a * one
        out.update(C=(C_raw + 0j)[None, :], C_cal=(C_cal + 0j)[None, :],
                   beta_v=np.ones((1, lat.ns)), one_pt=one[None, :],
                   kappa1_v=np.mean([s["kap1"] for s in real], 0)[None, :],
                   kappa2_v=np.mean([s["kap2"] for s in real], 0)[None, :])
    return out


def lat_eta(jobs) -> float:
    return jobs[0].eta if jobs else ETA


def lat_ns(job: JobBits) -> int:
    return job.lat.ns


SLICE_KEYS = ("times", "probes", "C", "C_cal", "C_err", "kappa_v", "beta_v", "id_a", "c_a",
              "id_b", "A0", "tier", "backend", "nshot", "merged_jobs", "component", "t", "dt",
              "raw_reference")
# written only when the job carries Y-ancilla pubs and im=True
SLICE_KEYS_IM = ("C_err_im", "anc_phase", "im_jobs")


def slice_path(out_template: str, comp: str, t: float, dt: float = DT) -> str:
    """slice_{comp}_t{T}.npz, or slice_{comp}_t{T}_dt0.25.npz for the control;
    a quarter time formats exactly (t5.75) however the template rounds."""
    path = out_template.format(comp=comp, t=QuarterTime(t))
    if abs(dt - DT) > 1e-9:
        root, ext = os.path.splitext(path)
        path = f"{root}_dt{dt:g}{ext}"
    return path


def card_of(prefix: str) -> str:
    """'preset.card:' -> 'card'.  The card name itself contains dots, so the
    split is on the FIRST one."""
    p = (prefix or "").rstrip(":")
    return p.split(".", 1)[1] if "." in p else p


def load_job_bits(bits_path: str, lat: Lattice, eta: float = ETA, prefix: str | None = None,
                  card: str | None = None, postselect: int = 0, center: int | None = None,
                  rounds: bool = False) -> JobBits:
    """data/hw/htq_bits_<id>.npz -> JobBits (pub arrays only; meta keys skipped).

    ``prefix`` ('preset.card:' from campaign.name_prefix) keeps exactly that
    preset's pubs; ``card`` keeps every pub of that card whatever preset it
    came from.  Prefer ``card``: a card can belong to several presets (the
    production packet is in both prod-bridge and qpdf-scan), and selecting on
    one preset then silently hides the rest of its pubs.  None keeps
    un-prefixed pubs only."""
    z = np.load(bits_path, allow_pickle=True)
    bits = {}
    for k in z.files:
        if z[k].dtype != np.uint8 or z[k].ndim != 2:
            continue
        pre, bare = split_prefix(k)
        keep = card_of(pre) == card if card else (prefix or "") == pre
        if keep:
            bits[bare] = z[k]
    job_id = str(z["job_id"]) if "job_id" in z.files else os.path.basename(bits_path)
    return JobBits(bits, lat, job_id, eta, postselect=postselect, center=center, rounds=rounds)


def analyze(bits_paths, ideal_template: str, out_template: str, ns: int, center: int,
            times=None, components=COMPONENTS, eta: float = ETA, backend: str = "",
            anc: str = "X", wing: bool = True, log=print, prefix: str | None = None,
            card: str | None = None, wing_surrogate: str | None = None,
            select_by_card: bool = False, im: bool | None = None, postselect: int = 0,
            rounds: bool = False) -> dict:
    """Bits files (one per job) -> slice npz files.  -> {(comp, t): path}.
    ``prefix`` selects one preset/card of a composed campaign, or
    ``select_by_card`` selects every pub of ``card`` whatever preset it came
    from -- which is what a card in two presets needs.  ``wing_surrogate``
    supplies the wing-anchor target for slices whose ideal grid stops short.

    ``im`` reduces the Y-ancilla pubs into the imaginary part of ``C_cal``.
    The default, None, lets the data decide: on when any Y pub is present,
    off otherwise, so an imaginary tier is reduced correctly without anyone
    having to remember a flag and older bits analyse exactly as before.

    ``postselect`` > 0 keeps, in every Z-setting pub, only the shots on which
    the 2w + 1 Gauss checks around ``center`` all read +1 (gauss_keep_mask)
    before any estimator is formed: physics, mirror, plain and reference
    alike, so kappa and beta are measured on the same selected ensemble as
    the signal.  The slice records the window and the kept fractions."""
    lat = Lattice(ns)
    by_card = card if (card and select_by_card) else None
    jobs = [load_job_bits(p, lat, eta, prefix, card=by_card, postselect=postselect, center=center,
                          rounds=rounds) for p in bits_paths]
    if rounds:
        _log("mid-circuit syndromes: shots with any non-trivial patch syndrome dropped "
             "(gauss-midcircuit pubs only; others unaffected)", log)
    if postselect:
        _log(f"Gauss post-selection: window {postselect} ({2 * postselect + 1} checks around site "
             f"{center}) on every Z-setting pub; XY pubs carry no checks and are unfiltered", log)
    jobs = [j for j in jobs if j.bits]
    if not jobs:
        avail = available_prefixes(bits_paths)
        raise ValueError(f"no pubs matching {'card=' + repr(by_card) if by_card else 'prefix=' + repr(prefix)}"
                         f" in {list(bits_paths)}; "
                         f"available prefixes: {avail or ['(none - unprefixed pubs only)']}")
    if not components:
        raise ValueError("no components requested")
    # a component whose insertion family was never measured cannot be built, so
    # filter on the pubs actually present rather than loading a grid that a
    # vacuum or j0-only card will never have
    if im is None:
        im = any(parse_pub_name(n)["anc_basis"] == "Y" for j in jobs for n in j.bits)
        if im:
            _log("Y-ancilla pubs present: reducing the imaginary branch too", log)
    have = {parse_pub_name(n)["family"] for j in jobs for n in j.bits}
    keep = components_for(have, components)
    if not keep:
        raise ValueError(f"none of the requested components {list(components)} can be built from "
                         f"the families present ({sorted(have)})")
    if len(keep) < len(components):
        _log(f"components {[c for c in components if c not in keep]} dropped: "
             f"only {sorted(have)} pubs present", log)
    components = keep
    fams = sorted({f for c in components for f in COMPONENT_LAYOUT[c][0]} | {"j0"})
    ideals = load_ideal_grids(ideal_template, fams, card=card, expect_ns=ns)
    # the CLI default is a {tag} template; the rehearsal path resolved it per
    # card, the command path did not (FileNotFoundError on the literal name)
    surrogate = load_wing_surrogate(wing_path_for(wing_surrogate, card), eta=eta)
    present = {(p["t"], p["dt"]) for j in jobs for p in map(parse_pub_name, j.bits) if p["family"] != "qpdf"}
    if times is not None:
        present = {(t, dt) for t, dt in present if any(abs(t - x) < 1e-9 for x in times)}
    written = {}
    os.makedirs(os.path.dirname(out_template.format(comp="00", t=0.0)) or ".", exist_ok=True)
    for comp in components:
        for t, dt in sorted(present):
            sl = component_slice(comp, t, jobs, ideals, lat, center, backend, anc, wing, dt,
                                 surrogate=surrogate, log=log, im=im)
            if sl is None:
                continue
            path = slice_path(out_template, comp, t, dt)
            np.savez(path, **sl)
            written[(comp, t) if abs(dt - DT) < 1e-9 else (comp, t, dt)] = path
            ok = ~sl["mask"][0]
            if log:
                log(f"slice {comp} t={t:.1f}{'' if abs(dt - DT) < 1e-9 else f' dt={dt:g}'}: "
                    f"kappa(center) {sl['kappa_v'][0][center]:.3f}, "
                    f"masked {int((~ok).sum())}/{ns}, median err "
                    f"{np.median(sl['C_err'][0][ok]) if ok.any() else np.nan:.4f}, "
                    + (f"median Im err {np.median(sl['C_err_im'][0][ok]):.4f}, "
                       if "C_err_im" in sl and ok.any() else "")
                    + (f"kept {sl['postselect_kept']:.3f} (mirror {sl['postselect_kept_mirror']:.3f}), "
                       if "postselect_window" in sl else "")
                    + f"nshot {sl['nshot']} -> {path}")
    return written


def kappa_summary(jobs: list[JobBits], ideals: dict, times, lat: Lattice, anc: str = "X") -> dict:
    """{f'{fam}_{probe}_kappa_t{T:.1f}', ..._mask_...} in the data/test/kappa_ns10.npz style."""
    out = {}
    ideal_j0 = ideals["j0"]
    for t in times:
        for job in jobs:
            r0 = _calib_J0(job, "j0", t, ideal_j0, ideal_j0, lat.ns // 2, anc, wing=False)
            if r0 is not None:
                out[f"j0_J0_kappa_t{t:.1f}"] = r0["kap"]
                out[f"j0_J0_mask_t{t:.1f}"] = r0["kap"] < KAP_MASK
        # Use the slice path so split readouts have the same diagnostics as
        # the correlator, including complete/split mixtures and repeats.
        r1 = component_slice("10", t, jobs, ideals, lat, lat.ns // 2, anc=anc, wing=False)
        if r1 is not None:
            for k in (1, 2):
                kap = r1[f"kappa{k}_v"][0]
                out[f"j0_J1T{k}_kappa_t{t:.1f}"] = kap
                out[f"j0_J1T{k}_mask_t{t:.1f}"] = kap < KAP_MASK
    return out


# ------------------------------------------------------------------ quasi-PDF bilinears
def qpdf_term(bits, lat: Lattice, center: int, m: int, sign: int) -> np.ndarray:
    """Per-shot value of the Wilson-line string between site ``center`` and
    site center + sign*2m read in a qpdf setting: product of the +-1 outcomes
    of the two end site qubits and of every qubit strictly between them
    (htensor/quasipdf.py:24-40: X/Y at the ends, Z on the interior)."""
    s = signs_from_bits(bits)
    qa, qb = sorted((lat.site_qubit(center), lat.site_qubit(center + sign * 2 * m)))
    cols = list(range(qa, qb + 1))
    return np.prod(s[:, cols], axis=1)


def estimate_qpdf(bits_by_setting: dict, lat: Lattice, center: int, ms=(1, 2, 3, 4, 5),
                  vac_bits_by_setting: dict | None = None) -> dict:
    """h(z) = <psi-bar(z) W psi(0)> for z = +-2m from the four settings
    qXXm, qYYm, qXYm, qYXm (Pauli at the centre / at the far ends):
      O_R = (<XX> + <YY>)/2,   O_I = (<X_a Y_b> - <Y_a X_b>)/2  with a < b,
    so for z > 0 (a = centre) X_a Y_b comes from qXY and Y_a X_b from qYX,
    for z < 0 (b = centre) X_a Y_b comes from qYX and Y_a X_b from qXY.
    With ``vac_bits_by_setting`` the vacuum value is subtracted (connected).
    The taste phase (-1)^m and the window are applied downstream
    (scripts/quasipdf_analysis.py).  -> {z: (h complex, err complex)}."""
    out = {}
    for m in ms:
        for sign in (+1, -1):
            def mean_err(setting, src):
                v = qpdf_term(src[f"q{setting}m{m}"], lat, center, m, sign)
                return v.mean(), v.std() / np.sqrt(len(v))
            vals = {k: mean_err(k, bits_by_setting) for k in ("XX", "YY", "XY", "YX")}
            xy, yx = (vals["XY"], vals["YX"]) if sign > 0 else (vals["YX"], vals["XY"])
            h = 0.5 * (vals["XX"][0] + vals["YY"][0]) + 0.5j * (xy[0] - yx[0])
            err = 0.5 * np.hypot(vals["XX"][1], vals["YY"][1]) + 0.5j * np.hypot(xy[1], yx[1])
            if vac_bits_by_setting is not None:
                vv = {k: mean_err(k, vac_bits_by_setting) for k in ("XX", "YY", "XY", "YX")}
                vxy, vyx = (vv["XY"], vv["YX"]) if sign > 0 else (vv["YX"], vv["XY"])
                h -= 0.5 * (vv["XX"][0] + vv["YY"][0]) + 0.5j * (vxy[0] - vyx[0])
                err = (np.hypot(err.real, 0.5 * np.hypot(vv["XX"][1], vv["YY"][1]))
                       + 1j * np.hypot(err.imag, 0.5 * np.hypot(vxy[1], vyx[1])))
            out[sign * 2 * m] = (complex(h), complex(err))
    return out


def qpdf_amplitude(bits_by_setting: dict, lat: Lattice, center: int, ms=(1, 2, 3, 4, 5),
                   vac_bits_by_setting: dict | None = None, z_bits=None, vac_z_bits=None) -> dict:
    """A(z) in the reference convention of scripts/quasipdf_analysis.py:

        A(z) = <chi^dag(c+z) W chi(c)> = (C_R - i C_I) / 2,   z != 0
        A(0) = <n(c)>                  (the local density = J0 on an even site)

    with C_R = <O_R>, C_I = <O_I> the Wilson-line bilinear expectation values
    (htensor/quasipdf.py:24-40), i.e. A = conj(h)/2 with h from
    ``estimate_qpdf``.  ``vac_bits_by_setting`` / ``vac_z_bits`` (the matching
    vacuum card's pubs) make every entry connected.  ``z_bits`` is a Z-setting
    bit array, needed only for the z = 0 entry.
    -> {z: (A complex, err complex)}, z = 0 and +-2m."""
    out = {}
    for z, (h, err) in estimate_qpdf(bits_by_setting, lat, center, ms, vac_bits_by_setting).items():
        out[z] = (complex(h.real - 1j * h.imag) / 2, complex(err.real + 1j * err.imag) / 2)
    if z_bits is not None:
        r = estimate_probes(z_bits, lat, "Z")
        val, err = r["J0"][center % lat.ns], r["J0_err"][center % lat.ns]
        if vac_z_bits is not None:
            rv = estimate_probes(vac_z_bits, lat, "Z")
            val = val - rv["J0"][center % lat.ns]
            err = float(np.hypot(err, rv["J0_err"][center % lat.ns]))
        out[0] = (complex(val), complex(err))
    return out


def _log(msg, log=print):
    if log:
        log(msg)


def components_for(families, components=None) -> list:
    """The components a card's pubs can actually produce.

    A vacuum card only ever runs j0 pubs, so asking it for W^{01} or W^{11}
    demands j1p1/j1p2 grids it does not have and never will.  That is a
    property of the card, not a missing file, so it is filtered rather than
    raised."""
    have = set(families)
    return [c for c in (components or COMPONENTS)
            if set(COMPONENT_LAYOUT[c][0]) <= have]


def qpdf_bits_by_card(bits_paths) -> dict:
    """Every qpdf pub in the given bits files, grouped as
    {card: {setting: array}}.  The card is the pub prefix's card part, so a
    composed campaign's eight width cards separate on their own."""
    out = {}
    for path in bits_paths:
        z = np.load(path, allow_pickle=True)
        for name in [str(x) for x in z["pub_names"]]:
            p = parse_pub_name(name)
            if p["family"] != "qpdf":
                continue
            pre = (p["prefix"] or "").rstrip(":")
            # 'preset.card:' -- the card name itself contains dots (k1.26, s0.75),
            # so the split is on the first one, not the last
            card = pre.split(".", 1)[1] if "." in pre else pre
            out.setdefault(card, {})[p["readout"]] = z[name]
    return out


def qpdf_vacuum_card(card: str, available) -> str | None:
    """The vacuum card whose subtraction makes another card's bilinears
    connected: same couplings, so 'relA' with 'relA', 'prod' with 'prod'.
    Subtracting the wrong one would leave a coupling-sized offset in h(0)."""
    if "_vac_" in card or card.endswith("_vac"):
        return None
    tag = "relA" if card.startswith("relA") else "prod"
    cands = [c for c in available if "_vac" in c and c.startswith(tag)]
    return cands[0] if cands else None


QPDF_SIG_M = 5.0                      # paper window (scripts/qpdf_card_refs.py:46)
QPDF_XS = np.linspace(-0.5, 1.5, 401)


def qpdf_distribution(h, ms, k0: float, sig_m: float = QPDF_SIG_M, xs=QPDF_XS):
    """Connected same-sublattice h(m) -> the quasi-distribution and its first
    moment, in the measured convention of scripts/quasipdf_analysis.py: taste
    phase (-1)^m, Gaussian window sigma_m, Fourier transform against P = k0
    per spatial site, normalize then take the moment on x in [-0.5, 1.5].
    -> (qt, norm, <x>)."""
    ms = np.asarray(ms, float)
    hh = np.asarray(h, complex) * (-1.0) ** ms
    w = np.exp(-ms ** 2 / (2 * sig_m ** 2))
    qt = np.array([(k0 / (2 * np.pi)) * np.sum(np.exp(1j * x * k0 * ms) * hh * w) for x in xs]).real
    norm = float(np.trapezoid(qt, xs))
    return qt, norm, float(np.trapezoid(xs * qt, xs) / norm)


def qpdf_reduce(bits_by_setting: dict, lat: Lattice, center: int, k0: float, ms=(1, 2, 3, 4, 5),
                vac_bits_by_setting: dict | None = None, sig_m: float = QPDF_SIG_M,
                xs=QPDF_XS, n_boot: int = 400, seed: int = 0) -> dict:
    """One card's qpdf pubs -> h(m), q(x) and <x> with shot errors.

    The error on <x> is resampled rather than propagated: <x> is a ratio of
    two integrals of a Fourier sum, so a linear propagation of the h errors
    would misstate it.  ``n_boot`` draws of h from its own errors give the
    spread directly."""
    mfull = np.concatenate([-np.asarray(ms)[::-1], [0], np.asarray(ms)])
    amps = qpdf_amplitude(bits_by_setting, lat, center, ms, vac_bits_by_setting,
                          z_bits=bits_by_setting.get(C.QPDF_Z),
                          vac_z_bits=(vac_bits_by_setting or {}).get(C.QPDF_Z))
    h, herr = qpdf_h_of_m(amps, mfull)
    qt, norm, xmean = qpdf_distribution(h, mfull, k0, sig_m, xs)
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n_boot):
        hb = (h.real + rng.normal(0, np.abs(herr.real))) + 1j * (h.imag + rng.normal(0, np.abs(herr.imag)))
        draws.append(qpdf_distribution(hb, mfull, k0, sig_m, xs)[2])
    return {"ms": mfull, "h": h, "h_err": herr, "xs": np.asarray(xs), "qt": qt,
            "norm": norm, "x": xmean, "x_err": float(np.std(draws)), "k0": float(k0),
            "sigma_m": float(sig_m), "n_boot": int(n_boot),
            "h0_measured": bool(C.QPDF_Z in bits_by_setting),
            "vacuum_subtracted": bool(vac_bits_by_setting)}


def qpdf_h_of_m(amplitudes: dict, ms=(-5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5)):
    """{z: (A, err)} -> (h array, err array) on the same-sublattice grid
    h(m) = A(2m) used by data/qpdf_card_refs.npz (key '<card>_h', m = -5..5).
    The staggered taste phase (-1)^m and the window are applied downstream."""
    h = np.array([amplitudes.get(2 * m, (np.nan, np.nan))[0] for m in ms], dtype=complex)
    e = np.array([amplitudes.get(2 * m, (np.nan, np.nan))[1] for m in ms], dtype=complex)
    return h, e
