# NT relabel copy of rt_wvac_fig10_v3.py (cards NT-xx, 2026-12-20): labels and output names only.
"""Fig. postdictions, v3 (card AN-80): panels (a), (b) of rt_wvac_fig10_v2.py only, the DHK return-probability
panel dropped.  Otherwise a copy of rt_wvac_fig10_v2.py.
Inputs: data/rt_wvac_ridge_fullx.json (scripts/rt_wvac_ridge.py with RT_XWIN=full).
Panel (b) (eps=0.2) is added when data/rt_wvac_cgkinA_ns30_T20.npz exists in the json."""
import json, sys, os, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from postdictions_figure import glue_curve, dhk_curve
BLUE, ORANGE, GREEN = "#0072B2", "#D55E00", "#009E73"
R = json.load(open("data/rt_wvac_ridge_fullx.json"))
cmp = np.load("data/cgk_spectrum_compare.npz"); true = np.load("data/dhk_Rt_true.npz")
KEY_B = "cgkinA_ns30_T12_chi256" if "cgkinA_ns30_T12_chi256" in R else "cgkinA_ns30"
has_b = KEY_B in R
assert has_b
fig, axs = plt.subplots(1, 2, figsize=(4.9, 2.45), constrained_layout=True)
def panel(ax, key, pubkey, label):
    jj = np.linspace(-13.5, 14.5, 400)
    ax.plot(jj, glue_curve(key[3:6] if key.startswith("cgkin") else "el", jj), "-", color="0.6", lw=1.2, label=r"ED, $N_s\leq20$")
    pa = cmp[pubkey]; ax.plot(pa[:, 0], pa[:, 1], "o", mfc="none", mec="0.2", ms=4, mew=1.0, label=r"published TN ($N_s{=}30$)")
    rows = [r for r in R[key]["rows"] if r["E1"] is not None]
    j = np.array([r["j"] for r in rows]); e = np.array([r["E1"] for r in rows])
    ax.plot(np.r_[-j[::-1], j], np.r_[e[::-1], e], "s", color=BLUE, ms=4.5, label=r"$W^{00}_{\rm vac}$ meson line ($N_s{=}30$, $t\leq6$)")
    ax.set_xlabel(r"$k N_x/2\pi$"); ax.text(0.04, 0.05, label, transform=ax.transAxes, fontsize=8)
panel(axs[0], "cgkel_ns30", "panel_a", r"$\varepsilon{=}1.0$"); axs[0].set_ylabel(r"$\Delta E$"); axs[0].legend(fontsize=6, loc="upper center", frameon=False)
axs[0].text(0.96, 0.05, "(a)", transform=axs[0].transAxes, fontsize=9, ha="right")
if has_b:
    panel(axs[1], KEY_B, "panel_c", r"$\varepsilon{=}0.2$"); axs[1].text(0.96, 0.05, "(b)", transform=axs[1].transAxes, fontsize=9, ha="right")
fig.savefig("data/rt_wvac_fig10_v3_nt_lg.pdf", dpi=200); fig.savefig("data/rt_wvac_fig10_v3_nt_lg.png", dpi=150); print("wrote data/rt_wvac_fig10_v3_nt_lg.pdf")
