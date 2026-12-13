"""Sensibilités : une variable à la fois (T_ev, surchauffe) autour du point de base."""
import os
import numpy as np
import matplotlib.pyplot as plt
from micro_chp_group_02 import micro_chp, DEFAULT_PARAMS, K, D_EVAP, D_DET

BASE = {**DEFAULT_PARAMS}          # R1233zd(E), T_ev = 120 °C, surchauffe = 10 K
Q_heat = 14e3

PLOT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'plots')
os.makedirs(PLOT_DIR, exist_ok=True)

C_BASE, C_FINAL, C_VAP = "#2B6CB0", "#C4501F", "#B7791F"


def balayage(nom, valeurs):
    """nom = 'T_ev' ou 'dt_sh' : variable balayée, l'autre reste au point de base."""
    out = {k: [] for k in ("P_E", "eta_ex", "D_ev", "D_det")}
    for v in valeurs:
        try:
            mc = micro_chp(Q_heat, {**BASE, nom: v}).evaluate()
            vals = (mc.P_E, mc.eta_ex * 100, mc.D[D_EVAP], mc.D[D_DET])
        except Exception:
            vals = (np.nan,) * 4
        for k, x in zip(out, vals):
            out[k].append(x)
    return out


T_evs = np.arange(95, 131, 5) + K
dt_shs = np.arange(2, 16, 2)
sens = {"T_ev [°C]": (T_evs - K, balayage("T_ev", T_evs)),
        "Surchauffe [K]": (dt_shs, balayage("dt_sh", dt_shs))}

for lab, (x, o) in sens.items():
    print(f"{lab:15s}: " + " | ".join(f"{xi:.0f} -> {e:.1f} %" for xi, e in zip(x, o['eta_ex'])))

fig, axs = plt.subplots(1, 2, figsize=(10, 4))
for ax, (lab, (x, o)) in zip(axs, sens.items()):
    ax.plot(x, o["D_ev"], "o-", color=C_FINAL, label="exergie détruite, évaporateur [W]")
    ax.plot(x, o["D_det"], "s-", color=C_VAP, label="exergie détruite, détendeur [W]")
    ax.plot(x, o["P_E"], "^-", color=C_BASE, label="électricité nette [W]")
    ax.set_xlabel(lab)
    ax.set_ylabel("[W]")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
fig.suptitle(f"Sensibilités autour du point de base - {BASE['fluide']}")
fig.tight_layout()
fig.savefig(os.path.join(PLOT_DIR, "sensibilites.png"), dpi=150)

plt.show()
