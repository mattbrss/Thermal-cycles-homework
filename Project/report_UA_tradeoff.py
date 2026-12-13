"""Compromis performance / taille des échangeurs (point de base, pincement variable)."""
import os
import numpy as np
import matplotlib.pyplot as plt
from micro_chp_group_02 import micro_chp, DEFAULT_PARAMS

Q_heat = 14e3
BASE = {**DEFAULT_PARAMS}

PLOT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'plots')
os.makedirs(PLOT_DIR, exist_ok=True)

pinchs = [3, 5, 7, 10, 15]
UA_tot, etas_ex = [], []
for p in pinchs:
    mc = micro_chp(Q_heat, {**BASE, 'T_pinch_cd': p, 'T_pinch_rec': p, 'T_pinch_ev': p}).evaluate()
    UA_tot.append(mc.UA_total(N=50))
    etas_ex.append(mc.eta_ex * 100)
    print(f"pincement = {p:2d} K : UA total = {UA_tot[-1]:6.0f} W/K, eta_ex = {etas_ex[-1]:.1f} %")

fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(np.array(UA_tot) / 1e3, etas_ex, "o-", color="#2B6CB0")
for p, x, y in zip(pinchs, UA_tot, etas_ex):
    ax.annotate(f"{p} K", (x / 1e3, y), textcoords="offset points", xytext=(6, -12), fontsize=8)
ax.set_xlabel("UA total des échangeurs [kW/K]")
ax.set_ylabel("eta_ex [%]")
ax.set_title("Performance contre taille des échangeurs (étiquette : pincement)", fontsize=10)
ax.grid(True, alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(PLOT_DIR, "compromis_UA.png"), dpi=150)

plt.show()
