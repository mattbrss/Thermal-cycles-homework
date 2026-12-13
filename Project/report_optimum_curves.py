"""Lecture de l'optimum : eta_ex en fonction de T_ev pour deux familles de cycles
(surchauffe minimale de 2 K, et surchauffe maximale T4 = T_max).
Les courbes s'arrêtent là où une contrainte est violée."""
import os
import numpy as np
import matplotlib.pyplot as plt
from CoolProp.CoolProp import PropsSI
from micro_chp_group_02 import micro_chp, DEFAULT_PARAMS, K

Q_heat = 14e3
BASE = {**DEFAULT_PARAMS, 'fluide': 'R1233zd(E)'}

PLOT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'plots')
os.makedirs(PLOT_DIR, exist_ok=True)

C_BASE, C_FINAL = "#2B6CB0", "#C4501F"

R_opt = micro_chp.optimum(Q_heat, BASE)
fluide, T_max = BASE['fluide'], BASE['T_max']

T_evs = np.arange(100, 136, 1) + K
fig, ax = plt.subplots(figsize=(7, 4.5))
for lab, dt_de, c in (("surchauffe minimale (2 K)", lambda te: 2.0, C_BASE),
                      (f"T4 = T_max = {T_max - K:.0f} °C", lambda te: T_max - te, C_FINAL)):
    eta = []
    for te in T_evs:
        try:
            eta.append(micro_chp(Q_heat, {**BASE, 'T_ev': te, 'dt_sh': max(dt_de(te), 1.0)})
                       .evaluate().eta_ex * 100)
        except Exception:
            eta.append(np.nan)
    ax.plot(T_evs - K, eta, color=c, lw=2, label=lab)

t_PR = PropsSI('T', 'P', BASE['PR_max'] * R_opt.p_cd, 'Q', 1, fluide) - K
ax.axvline(t_PR, color='0.3', ls='--', lw=1, label=f"limite PR = {BASE['PR_max']}")
ax.plot(R_opt.T_ev - K, R_opt.eta_ex * 100, 'o', color='0.15', ms=5)
ax.annotate(f"optimum : T_ev = {R_opt.T_ev - K:.1f} °C, surchauffe = {R_opt.dt_sh:.1f} K",
            (R_opt.T_ev - K, R_opt.eta_ex * 100), xytext=(-20, -45),
            textcoords='offset points', ha='right', fontsize=8,
            arrowprops=dict(arrowstyle='-', color='0.4'))
ax.set_xlabel("T_ev [°C]")
ax.set_ylabel("eta_ex [%]")
ax.set_title(f"{fluide} : l'optimum est à l'intersection des contraintes T4 et PR", fontsize=10)
ax.grid(True, alpha=0.3)
ax.legend(fontsize=8, loc='upper left')
fig.tight_layout()
fig.savefig(os.path.join(PLOT_DIR, "optimum_courbes.png"), dpi=150)

print(f"Optimum {fluide} : T_ev = {R_opt.T_ev - K:.1f} °C, surchauffe = {R_opt.dt_sh:.1f} K, "
      f"T4 = {R_opt.S[4]['T'] - K:.1f} °C (limite {T_max - K:.0f} °C), PR = {R_opt.PR:.2f} "
      f"(limite {BASE['PR_max']})")

plt.show()
