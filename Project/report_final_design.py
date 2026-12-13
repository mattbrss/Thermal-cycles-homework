"""Conception finale : R1233zd(E), régénérateur, détendeur de l'article (PR <= 4.85, T4 <= 135 °C)
et pincement de 5 K à l'évaporateur (bon échange côté vapeur qui condense : peu de surface en plus).
Comprend aussi l'étude d'un meilleur alternateur et le résumé base / final."""
import os
import numpy as np
import matplotlib.pyplot as plt
from CoolProp.CoolProp import PropsSI
from micro_chp_group_02 import micro_chp, DEFAULT_PARAMS, K, D_EVAP

Q_heat = 14e3
BASE = {**DEFAULT_PARAMS, 'fluide': 'R1233zd(E)'}          # T_ev = 120 °C, surchauffe = 10 K
FINAL = {**BASE, 'T_pinch_ev': 5}

PLOT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'plots')
os.makedirs(PLOT_DIR, exist_ok=True)

C_BASE, C_FINAL, C_EAU, C_VAP = "#2B6CB0", "#C4501F", "#2F855A", "#B7791F"


# ============================================================
# Figures de comparaison base / final
# ============================================================
def fig_Ts_comparaison(liste, fichier):
    """Base et conception finale sur un seul diagramme T-s."""
    mc0 = liste[0][1]
    f = mc0.fluide
    T_dome = np.linspace(mc0.T_ref - 10, PropsSI('Tcrit', f) - 1, 120)
    fig, ax = plt.subplots(figsize=(7, 4.8))
    ax.plot([PropsSI('S', 'T', T, 'Q', 0, f) / 1e3 for T in T_dome], T_dome - K, 'k', lw=0.8)
    ax.plot([PropsSI('S', 'T', T, 'Q', 1, f) / 1e3 for T in T_dome], T_dome - K, 'k', lw=0.8)

    def isobare(P, ha, hb, n=40):
        hs = np.linspace(ha, hb, n)
        return ([PropsSI('S', 'P', P, 'H', h, f) / 1e3 for h in hs],
                [PropsSI('T', 'P', P, 'H', h, f) - K for h in hs])

    for (nom, R), c in zip(liste, (C_BASE, C_FINAL)):
        S = R.S
        for a, b, P in ((2, 4, R.p_ev), (5, 1, R.p_cd)):
            ax.plot(*isobare(P, S[a]['H'], S[b]['H']), color=c)
        for a, b in ((1, 2), (4, 5)):
            ax.plot([S[a]['S'] / 1e3, S[b]['S'] / 1e3], [S[a]['T'] - K, S[b]['T'] - K], color=c)
        ax.plot([], [], color=c, label=f"{nom} : T_ev = {R.T_ev - K:.0f} °C, "
                f"T4 = {S[4]['T'] - K:.0f} °C, P_E = {R.P_E:.0f} W")
    ax.axhline(mc0.T_steam - K, color=C_VAP, ls='--', lw=1, label="vapeur 150 °C")
    ax.axhspan(mc0.T_cd_in - K, mc0.T_cd_out - K, color=C_EAU, alpha=0.15, label="eau 45-55 °C")
    ax.set_xlabel("s [kJ/kg/K]")
    ax.set_ylabel("T [°C]")
    ax.set_title(f"{f} : point de base et conception finale")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(fichier, dpi=150)


def fig_evap_comparaison(liste, fichier):
    """Évaporateur : le seul échangeur qui change vraiment entre base et final."""
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for (nom, R), c in zip(liste, (C_BASE, C_FINAL)):
        Q, Th, Tc = R.exchangers()["Évaporateur + préchauffeur"]
        ax.plot(Q / 1e3, Th - K, color=c, ls='--', lw=1)
        ax.plot(Q / 1e3, Tc - K, color=c, label=f"{nom} : {R.D[D_EVAP]:.0f} W d'exergie détruite")
    ax.set_xlabel("Q [kW]")
    ax.set_ylabel("T [°C]")
    ax.set_title("Évaporateur : vapeur (pointillés) et fluide ORC (traits pleins)", fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(fichier, dpi=150)


def fig_destructions_comparaison(liste, fichier):
    """Exergie détruite par composant : base contre conception finale."""
    noms = list(liste[0][1].D.keys())
    y = np.arange(len(noms))
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for k, ((nom, R), c) in enumerate(zip(liste, (C_BASE, C_FINAL))):
        ax.barh(y + (0.2 if k == 0 else -0.2), [R.D[n] for n in noms], height=0.4,
                color=c, label=f"{nom} (eta_ex = {R.eta_ex * 100:.1f} %)")
    ax.set_yticks(y)
    ax.set_yticklabels(noms)
    ax.invert_yaxis()
    ax.set_xlabel("Exergie détruite ou perdue [W]")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(fichier, dpi=150)


# ============================================================
# 1. Point de base et conception finale
# ============================================================
print("=" * 78 + "\n POINT DE BASE (T_ev = 120 °C, surchauffe = 10 K)\n" + "=" * 78)
R0 = micro_chp(Q_heat, BASE).evaluate()
R0.print_results()
R0.sizing()
C0 = R0.print_chp()

print("\n" + "=" * 78 + "\n CONCEPTION FINALE\n" + "=" * 78)
R_final = micro_chp.optimum(Q_heat, FINAL, maxiter=40)
if R_final is None:
    raise RuntimeError("Aucun point admissible pour la conception finale")
R_final.print_results()
UA_final = R_final.sizing()
C_final = R_final.print_chp()

comparaison = [("Base", R0), ("Final", R_final)]
R0.plot_TQ(os.path.join(PLOT_DIR, "TQ_base.png"))
R0.plot_balances(os.path.join(PLOT_DIR, "bilans_base.png"))
fig_Ts_comparaison(comparaison, os.path.join(PLOT_DIR, "Ts_comparaison.png"))
fig_evap_comparaison(comparaison, os.path.join(PLOT_DIR, "evap_comparaison.png"))
fig_destructions_comparaison(comparaison, os.path.join(PLOT_DIR, "destructions_comparaison.png"))

# ============================================================
# 2. Étude finale : un meilleur alternateur
# ============================================================
# Même cycle que la conception finale (mêmes états 1 à 6), on change seulement eta_elme.
# Puis on ré-optimise avec eta_elme = 0,90 pour vérifier que l'optimum ne bouge pas.
print("\n" + "=" * 78 + "\n ÉTUDE FINALE : MEILLEUR ALTERNATEUR (cycle final inchangé)\n" + "=" * 78)
for val in (0.80, 0.85, 0.90, 0.95):
    R = micro_chp(Q_heat, {**FINAL, 'T_ev': R_final.T_ev, 'dt_sh': R_final.dt_sh,
                           'eta_elme': val}).evaluate()
    C = R.chp_indicators()
    print(f"eta_elme = {val:.2f} : P_E = {R.P_E:5.0f} W ({R.P_E - R_final.P_E:+4.0f} W), "
          f"eta_el = {R.eta_el * 100:.1f} %, eta_ex = {R.eta_ex * 100:.1f} %, "
          f"D_alternateur = {R.D['Alternateur']:.0f} W, PES = {C['PES'] * 100:+.1f} %, "
          f"{C['kWh_an']:.0f} kWh/an")
R_alt = micro_chp.optimum(Q_heat, {**FINAL, 'eta_elme': 0.90}, maxiter=25)
print(f"Optimum ré-optimisé avec eta_elme = 0,90 : T_ev = {R_alt.T_ev - K:.1f} °C, "
      f"surch. = {R_alt.dt_sh:.1f} K, P_E = {R_alt.P_E:.0f} W "
      f"(cycle final : T_ev = {R_final.T_ev - K:.1f} °C, surch. = {R_final.dt_sh:.1f} K)")

# ============================================================
# 3. Résumé
# ============================================================
print("\n" + "=" * 78 + "\n RÉSUMÉ\n" + "=" * 78)
for nom, R, C in (("Point de base", R0, C0), ("Conception finale", R_final, C_final)):
    D3 = sorted(R.D.items(), key=lambda kv: -kv[1])[:3]
    print(f"{nom:18s}: T_ev = {R.T_ev - K:.1f} °C, surch. = {R.dt_sh:.1f} K, "
          f"T4 = {R.S[4]['T'] - K:.1f} °C, T_cd = {R.T_cd - K:.1f} °C, PR = {R.PR:.2f}")
    print(f"{'':18s}  P_E = {R.P_E:.0f} W, eta_el = {R.eta_el * 100:.1f} %, "
          f"eta_ex = {R.eta_ex * 100:.1f} %, PES = {C['PES'] * 100:+.1f} %, phi = {C['phi']:.1f}, "
          f"{C['kWh_an']:.0f} kWh/an")
    print(f"{'':18s}  pertes principales : " + ", ".join(f"{k} {v:.0f} W" for k, v in D3))
print(f"Gain final / base : {R_final.P_E - R0.P_E:+.0f} W "
      f"({(R_final.P_E / R0.P_E - 1) * 100:+.0f} %), UA total final = {sum(UA_final.values()):.0f} W/K")

plt.show()

# QUESTIONS POUR LES ASSISTANTS
# 1 - Peut-on choisir un meilleur alternateur pour avoir un PES positif ?
# 2 - Est-ce qu'un rendement exergétique d'environ 50-60% c'est good ?
# 3 - Peut-on améliorer le système en lui-même, hors thermodynamique ? (taille des tuyaux, composants, ...)
