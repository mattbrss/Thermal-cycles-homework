"""Scénarios d'hypothèses (R1233zd(E), optimum recalculé à chaque fois)."""
from micro_chp_group_02 import micro_chp, DEFAULT_PARAMS, K, D_EVAP

Q_heat = 14e3
BASE = {**DEFAULT_PARAMS, 'fluide': 'R1233zd(E)'}


def ligne(lab, **over):
    R = micro_chp.optimum(Q_heat, {**BASE, **over})
    if R is None:
        print(f"{lab:42s} : aucun point admissible")
    else:
        print(f"{lab:42s} : T_ev = {R.T_ev - K:5.1f} °C, surch. = {R.dt_sh:4.1f} K, PR = {R.PR:.2f}, "
              f"P_E = {R.P_E:5.0f} W, eta_ex = {R.eta_ex * 100:.1f} %, "
              f"D_evap = {R.D[D_EVAP]:.0f} W")
    return R


R_opt = ligne("Référence")
for tm in (140, 145):
    ligne(f"T_max = {tm} °C (au lieu de 135)", T_max=tm + K)
for val in (7, 5):
    ligne(f"Pincement évaporateur = {val} K", T_pinch_ev=val)
for pr, es in ((6.0, 0.70), (6.0, 0.65)):
    ligne(f"PR max = {pr}, eta_s = {es} si PR > 4.85", PR_max=pr, eta_s_hautPR=es)
ligne("Sans régénérateur", regenerateur=False)
print(f"Alternateur 0,80 -> 0,90 (calcul direct) : +{0.1 * R_opt.W_shaft:.0f} W")
