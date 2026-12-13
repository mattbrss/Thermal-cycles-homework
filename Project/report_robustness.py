"""Robustesse de l'optimum au choix de l'objectif (R1233zd(E)) : eta_ex, P_E ou PES."""
from micro_chp_group_02 import micro_chp, DEFAULT_PARAMS, K

Q_heat = 14e3
BASE = {**DEFAULT_PARAMS, 'fluide': 'R1233zd(E)'}

for crit in ('eta_ex', 'P_E', 'PES'):
    R = micro_chp.optimum(Q_heat, BASE, critere=crit)
    print(f"max {crit:6s} : T_ev = {R.T_ev - K:5.1f} °C, surchauffe = {R.dt_sh:4.1f} K, "
          f"P_E = {R.P_E:.0f} W, eta_ex = {R.eta_ex * 100:.1f} %, "
          f"PES = {R.chp_indicators()['PES'] * 100:+.1f} %")
