"""Optimisation (T_ev, surchauffe) pour chaque fluide candidat : maximum de eta_ex."""
from CoolProp.CoolProp import PropsSI
from micro_chp_group_02 import micro_chp, DEFAULT_PARAMS, K

Q_heat = 14e3
BASE = {**DEFAULT_PARAMS}

FLUIDES = ['R1233zd(E)', 'n-Pentane', 'R1234ze(E)', 'R1234yf', 'R1234ze(Z)', 'R32', 'R134a',
           'R152a', 'R290', 'R600a', 'R600', 'R717', 'R744']

resultats = {}
for fl in FLUIDES:
    mc = micro_chp.optimum(Q_heat, {**BASE, 'fluide': fl}, critere='eta_ex')
    if mc is None:
        print(f"{fl:12s} écarté : T_crit = {PropsSI('Tcrit', fl) - K:.0f} °C ou aucun point admissible")
    else:
        resultats[fl] = mc

print(f"\n {'Fluide':12s} {'T_ev':>6s} {'dT_sh':>6s} {'T4':>6s} {'PR':>5s} {'p_ev':>6s} "
      f"{'P_E':>6s} {'eta_el':>7s} {'eta_ex':>7s}")
for fl, R in sorted(resultats.items(), key=lambda kv: -kv[1].eta_ex):
    print(f" {fl:12s} {R.T_ev - K:6.1f} {R.dt_sh:6.1f} {R.S[4]['T'] - K:6.1f} {R.PR:5.2f} "
          f"{R.p_ev / 1e5:6.1f} {R.P_E:6.0f} {R.eta_el * 100:6.1f}% {R.eta_ex * 100:6.1f}%")
