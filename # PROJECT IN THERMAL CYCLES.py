# PROJECT IN THERMAL CYCLES
# Group 02 - B. Matthieu and D. Loïc
# Microcogénération domestique par ORC régénératif

import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import differential_evolution, brentq
from CoolProp.CoolProp import PropsSI

# CYCLE (avec 2 pressions diffs)
# 1  : sortie condenseur / entrée pompe (liquide saturé, p_cd)
# 2  : sortie pompe (liquide, p_ev)
# 3  : sortie régénérateur / entrée préchauffeur (liquide, p_ev)
# 3' : sortie préchauffeur / entrée évaporateur (liquide saturé, p_ev)
# 4  : entrée détendeur (vapeur surchauffée, p_ev)
# 5  : sortie détendeur (vapeur, p_cd)
# 6  : sortie régénérateur / entrée condenseur (vapeur, p_cd)

# Parties longues : mettre à False pendant les essais
FAIRE_OPTIM_FLUIDES = True
FAIRE_COURBES_OPTIMUM = True
FAIRE_ROBUSTESSE = True
FAIRE_SCENARIOS = True
FAIRE_COMPROMIS_UA = True

plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.3})
K = 273.15

# =============================================================================
# A. DONNÉES ET HYPOTHÈSES
# =============================================================================
t_0 = 15+K             # [K]  état de référence du cours
p_0 = 100e3            # [Pa]

fluides = ['R1233zd(E)', 'n-Pentane', 'R1234ze(E)', 'R1234yf', 'R1234ze(Z)', 'R32', 'R134a',
           'R152a', 'R290', 'R600a', 'R600', 'R717', 'R744']

# données imposées par le cas d'étude
Q_heat = 14e3          # [W]
t_cd_in = 45+K         # [K] eau de chauffage, entrée condenseur (retour)
t_cd_out = 55+K        # [K] eau de chauffage, sortie condenseur (départ)
t_ev_in = 150+K        # [K] vapeur d'eau saturée, entrée évaporateur

# composants (article, Tables 4 et 5)
eta_s = 0.734          # rendement isentropique du scroll (mesuré pour 3.65 <= PR <= 4.85)
eta_mec = 0.87         # rendement mécanique du scroll
eta_pump = 0.85        # pompe : eta_pump = v*dp/dh
eta_elme = 0.8         # alternateur : hypothèse (non donné)
w_water_pump = 45      # [W] pompes à eau
eta_fluide = {'R1233zd(E)': (0.734, 0.87),    # (eta_s, eta_mec) des fluides testés ;
              'n-Pentane':  (0.722, 0.836)}   # les autres : même détendeur que R1233zd(E)

# échangeurs
t_pinch_cd = 5         # [K]
t_pinch_rec = 5        # [K]
t_pinch_ev = 10        # [K]
avec_regenerateur = True

# contraintes
t_max = 135+K          # [K] T max à l'entrée du détendeur : domaine testé dans l'article
PR_max = 4.85          # rapport de pression max (domaine où eta_s a été mesuré)
PR_mesure = 4.85
eta_s_hautPR = None    # eta_s supposé si PR > PR_mesure (None : pas de dégradation)
p_ev_max = 25e5        # [Pa] pression de service max (scroll + échangeurs)
p_cd_min = 1e5         # [Pa] pas d'infiltration d'air
frac_pcrit = 0.9       # p_ev <= 0.9 p_crit : cycle sous-critique

# cas d'étude : chaudière et critères de cogénération (cours, S3 et S13)
eta_gen = 0.89         # rendement de la chaudière déduit de l'article :
                       # (W_shaft + Q_th) / Q_gaz = (1.34 + 14.36) / 17.6 (Table 3)
eta_E_ref, eta_Q_ref = 0.55, 0.90
heures_an = 2000       # [h/an] heures de chauffage équivalentes : hypothèse

# dimensionnement (hypothèses)
U_hx = 2000            # [W/m2/K] échangeur à plaques
n_rpm = 3218           # [tr/min] (article, Table 3)
r_v_scroll = 3.85      # rapport volumique intégré du scroll (article, Table 5)
V_sw_scroll = 65e-6    # [m3] volume balayé en mode compresseur (article, Table 5)
u_vapeur = 15          # [m/s] vitesse dans la conduite vapeur basse pression
L_tuyau = 2            # [m]
mu_vapeur = 1.2e-5     # [Pa s] viscosité supposée si CoolProp n'en a pas (R1233zd(E)) : hypothèse

p_W = 2e5                                               # [Pa] circuit de chauffage
p_satvap = PropsSI('P', 'T', t_ev_in, 'Q', 1, "Water")  # [Pa] vapeur saturée à 150 °C

# point de base
t_ev = 120+K           # [K]
dt_surchauffe = 10     # [K]

# eau de chauffage (indépendante du cycle)
hw_in = PropsSI('H', 'P', p_W, 'T', t_cd_in, "Water")
hw_out = PropsSI('H', 'P', p_W, 'T', t_cd_out, "Water")
sw_in = PropsSI('S', 'P', p_W, 'T', t_cd_in, "Water")
sw_out = PropsSI('S', 'P', p_W, 'T', t_cd_out, "Water")
m_w = Q_heat/(hw_out-hw_in)


# =============================================================================
# B. FONCTIONS DE CALCUL
# =============================================================================
def ex(h, s):
    """Exergie spécifique ; h0 et s0 s'annulent dans toutes les différences."""
    return h - t_0*s


def etas(fluide):
    """(eta_s, eta_mec) du détendeur pour ce fluide."""
    return eta_fluide.get(fluide, (eta_s, eta_mec))


def state(n1, v1, n2, v2, fluide):
    return {k: PropsSI(k.upper(), n1, v1, n2, v2, fluide) for k in ['T', 'P', 'H', 'S']}


def TQ_diagram(hot, cold, N=30):
    """Profils T-Q d'un échangeur à contre-courant (Q compté depuis le bout froid)."""
    f_h, p_h, h_h_in, h_h_out, m_h = hot
    f_c, p_c, h_c_in, h_c_out, m_c = cold
    Q = np.linspace(0, m_h*(h_h_in-h_h_out), N)
    t_h = np.array([PropsSI('T', 'P', p_h, 'H', h_h_out+q/m_h, f_h) for q in Q])
    t_c = np.array([PropsSI('T', 'P', p_c, 'H', h_c_in+q/m_c, f_c) for q in Q])
    return Q, t_h, t_c


def UA_from_TQ(Q, t_h, t_c):
    """UA par la méthode LMTD, tranche par tranche (valable avec changement de phase)."""
    dT = t_h - t_c
    dT_a, dT_b = dT[:-1], dT[1:]
    with np.errstate(divide='ignore', invalid='ignore'):
        dT_lm = np.where(np.abs(dT_a - dT_b) < 1e-6, dT_a, (dT_a - dT_b)/np.log(dT_a/dT_b))
    return np.sum(np.diff(Q)/dT_lm)


def recuperator(fluide, h_5, h_2, t_2, p_ev, p_cd):
    """Chaleur récupérée (par kg) au pincement : d'abord au bout froid
    (T6 = T2 + pinch), sinon recherche du pincement par bissection."""
    if not avec_regenerateur:
        return 0
    q = h_5 - PropsSI('H', 'P', p_cd, 'T', t_2+t_pinch_rec, fluide)
    if q <= 0:
        return 0

    def dt_min(q):
        _, t_h, t_c = TQ_diagram((fluide, p_cd, h_5, h_5-q, 1), (fluide, p_ev, h_2, h_2+q, 1), N=20)
        return np.min(t_h-t_c)

    if dt_min(q) >= t_pinch_rec - 0.01:
        return q
    return brentq(lambda x: dt_min(x) - t_pinch_rec, 0, q)


def cycle(fluide, t_ev, dt_sh, t_cd):
    """États 1 à 6 du cycle (par kg)."""
    p_ev = PropsSI('P', 'T', t_ev, 'Q', 1, fluide)
    p_cd = PropsSI('P', 'T', t_cd, 'Q', 0, fluide)
    es = etas(fluide)[0]
    if eta_s_hautPR is not None and p_ev/p_cd > PR_mesure:
        es = eta_s_hautPR                            # hors du domaine mesuré
    S = {}
    S[1] = state('P', p_cd, 'Q', 0, fluide)
    v_1 = 1/PropsSI('D', 'P', p_cd, 'Q', 0, fluide)
    S[2] = state('P', p_ev, 'H', S[1]['H']+v_1*(p_ev-p_cd)/eta_pump, fluide)
    S[4] = state('P', p_ev, 'T', t_ev+dt_sh, fluide)
    h_5s = PropsSI('H', 'P', p_cd, 'S', S[4]['S'], fluide)
    S[5] = state('P', p_cd, 'H', S[4]['H'] - es*(S[4]['H']-h_5s), fluide)
    q_rec = recuperator(fluide, S[5]['H'], S[2]['H'], S[2]['T'], p_ev, p_cd)
    S[6] = state('P', p_cd, 'H', S[5]['H']-q_rec, fluide)
    S[3] = state('P', p_ev, 'H', S[2]['H']+q_rec, fluide)
    S["3'"] = state('P', p_ev, 'Q', 0, fluide)
    S["h5s"] = h_5s
    return S


def condenser_pinch(fluide, t_ev, dt_sh, t_cd=60+K):
    """Pincement au point de rosée -> t_cd (itération)."""
    for _ in range(30):
        S = cycle(fluide, t_ev, dt_sh, t_cd)
        h_dew = PropsSI('H', 'P', S[1]['P'], 'Q', 1, fluide)
        f = (h_dew-S[1]['H'])/(S[6]['H']-S[1]['H'])     # part de la chaleur cédée en condensant
        t_cd_new = t_cd_in + f*(t_cd_out-t_cd_in) + t_pinch_cd
        if abs(t_cd_new-t_cd) < 1e-3:
            return t_cd_new, S
        t_cd = t_cd_new
    raise RuntimeError("Convergence not reached in condenser_pinch")


def evaporator_pinch(S, m):
    """Méthode du pincement : point de bulle ou bout froid (le plus contraignant)."""
    h_st_in = PropsSI('H', 'P', p_satvap, 'Q', 1, "Water")
    Q_evap = m*(S[4]['H']-S["3'"]['H'])
    Q_in = m*(S[4]['H']-S[3]['H'])
    m_st_a = Q_evap/(h_st_in-PropsSI('H', 'P', p_satvap, 'T', S["3'"]['T']+t_pinch_ev, "Water"))
    m_st_b = Q_in/(h_st_in-PropsSI('H', 'P', p_satvap, 'T', S[3]['T']+t_pinch_ev, "Water"))
    m_st = max(m_st_a, m_st_b)
    h_mid = h_st_in-Q_evap/m_st
    h_out = h_st_in-Q_in/m_st
    return dict(m_st=m_st, h_in=h_st_in, h_mid=h_mid, h_out=h_out, Q_evap=Q_evap, Q_in=Q_in,
                t_mid=PropsSI('T', 'P', p_satvap, 'H', h_mid, "Water"),
                x_mid=PropsSI('Q', 'P', p_satvap, 'H', h_mid, "Water"),
                t_out=PropsSI('T', 'P', p_satvap, 'H', h_out, "Water"),
                pinch_at="point de bulle" if m_st_a >= m_st_b else "bout froid")


def simulate(fluide, t_ev, dt_sh):
    """Un point de fonctionnement complet (énergie + exergie).
    Lève ValueError si une contrainte est violée."""
    if t_ev + dt_sh > t_ev_in - t_pinch_ev:
        raise ValueError("T4 trop haute pour la source à 150 °C")
    if t_ev + dt_sh > t_max:
        raise ValueError("T4 > température maximale admissible")
    p_ev = PropsSI('P', 'T', t_ev, 'Q', 1, fluide)
    if p_ev > frac_pcrit*PropsSI('Pcrit', fluide):
        raise ValueError("p_ev trop proche du point critique")
    if p_ev > p_ev_max:
        raise ValueError("p_ev > pression de service maximale")

    t_cd, S = condenser_pinch(fluide, t_ev, dt_sh)
    p_cd = S[1]['P']
    if p_cd < p_cd_min:
        raise ValueError("p_cd < 1 bar")
    if p_ev/p_cd > PR_max:
        raise ValueError("PR trop élevé")
    if S[5]['H'] < PropsSI('H', 'P', p_cd, 'Q', 1, fluide):
        raise ValueError("détente humide")
    m = Q_heat/(S[6]['H']-S[1]['H'])                 # débit imposé par les 14 kW
    EV = evaporator_pinch(S, m)

    em = etas(fluide)[1]
    W_exp = m*(S[4]['H'] - S[5]['H'])
    W_shaft = em*W_exp
    W_pump = m*(S[2]['H'] - S[1]['H'])
    P_E = eta_elme*W_shaft - W_pump - w_water_pump
    W_mcy = W_exp - W_pump

    E = {i: ex(S[i]['H'], S[i]['S']) for i in (1, 2, 3, 4, 5, 6)}
    s_st_in = PropsSI('S', 'P', p_satvap, 'H', EV['h_in'], "Water")
    s_st_out = PropsSI('S', 'P', p_satvap, 'H', EV['h_out'], "Water")
    E_in = EV['m_st']*(ex(EV['h_in'], s_st_in) - ex(EV['h_out'], s_st_out))
    E_Q = m_w*(ex(hw_out, sw_out) - ex(hw_in, sw_in))
    D = {
        "Évaporateur + préch.": E_in - m*(E[4] - E[3]),
        "Détendeur (interne)":  m*t_0*(S[5]['S'] - S[4]['S']),
        "Condenseur":           m*(E[6] - E[1]) - E_Q,
        "Alternateur":          (1 - eta_elme)*W_shaft,
        "Pertes mécaniques":    (1 - em)*W_exp,
        "Pompes à eau":         w_water_pump,
        "Régénérateur":         m*((E[5] - E[6]) - (E[3] - E[2])),
        "Pompe ORC":            m*t_0*(S[2]['S'] - S[1]['S']),
    }
    return dict(fluide=fluide, t_ev=t_ev, dt_sh=dt_sh, t_cd=t_cd, p_ev=p_ev, p_cd=p_cd,
                PR=p_ev/p_cd, S=S, m=m, EV=EV, W_exp=W_exp, W_shaft=W_shaft, W_pump=W_pump,
                W_mcy=W_mcy, P_E=P_E, Q_in=EV['Q_in'], E_in=E_in, E_Q=E_Q, D=D,
                eta_cyclen=W_mcy/EV['Q_in'], eta_el=P_E/EV['Q_in'],
                eta_ex=(P_E + E_Q)/E_in,
                residu=E_in - P_E - E_Q - sum(D.values()))


def indicateurs_chp(R, eta_g=None):
    """Critères de cogénération du cours (S13), chaudière de rendement eta_gen."""
    eta_g = eta_gen if eta_g is None else eta_g
    fuel = R['Q_in']/eta_g
    aE, aQ = R['P_E']/fuel, Q_heat/fuel
    return dict(fuel=fuel, alpha_E=aE, alpha_Q=aQ, phi=Q_heat/R['P_E'], eta_overen=aE + aQ,
                PES=1 - 1/(aE/eta_E_ref + aQ/eta_Q_ref), kWh_an=R['P_E']*heures_an/1e3,
                eta_E_marg=eta_g*R['P_E']/R['W_mcy'])


def score(R, critere):
    if critere == 'eta_ex':
        return R['eta_ex']
    if critere == 'P_E':
        return R['P_E']/1e3
    if critere == 'PES':
        return indicateurs_chp(R)['PES']
    raise ValueError(critere)


def objectif(x, fluide, critere):
    try:
        return -score(simulate(fluide, x[0], x[1]), critere)
    except Exception:
        return 10.0                                  # point non admissible


def optimum(fl, critere='eta_ex', maxiter=25):
    """Optimum (t_ev, dt_sh) d'un fluide pour un critère ; None si rien d'admissible."""
    t_ev_max = min(t_ev_in - t_pinch_ev, t_max, PropsSI('Tcrit', fl) - 5) - 1
    if t_ev_max < 70+K:
        return None
    res = differential_evolution(objectif, [(70+K, t_ev_max), (1, 25)], args=(fl, critere),
                                 seed=0, maxiter=maxiter, popsize=10, polish=False)
    return simulate(fl, *res.x) if res.fun < 9 else None


def echangeurs(R, N=100):
    """Profils T-Q des échangeurs d'un point de fonctionnement."""
    S, EV, m, f = R['S'], R['EV'], R['m'], R['fluide']
    HX = {
        "Évaporateur + préchauffeur": TQ_diagram(("Water", p_satvap, EV["h_in"], EV["h_out"], EV["m_st"]),
                                                 (f, S[4]["P"], S[3]["H"], S[4]["H"], m), N),
        "Condenseur": TQ_diagram((f, S[6]["P"], S[6]["H"], S[1]["H"], m),
                                 ("Water", p_W, hw_in, hw_out, m_w), N),
    }
    if S[5]["H"] - S[6]["H"] > 1.0:
        HX["Régénérateur"] = TQ_diagram((f, S[5]["P"], S[5]["H"], S[6]["H"], m),
                                        (f, S[2]["P"], S[2]["H"], S[3]["H"], m), N)
    return HX


def tuyau(fluide, P, h, m, u, L, rugosite=1.5e-6):
    """Diamètre pour une vitesse u, perte de charge (Haaland) et perte d'exergie."""
    rho = PropsSI('D', 'P', P, 'H', h, fluide)
    try:
        mu = PropsSI('V', 'P', P, 'H', h, fluide)
    except ValueError:
        mu = mu_vapeur                              # pas de modèle de viscosité dans CoolProp
    T = PropsSI('T', 'P', P, 'H', h, fluide)
    D = np.sqrt(4*m/(np.pi*rho*u))
    Re = rho*u*D/mu
    f = (-1.8*np.log10((rugosite/D/3.7)**1.11 + 6.9/Re))**-2
    dp = f*(L/D)*rho*u**2/2
    return D, Re, dp, m*t_0*dp/(rho*T)                # laminage : T ds = -v dp


# --- affichages ---
def titre(txt):
    print("\n" + "="*78 + f"\n {txt}\n" + "="*78)


def afficher(R):
    S, EV = R['S'], R['EV']
    print(f"Fluide {R['fluide']} | T_ev = {R['t_ev']-K:.1f} °C (p_ev = {R['p_ev']/1e5:.2f} bar) | "
          f"surchauffe = {R['dt_sh']:.1f} K | T4 = {S[4]['T']-K:.1f} °C")
    print(f"T_cd = {R['t_cd']-K:.1f} °C (p_cd = {R['p_cd']/1e5:.2f} bar) | PR = {R['PR']:.2f} | "
          f"débits : ORC {R['m']:.4f} kg/s, vapeur {EV['m_st']*3600:.1f} kg/h, eau {m_w:.3f} kg/s")
    print(f"Vapeur : T_mid = {EV['t_mid']-K:.1f} °C (titre {EV['x_mid']:.2f}), "
          f"sortie {EV['t_out']-K:.1f} °C, pincement au {EV['pinch_at']}")
    print(" État   T [°C]   P [bar]   h [kJ/kg]   s [kJ/kg/K]")
    for i in (1, 2, 3, "3'", 4, 5, 6):
        print(f"  {str(i):3s}  {S[i]['T']-K:7.1f}  {S[i]['P']/1e5:7.2f}   "
              f"{S[i]['H']/1e3:9.2f}   {S[i]['S']/1e3:9.4f}")
    print(f"Q_in = {R['Q_in']/1e3:.2f} kW | W_mcy = {R['W_mcy']:.0f} W | P_E = {R['P_E']:.0f} W | "
          f"eta_cyclen = {R['eta_cyclen']*100:.1f} % | eta_el = {R['eta_el']*100:.1f} %")
    print(f"Exergie : E_in = {R['E_in']:.0f} W, P_E = {R['P_E']:.0f} W, E_Q = {R['E_Q']:.0f} W, "
          f"eta_ex = {R['eta_ex']*100:.1f} % (résidu {R['residu']:.1e} W)")
    for k, v in sorted(R['D'].items(), key=lambda kv: -kv[1]):
        print(f"  {k:22s} {v:6.0f} W  ({v/R['E_in']*100:4.1f} %)")


def afficher_dimensionnement(R):
    UA = {nom: UA_from_TQ(*prof) for nom, prof in echangeurs(R).items()}
    print("Échangeurs (U = %d W/m2/K) :" % U_hx)
    for nom, ua in UA.items():
        print(f"  {nom:28s} UA = {ua:6.0f} W/K -> A = {ua/U_hx:.2f} m2")
    print(f"  {'Total':28s} UA = {sum(UA.values()):6.0f} W/K")
    S, m, f = R['S'], R['m'], R['fluide']
    v4 = 1/PropsSI('D', 'P', S[4]['P'], 'H', S[4]['H'], f)
    v5 = 1/PropsSI('D', 'P', S[5]['P'], 'H', S[5]['H'], f)
    V_suc = m*v4/(n_rpm/60)
    print(f"Détendeur : V4 = {m*v4*1e3:.2f} L/s | v5/v4 = {v5/v4:.2f} (scroll : {r_v_scroll}, "
          f"{'sous-détente' if v5/v4 > r_v_scroll else 'sur-détente'}) | volume balayé "
          f"requis = {V_suc*r_v_scroll*1e6:.0f} cm3 (article : {V_sw_scroll*1e6:.0f} cm3)")
    D, Re, dp, Ed = tuyau(f, S[5]['P'], S[5]['H'], m, u_vapeur, L_tuyau)
    print(f"Conduite vapeur BP ({L_tuyau} m à {u_vapeur} m/s) : D = {D*1e3:.0f} mm, Re = {Re:.0f}, "
          f"dp = {dp/1e3:.2f} kPa ({dp/S[5]['P']*100:.1f} % de p_cd), perte d'exergie = {Ed:.1f} W")
    return UA


def afficher_chp(R):
    C = indicateurs_chp(R)
    print(f"Cas d'étude : P_E = {R['P_E']/1e3:.2f} kW -> {C['kWh_an']:.0f} kWh/an | "
          f"phi = {C['phi']:.1f} | eta_overen = {C['eta_overen']*100:.1f} % | "
          f"PES = {C['PES']*100:+.1f} % | rendement électrique marginal = {C['eta_E_marg']*100:.0f} %")
    print("  PES selon le rendement de la chaudière : " + " | ".join(
        f"eta_gen = {eg:.2f} -> {indicateurs_chp(R, eg)['PES']*100:+.1f} %" for eg in (0.85, 0.89, 0.92, 0.95)))
    return C


def validation_article(fluide):
    """Recalcule le point nominal mesuré de la Table 3.
    Attention : la « heat input » de la Table 3 est mesurée par un compteur de gaz
    (Table 2) : c'est le combustible de la chaudière, pas la chaleur reçue par l'ORC.
    Chaleur reçue par l'ORC = bilan des sorties mesurées (ORC supposé adiabatique) :
    Q_ORC = W_shaft + Q_th."""
    d = {'R1233zd(E)': dict(P4=1.05e6, T4=135, P5=0.29e6, m=0.069, Q_gaz=17.6e3,
                            T5=102, W_shaft=1.34, P_E=0.98, Q_cd=14.36, eta_cycs=12.6),
         'n-Pentane':  dict(P4=1.02e6, T4=136, P5=0.30e6, m=0.035, Q_gaz=17.8e3,
                            T5=104, W_shaft=1.31, P_E=0.95, Q_cd=14.44, eta_cycs=13.2)}[fluide]
    es, em = etas(fluide)
    m = d['m']
    Q_orc = (d['W_shaft'] + d['Q_cd'])*1e3            # chaleur reçue par l'ORC (bilan)
    S4 = state('P', d['P4'], 'T', d['T4']+K, fluide)
    h5s = PropsSI('H', 'P', d['P5'], 'S', S4['S'], fluide)
    h5 = S4['H'] - es*(S4['H'] - h5s)
    h5_mes = PropsSI('H', 'P', d['P5'], 'T', d['T5']+K, fluide)   # avec la T5 mesurée
    S1 = state('P', d['P5'], 'Q', 0, fluide)
    v1 = 1/PropsSI('D', 'P', d['P5'], 'Q', 0, fluide)
    h2 = S1['H'] + v1*(d['P4'] - d['P5'])/eta_pump
    h3 = S4['H'] - Q_orc/m                           # état 3 déduit de la chaleur reçue
    h6 = h5 - (h3 - h2)                              # bilan du régénérateur
    W_shaft = em*m*(S4['H'] - h5)
    P_E = eta_elme*W_shaft - m*(h2 - S1['H']) - w_water_pump
    lignes = [("T5 [°C]", PropsSI('T', 'P', d['P5'], 'H', h5, fluide) - K, d['T5']),
              ("eta_cyc,s (Eq. 11) [%]", (S4['H'] - h5s)/(S4['H'] - h3)*100, d['eta_cycs']),
              ("Chaleur au condenseur [kW]", m*(h6 - S1['H'])/1e3, d['Q_cd']),
              ("Puissance à l'arbre [kW]", W_shaft/1e3, d['W_shaft']),
              ("  idem avec T5 mesurée [kW]", em*m*(S4['H'] - h5_mes)/1e3, d['W_shaft']),
              ("Électricité nette [kW]", P_E/1e3, d['P_E']),
              ("eta_cyc, sur le gaz [%]", W_shaft/d['Q_gaz']*100, d['W_shaft']*1e3/d['Q_gaz']*100)]
    print(f"\n{fluide} (Table 3 : {d['P4']/1e6} MPa, {d['T4']} °C -> {d['P5']/1e6} MPa, {m} kg/s ; "
          f"chaleur reçue par l'ORC = {Q_orc/1e3:.2f} kW, chaudière = {Q_orc/d['Q_gaz']*100:.1f} %)")
    print(f" {'Grandeur':28s} {'Modèle':>8s} {'Article':>8s} {'Écart':>8s}")
    for nom, mod, art in lignes:
        print(f" {nom:28s} {mod:8.2f} {art:8.2f} {(mod - art)/art*100:+7.1f} %")
    return lignes


# =============================================================================
# C. FIGURES
# =============================================================================
C_BASE, C_FINAL, C_EAU, C_VAP = "#2B6CB0", "#C4501F", "#2F855A", "#B7791F"


def fig_validation_fig4(fichier, p5=0.29e6):
    """Fig. 4 de l'article : eta_cyc(T4) pour deux PR, les deux fluides côte à côte."""
    lus = {'R1233zd(E)': {3.65: (6.6, 10.3), 4.85: (9.0, 13.6)},   # lus sur la Fig. 4
           'n-Pentane':  {3.65: (6.2, 10.3), 4.85: (8.4, 13.8)}}
    T4s = np.arange(125, 166, 5) + K
    fig, axs = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, fluide in zip(axs, lus):
        em = etas(fluide)[1]
        t_sat5 = PropsSI('T', 'P', p5, 'Q', 0, fluide)
        for PR, c in ((3.65, C_BASE), (4.85, C_FINAL)):
            t_sat4 = PropsSI('T', 'P', PR*p5, 'Q', 1, fluide)
            eta = []
            for T4 in T4s:
                if T4 < t_sat4 + 1:
                    eta.append(np.nan)
                    continue
                S = cycle(fluide, t_sat4, T4 - t_sat4, t_sat5)
                eta.append(em*(S[4]['H'] - S[5]['H'])/(S[4]['H'] - S[3]['H'])*100)
            print(f"Fig. 4, {fluide:10s} PR = {PR} : modèle {np.nanmin(eta):.1f} -> "
                  f"{np.nanmax(eta):.1f} % | article {lus[fluide][PR][0]} -> {lus[fluide][PR][1]} %")
            ax.plot(T4s - K, eta, '-', color=c, label=f"modèle, PR = {PR}")
            ax.plot([125, 165], lus[fluide][PR], 'o', color=c, mfc='white',
                    label=f"article (lu sur la figure), PR = {PR}")
        ax.set_title(fluide)
        ax.set_xlabel("T4 [°C]")
    axs[0].set_ylabel("eta_cyc [%]")
    axs[0].legend(fontsize=8)
    fig.suptitle("Comparaison avec la Fig. 4 de l'article")
    fig.tight_layout()
    fig.savefig(fichier, dpi=150)


def fig_TQ(R, fichier):
    """Diagrammes T-Q des échangeurs d'un point (méthode du pincement)."""
    HX = echangeurs(R)
    fig, axs = plt.subplots(1, len(HX), figsize=(4.3*len(HX), 3.8))
    for ax, (nom, (Q, Th, Tc)) in zip(axs, HX.items()):
        ax.plot(Q/1e3, Th - K, color=C_FINAL, label="fluide chaud")
        ax.plot(Q/1e3, Tc - K, color=C_BASE, label="fluide froid")
        ax.set_title(f"{nom}\npincement = {np.min(Th-Tc):.1f} K", fontsize=10)
        ax.set_xlabel("Q [kW]")
        ax.set_ylabel("T [°C]")
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(fichier, dpi=150)


def fig_bilans(R, fichier):
    """Bilans d'énergie et d'exergie côte à côte."""
    energie = {"Chaleur utile": Q_heat, "Électricité nette": R['P_E'],
               "Pertes mécaniques": R['W_exp'] - R['W_shaft'],
               "Alternateur": (1 - eta_elme)*R['W_shaft'], "Pompes à eau": w_water_pump}
    exergie = {"Exergie de la chaleur": R['E_Q'], "Électricité nette": R['P_E'], **R['D']}
    produits = ("Chaleur utile", "Électricité nette", "Exergie de la chaleur")
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, (nom, d, tot) in zip(axs, (("Énergie, Q_in", energie, R['Q_in']),
                                       ("Exergie, E_in", exergie, R['E_in']))):
        items = sorted(d.items(), key=lambda kv: kv[1])
        ax.barh([k for k, _ in items], [v/tot*100 for _, v in items],
                color=[C_BASE if k in produits else C_FINAL for k, _ in items])
        for i, (_, v) in enumerate(items):
            ax.text(v/tot*100 + 0.8, i, f"{v/tot*100:.1f} %", va='center', fontsize=8)
        ax.set_title(f"{nom} = {tot/1e3:.2f} kW")
        ax.set_xlabel("% de l'entrée")
    fig.suptitle("Point de base : produits (bleu) et pertes (orange)")
    fig.tight_layout()
    fig.savefig(fichier, dpi=150)


def fig_optimum_courbes(fluide, R_opt, fichier):
    """eta_ex en fonction de T_ev pour deux familles de cycles :
    surchauffe minimale (2 K) et surchauffe maximale (T4 = T_max).
    Les courbes s'arrêtent là où une contrainte est violée."""
    T_evs = np.arange(100, 136, 1) + K
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for lab, dt_de, c in (("surchauffe minimale (2 K)", lambda te: 2.0, C_BASE),
                          (f"T4 = T_max = {t_max-K:.0f} °C", lambda te: t_max - te, C_FINAL)):
        eta = []
        for te in T_evs:
            try:
                eta.append(simulate(fluide, te, max(dt_de(te), 1.0))['eta_ex']*100)
            except Exception:
                eta.append(np.nan)
        ax.plot(T_evs - K, eta, color=c, lw=2, label=lab)
    t_PR = PropsSI('T', 'P', PR_max*R_opt['p_cd'], 'Q', 1, fluide) - K
    ax.axvline(t_PR, color='0.3', ls='--', lw=1, label=f"limite PR = {PR_max}")
    ax.plot(R_opt['t_ev'] - K, R_opt['eta_ex']*100, 'o', color='0.15', ms=5)
    ax.annotate(f"optimum : T_ev = {R_opt['t_ev']-K:.1f} °C, surchauffe = {R_opt['dt_sh']:.1f} K",
                (R_opt['t_ev'] - K, R_opt['eta_ex']*100), xytext=(-20, -45),
                textcoords='offset points', ha='right', fontsize=8,
                arrowprops=dict(arrowstyle='-', color='0.4'))
    ax.set_xlabel("T_ev [°C]")
    ax.set_ylabel("eta_ex [%]")
    ax.set_title(f"{fluide} : l'optimum est à l'intersection des contraintes T4 et PR", fontsize=10)
    ax.legend(fontsize=8, loc='upper left')
    fig.tight_layout()
    fig.savefig(fichier, dpi=150)


def fig_Ts_comparaison(liste, fichier):
    """Base et conception finale sur un seul diagramme T-s."""
    f = liste[0][1]['fluide']
    T_dome = np.linspace(t_0 - 10, PropsSI('Tcrit', f) - 1, 120)
    fig, ax = plt.subplots(figsize=(7, 4.8))
    ax.plot([PropsSI('S', 'T', T, 'Q', 0, f)/1e3 for T in T_dome], T_dome - K, 'k', lw=0.8)
    ax.plot([PropsSI('S', 'T', T, 'Q', 1, f)/1e3 for T in T_dome], T_dome - K, 'k', lw=0.8)

    def isobare(P, ha, hb, n=40):
        hs = np.linspace(ha, hb, n)
        return ([PropsSI('S', 'P', P, 'H', h, f)/1e3 for h in hs],
                [PropsSI('T', 'P', P, 'H', h, f) - K for h in hs])

    for (nom, R), c in zip(liste, (C_BASE, C_FINAL)):
        S = R['S']
        for a, b, P in ((2, 4, R['p_ev']), (5, 1, R['p_cd'])):
            ax.plot(*isobare(P, S[a]['H'], S[b]['H']), color=c)
        for a, b in ((1, 2), (4, 5)):
            ax.plot([S[a]['S']/1e3, S[b]['S']/1e3], [S[a]['T'] - K, S[b]['T'] - K], color=c)
        ax.plot([], [], color=c, label=f"{nom} : T_ev = {R['t_ev']-K:.0f} °C, "
                f"T4 = {S[4]['T']-K:.0f} °C, P_E = {R['P_E']:.0f} W")
    ax.axhline(t_ev_in - K, color=C_VAP, ls='--', lw=1, label="vapeur 150 °C")
    ax.axhspan(t_cd_in - K, t_cd_out - K, color=C_EAU, alpha=0.15, label="eau 45-55 °C")
    ax.set_xlabel("s [kJ/kg/K]")
    ax.set_ylabel("T [°C]")
    ax.set_title(f"{f} : point de base et conception finale")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(fichier, dpi=150)


def fig_evap_comparaison(liste, fichier):
    """Évaporateur : le seul échangeur qui change vraiment entre base et final."""
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for (nom, R), c in zip(liste, (C_BASE, C_FINAL)):
        Q, Th, Tc = echangeurs(R)["Évaporateur + préchauffeur"]
        ax.plot(Q/1e3, Th - K, color=c, ls='--', lw=1)
        ax.plot(Q/1e3, Tc - K, color=c,
                label=f"{nom} : {R['D']['Évaporateur + préch.']:.0f} W d'exergie détruite")
    ax.set_xlabel("Q [kW]")
    ax.set_ylabel("T [°C]")
    ax.set_title("Évaporateur : vapeur (pointillés) et fluide ORC (traits pleins)", fontsize=10)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(fichier, dpi=150)


def fig_destructions_comparaison(liste, fichier):
    """Exergie détruite par composant : base contre conception finale."""
    noms = list(liste[0][1]['D'].keys())
    y = np.arange(len(noms))
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for k, ((nom, R), c) in enumerate(zip(liste, (C_BASE, C_FINAL))):
        ax.barh(y + (0.2 if k == 0 else -0.2), [R['D'][n] for n in noms], height=0.4,
                color=c, label=f"{nom} (eta_ex = {R['eta_ex']*100:.1f} %)")
    ax.set_yticks(y)
    ax.set_yticklabels(noms)
    ax.invert_yaxis()
    ax.set_xlabel("Exergie détruite ou perdue [W]")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(fichier, dpi=150)


# =============================================================================
# D. PROGRAMME PRINCIPAL
# =============================================================================
# --- 1. Vérification sur l'expérience de l'article ---------------------------
titre("1. VÉRIFICATION SUR L'EXPÉRIENCE DE L'ARTICLE (Table 3 et Fig. 4)")
for fl in ('R1233zd(E)', 'n-Pentane'):
    validation_article(fl)
print()
fig_validation_fig4("validation_fig4.png")

# --- 2. Point de base ---------------------------------------------------------
titre("2. POINT DE BASE (T_ev = 120 °C, surchauffe = 10 K)")
R0 = simulate(fluides[0], t_ev, dt_surchauffe)
afficher(R0)
afficher_dimensionnement(R0)
C0 = afficher_chp(R0)
fig_TQ(R0, "TQ_base.png")
fig_bilans(R0, "bilans_base.png")

# --- 3. Sensibilités ------------------------------------------------------------
titre("3. SENSIBILITÉS (une variable à la fois autour du point de base)")


def balayage(nom, valeurs):
    out = {k: [] for k in ("P_E", "eta_ex", "D_ev", "D_det")}
    for v in valeurs:
        try:
            R = simulate(fluides[0], v if nom == "t_ev" else t_ev, v if nom == "dt_sh" else dt_surchauffe)
            vals = (R["P_E"], R["eta_ex"]*100, R["D"]["Évaporateur + préch."], R["D"]["Détendeur (interne)"])
        except Exception:
            vals = (np.nan,)*4
        for k, x in zip(out, vals):
            out[k].append(x)
    return out


t_evs = np.arange(95, 131, 5) + K
dt_shs = np.arange(2, 16, 2)
sens = {"T_ev [°C]": (t_evs - K, balayage("t_ev", t_evs)),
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
    ax.legend(fontsize=8)
fig.suptitle(f"Sensibilités autour du point de base - {fluides[0]}")
fig.tight_layout()
fig.savefig("sensibilites.png", dpi=150)

# --- 4. Optimisation pour chaque fluide -------------------------------------------
resultats = {}
if FAIRE_OPTIM_FLUIDES:
    titre("4. OPTIMISATION POUR CHAQUE FLUIDE (max eta_ex)")
    for fl in fluides:
        R = optimum(fl)
        if R is None:
            print(f"{fl:12s} écarté : T_crit = {PropsSI('Tcrit', fl)-K:.0f} °C ou aucun point admissible")
        else:
            resultats[fl] = R
    print(f"\n {'Fluide':12s} {'T_ev':>6s} {'dT_sh':>6s} {'T4':>6s} {'PR':>5s} {'p_ev':>6s} "
          f"{'P_E':>6s} {'eta_el':>7s} {'eta_ex':>7s}")
    for fl, R in sorted(resultats.items(), key=lambda kv: -kv[1]["eta_ex"]):
        print(f" {fl:12s} {R['t_ev']-K:6.1f} {R['dt_sh']:6.1f} {R['S'][4]['T']-K:6.1f} {R['PR']:5.2f} "
              f"{R['p_ev']/1e5:6.1f} {R['P_E']:6.0f} {R['eta_el']*100:6.1f}% {R['eta_ex']*100:6.1f}%")
R_opt = resultats.get('R1233zd(E)') or optimum('R1233zd(E)')

# --- 5. Lecture de l'optimum ------------------------------------------------------
if FAIRE_COURBES_OPTIMUM:
    titre("5. LECTURE DE L'OPTIMUM (courbes eta_ex - T_ev)")
    fig_optimum_courbes('R1233zd(E)', R_opt, "optimum_courbes.png")
    print(f"Optimum R1233zd(E) : T_ev = {R_opt['t_ev']-K:.1f} °C, surchauffe = {R_opt['dt_sh']:.1f} K, "
          f"T4 = {R_opt['S'][4]['T']-K:.1f} °C (limite {t_max-K:.0f} °C), PR = {R_opt['PR']:.2f} "
          f"(limite {PR_max})")

# --- 6. Robustesse au choix de l'objectif -----------------------------------------
if FAIRE_ROBUSTESSE:
    titre("6. ROBUSTESSE AU CHOIX DE L'OBJECTIF (R1233zd(E))")
    for crit in ('eta_ex', 'P_E', 'PES'):
        R = optimum('R1233zd(E)', critere=crit)
        print(f"max {crit:6s} : T_ev = {R['t_ev']-K:5.1f} °C, surchauffe = {R['dt_sh']:4.1f} K, "
              f"P_E = {R['P_E']:.0f} W, eta_ex = {R['eta_ex']*100:.1f} %, "
              f"PES = {indicateurs_chp(R)['PES']*100:+.1f} %")

# --- 7. Scénarios d'hypothèses ------------------------------------------------------
if FAIRE_SCENARIOS:
    titre("7. SCÉNARIOS D'HYPOTHÈSES (R1233zd(E), optimum recalculé)")

    def ligne(lab, R):
        if R is None:
            print(f"{lab:42s} : aucun point admissible")
        else:
            print(f"{lab:42s} : T_ev = {R['t_ev']-K:5.1f} °C, surch. = {R['dt_sh']:4.1f} K, PR = {R['PR']:.2f}, "
                  f"P_E = {R['P_E']:5.0f} W, eta_ex = {R['eta_ex']*100:.1f} %, "
                  f"D_evap = {R['D']['Évaporateur + préch.']:.0f} W")

    ligne("Référence", R_opt)
    for tm in (140, 145):
        t_max = tm + K
        ligne(f"T_max = {tm} °C (au lieu de 135)", optimum('R1233zd(E)'))
    t_max = 135 + K
    for val in (7, 5):
        t_pinch_ev = val
        ligne(f"Pincement évaporateur = {val} K", optimum('R1233zd(E)'))
    t_pinch_ev = 10
    for pr, es in ((6.0, 0.70), (6.0, 0.65)):
        PR_max, eta_s_hautPR = pr, es
        ligne(f"PR max = {pr}, eta_s = {es} si PR > 4.85", optimum('R1233zd(E)'))
    PR_max, eta_s_hautPR = 4.85, None
    avec_regenerateur = False
    ligne("Sans régénérateur", optimum('R1233zd(E)'))
    avec_regenerateur = True
    print(f"Alternateur 0,80 -> 0,90 (calcul direct) : +{0.1*R_opt['W_shaft']:.0f} W")

# --- 8. Compromis performance / taille ----------------------------------------------
if FAIRE_COMPROMIS_UA:
    titre("8. COMPROMIS PERFORMANCE / TAILLE DES ÉCHANGEURS (point de base)")
    pinchs = [3, 5, 7, 10, 15]
    UA_tot, etas_ex = [], []
    for p in pinchs:
        t_pinch_cd = t_pinch_rec = t_pinch_ev = p
        R = simulate(fluides[0], t_ev, dt_surchauffe)
        UA_tot.append(sum(UA_from_TQ(*prof) for prof in echangeurs(R, N=50).values()))
        etas_ex.append(R['eta_ex']*100)
        print(f"pincement = {p:2d} K : UA total = {UA_tot[-1]:6.0f} W/K, eta_ex = {etas_ex[-1]:.1f} %")
    t_pinch_cd, t_pinch_rec, t_pinch_ev = 5, 5, 10
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(np.array(UA_tot)/1e3, etas_ex, "o-", color=C_BASE)
    for p, x, y in zip(pinchs, UA_tot, etas_ex):
        ax.annotate(f"{p} K", (x/1e3, y), textcoords="offset points", xytext=(6, -12), fontsize=8)
    ax.set_xlabel("UA total des échangeurs [kW/K]")
    ax.set_ylabel("eta_ex [%]")
    ax.set_title("Performance contre taille des échangeurs (étiquette : pincement)", fontsize=10)
    fig.tight_layout()
    fig.savefig("compromis_UA.png", dpi=150)

# --- 9. Conception finale -------------------------------------------------------------
# R1233zd(E) (ininflammable, GWP très faible), régénérateur, détendeur de l'article
# (PR <= 4.85, T4 <= 135 °C) et pincement de 5 K à l'évaporateur (bon échange côté
# vapeur qui condense : peu de surface en plus).
titre("9. CONCEPTION FINALE")
t_pinch_ev = 5
R_final = optimum('R1233zd(E)', maxiter=40)
if R_final is None:
    raise RuntimeError("Aucun point admissible pour la conception finale")
afficher(R_final)
UA_final = afficher_dimensionnement(R_final)
C_final = afficher_chp(R_final)
t_pinch_ev = 10
comparaison = [("Base", R0), ("Final", R_final)]
fig_Ts_comparaison(comparaison, "Ts_comparaison.png")
fig_evap_comparaison(comparaison, "evap_comparaison.png")
fig_destructions_comparaison(comparaison, "destructions_comparaison.png")

# --- 9b. Étude finale : un meilleur alternateur ------------------------------------
# Même cycle que la conception finale (mêmes états 1 à 6), on change seulement eta_elme.
# Puis on ré-optimise avec eta_elme = 0,90 pour vérifier que l'optimum ne bouge pas.
titre("9b. ÉTUDE FINALE : MEILLEUR ALTERNATEUR (cycle final inchangé)")
t_pinch_ev = 5
eta_elme_ref = eta_elme
for val in (0.80, 0.85, 0.90, 0.95):
    eta_elme = val
    R = simulate('R1233zd(E)', R_final['t_ev'], R_final['dt_sh'])
    C = indicateurs_chp(R)
    print(f"eta_elme = {val:.2f} : P_E = {R['P_E']:5.0f} W ({R['P_E'] - R_final['P_E']:+4.0f} W), "
          f"eta_el = {R['eta_el']*100:.1f} %, eta_ex = {R['eta_ex']*100:.1f} %, "
          f"D_alternateur = {R['D']['Alternateur']:.0f} W, PES = {C['PES']*100:+.1f} %, "
          f"{C['kWh_an']:.0f} kWh/an")
eta_elme = 0.90
R_alt = optimum('R1233zd(E)', maxiter=25)
print(f"Optimum ré-optimisé avec eta_elme = 0,90 : T_ev = {R_alt['t_ev']-K:.1f} °C, "
      f"surch. = {R_alt['dt_sh']:.1f} K, P_E = {R_alt['P_E']:.0f} W "
      f"(cycle final : T_ev = {R_final['t_ev']-K:.1f} °C, surch. = {R_final['dt_sh']:.1f} K)")
eta_elme = eta_elme_ref
t_pinch_ev = 10

# --- 10. Résumé -----------------------------------------------------------------------
titre("10. RÉSUMÉ")
for nom, R, C in (("Point de base", R0, C0), ("Conception finale", R_final, C_final)):
    D3 = sorted(R['D'].items(), key=lambda kv: -kv[1])[:3]
    print(f"{nom:18s}: T_ev = {R['t_ev']-K:.1f} °C, surch. = {R['dt_sh']:.1f} K, "
          f"T4 = {R['S'][4]['T']-K:.1f} °C, T_cd = {R['t_cd']-K:.1f} °C, PR = {R['PR']:.2f}")
    print(f"{'':18s}  P_E = {R['P_E']:.0f} W, eta_el = {R['eta_el']*100:.1f} %, "
          f"eta_ex = {R['eta_ex']*100:.1f} %, PES = {C['PES']*100:+.1f} %, phi = {C['phi']:.1f}, "
          f"{C['kWh_an']:.0f} kWh/an")
    print(f"{'':18s}  pertes principales : " + ", ".join(f"{k} {v:.0f} W" for k, v in D3))
print(f"Gain final / base : {R_final['P_E'] - R0['P_E']:+.0f} W "
      f"({(R_final['P_E']/R0['P_E'] - 1)*100:+.0f} %), UA total final = {sum(UA_final.values()):.0f} W/K")

plt.show()

# QUESTIONS POUR LES ASSISTANTS
# 1 - Peut-on choisir un meilleur alternateur pour avoir un PES positif ?
# 2 - Est-ce qu'un rendement exergétique d'environ 50-60% c'est good ?
# 3 - Peut-on améliorer le système en lui-même, hors thermodynamique ? (exemple : taille des tuyaux, changer de composants, ...)