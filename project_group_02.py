# Projet Cycles thermiques - Groupe 02 (B. Matthieu, D. Loïc)
# Micro-cogénération domestique par ORC régénératif

# États du cycle :
#   1  sortie condenseur (liquide saturé, p_cd)
#   2  sortie pompe (liquide, p_ev)
#   2' sortie préchauffeur, uniquement dans l'ordre du schéma (sinon 2' = 2)
#   3  sortie régénérateur côté liquide
#   3' liquide saturé à p_ev (début de l'évaporation)
#   4  entrée détendeur (vapeur surchauffée)
#   5  sortie détendeur
#   6  sortie régénérateur côté vapeur / entrée condenseur

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from scipy.optimize import differential_evolution, brentq
from CoolProp.CoolProp import PropsSI

# Parties longues : mettre à False pendant les essais
FAIRE_FLUIDES = True
FAIRE_ROBUSTESSE = True
FAIRE_SCENARIOS = True
FAIRE_COMPROMIS_UA = True

plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.3})
K = 273.15
BLEU, ORANGE, VERT, OCRE = "#2B6CB0", "#C4501F", "#2F855A", "#B7791F"
DORE = "#D4A017"


# ---------------------------------------------------------------------------
# Données et hypothèses
# ---------------------------------------------------------------------------
t_0 = 15 + K            # état de référence
fluides = ['R1233zd(E)', 'n-Pentane', 'R1234ze(E)', 'R1234yf', 'R1234ze(Z)', 'R32', 'R134a',
           'R152a', 'R290', 'R600a', 'R600', 'R717', 'R744']

# Cas d'étude (énoncé)
Q_heat = 14e3           # [W] chaleur aux radiateurs
t_w_in = 45 + K         # eau de chauffage, entrée condenseur (retour)
t_w_out = 55 + K        # eau de chauffage, sortie condenseur (départ)
t_vap = 150 + K         # vapeur saturée à l'entrée de l'évaporateur

# Machines (article, Tables 4 et 5)
eta_s = 0.734           # détendeur scroll, isentropique (mesuré pour 3,65 <= PR <= 4,85)
eta_mec = 0.87          # détendeur scroll, mécanique
eta_fluide = {'R1233zd(E)': (0.734, 0.87), 'n-Pentane': (0.722, 0.836)}
eta_pump = 0.85         # pompe : eta_pump = v dp / dh
eta_elme = 0.80         # alternateur (hypothèse : non donné dans l'article)
W_pompes_eau = 45       # [W]

# Échangeurs
pinch_cd = 5            # [K] condenseur
pinch_rec = 5           # [K] régénérateur
pinch_ev = 10           # [K] évaporateur et préchauffeur
avec_regenerateur = True
ordre_schema = True     # True : cycle de base (préchauffeur avant le régénérateur)
                        # False : régénérateur avant le préchauffeur (optimisation 2)

# Contraintes
t_max = 135 + K         # T4 max (domaine testé dans l'article)
PR_max = 4.85           # rapport de pression max (domaine où eta_s est mesuré)
eta_s_hautPR = None     # eta_s si PR > 4,85 (None : pas de dégradation)
p_ev_max = 25e5         # [Pa]
p_cd_min = 1e5          # [Pa] pas d'entrée d'air
frac_pcrit = 0.9        # p_ev <= 0,9 p_crit

# Cogénération (cours)
eta_gen = 0.89          # chaudière, déduit de l'article : (1,34 + 14,36) / 17,6
eta_E_ref, eta_Q_ref = 0.55, 0.90
heures_an = 2000        # [h/an] hypothèse

# Dimensionnement (hypothèses)
U_hx = 2000             # [W/m2/K] échangeur à plaques
n_rpm = 3218            # [tr/min] article
r_v_scroll = 3.85       # rapport volumique du scroll (article)
V_sw_scroll = 65e-6     # [m3] (article)
u_vapeur, L_tuyau = 15, 2
mu_vapeur = 1.2e-5      # [Pa s] si CoolProp n'a pas la viscosité

# Point de départ
t_ev0 = 120 + K
dt_sh0 = 10

# Eau de chauffage et vapeur (ne dépendent pas du cycle)
p_w = 2e5
p_vap = PropsSI('P', 'T', t_vap, 'Q', 1, 'Water')
hw_in, hw_out = PropsSI('H', 'P', p_w, 'T', t_w_in, 'Water'), PropsSI('H', 'P', p_w, 'T', t_w_out, 'Water')
sw_in, sw_out = PropsSI('S', 'P', p_w, 'T', t_w_in, 'Water'), PropsSI('S', 'P', p_w, 'T', t_w_out, 'Water')
m_w = Q_heat / (hw_out - hw_in)


# ---------------------------------------------------------------------------
# Fonctions de base
# ---------------------------------------------------------------------------
def ex(h, s):
    """Exergie spécifique (h0 et s0 s'annulent dans les différences)."""
    return h - t_0 * s


def etat(fluide, n1, v1, n2, v2):
    return {k: PropsSI(k, n1, v1, n2, v2, fluide) for k in ('T', 'P', 'H', 'S')}


def vap(h):
    """Température et entropie de la vapeur de chauffe à l'enthalpie h."""
    return PropsSI('T', 'P', p_vap, 'H', h, 'Water'), PropsSI('S', 'P', p_vap, 'H', h, 'Water')


def profil_TQ(chaud, froid, N=30):
    """Profils T-Q d'un échangeur à contre-courant.
    chaud, froid = (fluide, p, h_entrée, h_sortie, débit)."""
    fc, pc, hc_in, hc_out, mc = chaud
    ff, pf, hf_in, hf_out, mf = froid
    Q = np.linspace(0, mc * (hc_in - hc_out), N)
    Tc = np.array([PropsSI('T', 'P', pc, 'H', hc_out + q / mc, fc) for q in Q])
    Tf = np.array([PropsSI('T', 'P', pf, 'H', hf_in + q / mf, ff) for q in Q])
    return Q, Tc, Tf


def UA(Q, Tc, Tf):
    """UA par tranches (DTLM sur chaque tranche)."""
    dT = Tc - Tf
    a, b = dT[:-1], dT[1:]
    with np.errstate(divide='ignore', invalid='ignore'):
        dtlm = np.where(abs(a - b) < 1e-6, a, (a - b) / np.log(a / b))
    return np.sum(np.diff(Q) / dtlm)


def regenerateur(fluide, h5, h_froid, t_froid, p_ev, p_cd):
    """Chaleur récupérée par kg : pincement au bout froid (T6 = T_froid + pinch),
    sinon on cherche le pincement à l'intérieur."""
    if not avec_regenerateur:
        return 0
    q = h5 - PropsSI('H', 'P', p_cd, 'T', t_froid + pinch_rec, fluide)
    if q <= 0:
        return 0

    def ecart_min(q):
        _, Tc, Tf = profil_TQ((fluide, p_cd, h5, h5 - q, 1), (fluide, p_ev, h_froid, h_froid + q, 1), 20)
        return min(Tc - Tf)

    if ecart_min(q) >= pinch_rec - 0.01:
        return q
    return brentq(lambda x: ecart_min(x) - pinch_rec, 0, q)


# ---------------------------------------------------------------------------
# Le cycle
# ---------------------------------------------------------------------------
def cycle(fluide, t_ev, dt_sh, t_cd, q_ph=0):
    """États du cycle pour un T_cd donné. q_ph : chaleur du préchauffeur placé
    avant le régénérateur (ordre du schéma), 0 dans notre ordre."""
    p_ev = PropsSI('P', 'T', t_ev, 'Q', 1, fluide)
    p_cd = PropsSI('P', 'T', t_cd, 'Q', 0, fluide)
    es = etas(fluide)[0]
    if eta_s_hautPR is not None and p_ev / p_cd > 4.85:
        es = eta_s_hautPR

    S = {}
    S[1] = etat(fluide, 'P', p_cd, 'Q', 0)
    v1 = 1 / PropsSI('D', 'P', p_cd, 'Q', 0, fluide)
    S[2] = etat(fluide, 'P', p_ev, 'H', S[1]['H'] + v1 * (p_ev - p_cd) / eta_pump)
    S["2'"] = etat(fluide, 'P', p_ev, 'H', S[2]['H'] + q_ph) if q_ph > 0 else dict(S[2])
    S[4] = etat(fluide, 'P', p_ev, 'T', t_ev + dt_sh)
    h5s = PropsSI('H', 'P', p_cd, 'S', S[4]['S'], fluide)
    S[5] = etat(fluide, 'P', p_cd, 'H', S[4]['H'] - es * (S[4]['H'] - h5s))
    q_rec = regenerateur(fluide, S[5]['H'], S["2'"]['H'], S["2'"]['T'], p_ev, p_cd)
    S[6] = etat(fluide, 'P', p_cd, 'H', S[5]['H'] - q_rec)
    S[3] = etat(fluide, 'P', p_ev, 'H', S["2'"]['H'] + q_rec)
    S["3'"] = etat(fluide, 'P', p_ev, 'Q', 0)
    return S


def etas(fluide):
    """(eta_s, eta_mec) du détendeur."""
    return eta_fluide.get(fluide, (eta_s, eta_mec))


def pincement_condenseur(fluide, t_ev, dt_sh, q_ph=0):
    """T_cd telle que le pincement au point de rosée vaille pinch_cd.
    On suppose T_cd, on calcule le cycle, on corrige T_cd, jusqu'à convergence."""
    t_cd = 60 + K
    for _ in range(30):
        S = cycle(fluide, t_ev, dt_sh, t_cd, q_ph)
        h_rosee = PropsSI('H', 'P', S[1]['P'], 'Q', 1, fluide)
        f = (h_rosee - S[1]['H']) / (S[6]['H'] - S[1]['H'])     # part de chaleur cédée en condensant
        t_w_rosee = t_w_in + f * (t_w_out - t_w_in)              # eau face au point de rosée
        t_cd_new = t_w_rosee + pinch_cd
        if abs(t_cd_new - t_cd) < 1e-3:
            return t_cd_new, S
        t_cd = t_cd_new
    raise RuntimeError("pas de convergence au condenseur")


def pincement_evaporateur(S, m):
    """Débit de vapeur : pincement au point de bulle (3') ou au bout froid (3),
    on garde le plus contraignant. La vapeur entre saturée à 150 °C."""
    h_in = PropsSI('H', 'P', p_vap, 'Q', 1, 'Water')
    Q_evap = m * (S[4]['H'] - S["3'"]['H'])           # 3' -> 4
    Q_tot = m * (S[4]['H'] - S[3]['H'])               # 3 -> 4
    m_a = Q_evap / (h_in - PropsSI('H', 'P', p_vap, 'T', S["3'"]['T'] + pinch_ev, 'Water'))
    m_b = Q_tot / (h_in - PropsSI('H', 'P', p_vap, 'T', S[3]['T'] + pinch_ev, 'Water'))
    m_st = max(m_a, m_b)
    EV = dict(m_st=m_st, h_in=h_in, h_mid=h_in - Q_evap / m_st, h_out=h_in - Q_tot / m_st,
              Q_in=Q_tot, pincement="point de bulle" if m_a >= m_b else "bout froid")
    EV['h_out_ev'] = EV['h_out']                      # sortie de vapeur de l'évaporateur
    return EV


def chaleur_prechauffeur_schema(fluide, S, m, EV):
    """Ordre du schéma : le condensat sortant de l'évaporateur réchauffe le liquide 2 -> 2'.
    On le refroidit jusqu'à T2 + pinch_ev (pincement au bout froid)."""
    t_out_ev = vap(EV['h_out'])[0]
    Q_max = EV['m_st'] * (EV['h_out'] - PropsSI('H', 'P', p_vap, 'T', S[2]['T'] + pinch_ev, 'Water'))
    h_max = PropsSI('H', 'P', S[2]['P'], 'T', t_out_ev - pinch_ev, fluide)   # bout chaud
    return max(0, min(Q_max / m, h_max - S[2]['H']))


def simulate(fluide, t_ev, dt_sh):
    """Un point de fonctionnement complet : états, débits, puissances, exergie.
    Lève ValueError si une contrainte est violée."""
    p_ev = PropsSI('P', 'T', t_ev, 'Q', 1, fluide)
    if t_ev + dt_sh > t_vap - pinch_ev:
        raise ValueError("T4 trop haute pour la vapeur à 150 °C")
    if t_ev + dt_sh > t_max:
        raise ValueError("T4 > T_max")
    if p_ev > frac_pcrit * PropsSI('Pcrit', fluide) or p_ev > p_ev_max:
        raise ValueError("p_ev trop haute")

    # Condenseur puis évaporateur (dans l'ordre du schéma, on itère sur le préchauffeur)
    q_ph = 0
    for _ in range(30):
        t_cd, S = pincement_condenseur(fluide, t_ev, dt_sh, q_ph)
        m = Q_heat / (S[6]['H'] - S[1]['H'])          # débit imposé par les 14 kW
        EV = pincement_evaporateur(S, m)
        if not ordre_schema:
            break
        q_new = chaleur_prechauffeur_schema(fluide, S, m, EV)
        if abs(q_new - q_ph) < 10:
            break
        q_ph = q_new
    if ordre_schema:                                  # la vapeur traverse ensuite le préchauffeur
        EV['h_out'] = EV['h_out_ev'] - m * q_ph / EV['m_st']
        EV['Q_in'] += m * q_ph
    EV['t_mid'], EV['t_out'] = vap(EV['h_mid'])[0], vap(EV['h_out'])[0]
    EV['x_mid'] = PropsSI('Q', 'P', p_vap, 'H', EV['h_mid'], 'Water')

    p_cd = S[1]['P']
    if p_cd < p_cd_min:
        raise ValueError("p_cd < 1 bar")
    if p_ev / p_cd > PR_max:
        raise ValueError("PR trop élevé")
    if S[5]['H'] < PropsSI('H', 'P', p_cd, 'Q', 1, fluide):
        raise ValueError("détente humide")

    # Puissances
    em = etas(fluide)[1]
    W_exp = m * (S[4]['H'] - S[5]['H'])
    W_shaft = em * W_exp
    W_pump = m * (S[2]['H'] - S[1]['H'])
    P_E = eta_elme * W_shaft - W_pump - W_pompes_eau
    W_mcy = W_exp - W_pump

    # Exergie
    e = {i: ex(S[i]['H'], S[i]['S']) for i in (1, 2, "2'", 3, "3'", 4, 5, 6)}
    e_vap = {k: ex(EV[k], vap(EV[k])[1]) for k in ('h_in', 'h_mid', 'h_out_ev', 'h_out')}
    E_in = EV['m_st'] * (e_vap['h_in'] - e_vap['h_out'])
    E_Q = m_w * (ex(hw_out, sw_out) - ex(hw_in, sw_in))
    D = {"Évaporateur + préchauffeur": E_in - m * (e[4] - e[3]) - m * (e["2'"] - e[2]),
         "Détendeur (interne)": m * t_0 * (S[5]['S'] - S[4]['S']),
         "Condenseur": m * (e[6] - e[1]) - E_Q,
         "Alternateur": (1 - eta_elme) * W_shaft,
         "Pertes mécaniques": (1 - em) * W_exp,
         "Pompes à eau": W_pompes_eau,
         "Régénérateur": m * ((e[5] - e[6]) - (e[3] - e["2'"])),
         "Pompe ORC": m * t_0 * (S[2]['S'] - S[1]['S'])}

    # Détail préchauffeur / évaporateur
    if ordre_schema:   # préchauffeur 2 -> 2', évaporateur 3 -> 4
        D_prech = EV['m_st'] * (e_vap['h_out_ev'] - e_vap['h_out']) - m * (e["2'"] - e[2])
    else:              # préchauffeur 3 -> 3', évaporateur 3' -> 4
        D_prech = EV['m_st'] * (e_vap['h_mid'] - e_vap['h_out']) - m * (e["3'"] - e[3])
    detail = dict(D_prech=D_prech, D_evap=D["Évaporateur + préchauffeur"] - D_prech, q_ph=q_ph)

    return dict(fluide=fluide, t_ev=t_ev, dt_sh=dt_sh, t_cd=t_cd, p_ev=p_ev, p_cd=p_cd, PR=p_ev / p_cd,
                S=S, m=m, EV=EV, W_exp=W_exp, W_shaft=W_shaft, W_pump=W_pump, W_mcy=W_mcy, P_E=P_E,
                Q_in=EV['Q_in'], E_in=E_in, E_Q=E_Q, D=D, detail=detail, schema=ordre_schema,
                eta_cyclen=W_mcy / EV['Q_in'], eta_el=P_E / EV['Q_in'], eta_ex=(P_E + E_Q) / E_in,
                residu=E_in - P_E - E_Q - sum(D.values()))


def indicateurs_chp(R, eg=None):
    """Critères de cogénération du cours, pour une chaudière de rendement eg."""
    eg = eta_gen if eg is None else eg
    fuel = R['Q_in'] / eg
    aE, aQ = R['P_E'] / fuel, Q_heat / fuel
    return dict(phi=Q_heat / R['P_E'], eta_overen=aE + aQ, PES=1 - 1 / (aE / eta_E_ref + aQ / eta_Q_ref),
                kWh_an=R['P_E'] * heures_an / 1e3)


def objectif(x, fluide, critere):
    try:
        R = simulate(fluide, x[0], x[1])
    except Exception:
        return 10                                     # point non admissible
    if critere == 'P_E':
        return -R['P_E'] / 1e3
    if critere == 'PES':
        return -indicateurs_chp(R)['PES']
    return -R['eta_ex']


def optimum(fluide, critere='eta_ex', maxiter=25):
    """Meilleur couple (T_ev, surchauffe) ; None si aucun point admissible."""
    t_haut = min(t_vap - pinch_ev, t_max, PropsSI('Tcrit', fluide) - 5) - 1
    if t_haut < 70 + K:
        return None
    res = differential_evolution(objectif, [(70 + K, t_haut), (1, 25)], args=(fluide, critere),
                                 seed=0, maxiter=maxiter, popsize=10, polish=False)
    return simulate(fluide, *res.x) if res.fun < 9 else None


def echangeurs(R, N=60):
    """Profils T-Q de chaque échangeur."""
    S, EV, m, f = R['S'], R['EV'], R['m'], R['fluide']
    vapeur = ('Water', p_vap)
    if R['schema']:
        HX = {"Évaporateur": profil_TQ((*vapeur, EV['h_in'], EV['h_out_ev'], EV['m_st']),
                                       (f, R['p_ev'], S[3]['H'], S[4]['H'], m), N),
              "Préchauffeur": profil_TQ((*vapeur, EV['h_out_ev'], EV['h_out'], EV['m_st']),
                                        (f, R['p_ev'], S[2]['H'], S["2'"]['H'], m), N)}
    else:
        HX = {"Évaporateur + préchauffeur": profil_TQ((*vapeur, EV['h_in'], EV['h_out'], EV['m_st']),
                                                      (f, R['p_ev'], S[3]['H'], S[4]['H'], m), N)}
    HX["Condenseur"] = profil_TQ((f, R['p_cd'], S[6]['H'], S[1]['H'], m), ('Water', p_w, hw_in, hw_out, m_w), N)
    if S[5]['H'] - S[6]['H'] > 1:
        HX["Régénérateur"] = profil_TQ((f, R['p_cd'], S[5]['H'], S[6]['H'], m),
                                       (f, R['p_ev'], S["2'"]['H'], S[3]['H'], m), N)
    return HX


def tuyau(fluide, P, h, m):
    """Conduite vapeur basse pression : diamètre, perte de charge, perte d'exergie."""
    rho = PropsSI('D', 'P', P, 'H', h, fluide)
    T = PropsSI('T', 'P', P, 'H', h, fluide)
    try:
        mu = PropsSI('V', 'P', P, 'H', h, fluide)
    except ValueError:
        mu = mu_vapeur
    D = np.sqrt(4 * m / (np.pi * rho * u_vapeur))
    Re = rho * u_vapeur * D / mu
    f = (-1.8 * np.log10((1.5e-6 / D / 3.7) ** 1.11 + 6.9 / Re)) ** -2   # Haaland
    dp = f * (L_tuyau / D) * rho * u_vapeur ** 2 / 2
    return D, dp, m * t_0 * dp / (rho * T)


# ---------------------------------------------------------------------------
# Affichages
# ---------------------------------------------------------------------------
def afficher(R):
    S, EV, d = R['S'], R['EV'], R['detail']
    print(f"{R['fluide']} | T_ev = {R['t_ev']-K:.1f} °C, p_ev = {R['p_ev']/1e5:.2f} bar | "
          f"surchauffe = {R['dt_sh']:.1f} K | T_cd = {R['t_cd']-K:.1f} °C, p_cd = {R['p_cd']/1e5:.2f} bar | "
          f"PR = {R['PR']:.2f}")
    print(f"Débits : ORC {R['m']:.4f} kg/s, vapeur {EV['m_st']*3600:.1f} kg/h | vapeur face à 3' : "
          f"{EV['t_mid']-K:.1f} °C (titre {EV['x_mid']:.2f}), sortie {EV['t_out']-K:.1f} °C "
          f"(pincement au {EV['pincement']})")
    print("  état   T [°C]  P [bar]  h [kJ/kg]  s [kJ/kg/K]")
    etats = [1, 2, "2'", 3, "3'", 4, 5, 6] if R['schema'] else [1, 2, 3, "3'", 4, 5, 6]
    for i in etats:
        print(f"  {str(i):4s} {S[i]['T']-K:7.1f} {S[i]['P']/1e5:8.2f} {S[i]['H']/1e3:10.2f} {S[i]['S']/1e3:11.4f}")
    print(f"Q_in = {R['Q_in']/1e3:.2f} kW | W_mcy = {R['W_mcy']:.0f} W | P_E = {R['P_E']:.0f} W | "
          f"eta_cyclen = {R['eta_cyclen']*100:.1f} % | eta_el = {R['eta_el']*100:.1f} %")
    print(f"E_in = {R['E_in']:.0f} W | E_Q = {R['E_Q']:.0f} W | eta_ex = {R['eta_ex']*100:.1f} % "
          f"(résidu du bilan {R['residu']:.1e} W)")
    print("Exergie détruite ou perdue :")
    for k, v in sorted(R['D'].items(), key=lambda kv: -kv[1]):
        print(f"  {k:28s} {v:5.0f} W  ({v/R['E_in']*100:4.1f} %)")
    print(f"  dont préchauffeur {d['D_prech']:.0f} W et évaporateur {d['D_evap']:.0f} W")


def afficher_taille(R):
    UA_hx = {nom: UA(*p) for nom, p in echangeurs(R).items()}
    for nom, ua in UA_hx.items():
        print(f"  {nom:28s} UA = {ua:5.0f} W/K  (A = {ua/U_hx:.2f} m2 si U = {U_hx})")
    print(f"  {'Total':28s} UA = {sum(UA_hx.values()):5.0f} W/K")
    S, m, f = R['S'], R['m'], R['fluide']
    v4 = 1 / PropsSI('D', 'P', S[4]['P'], 'H', S[4]['H'], f)
    v5 = 1 / PropsSI('D', 'P', S[5]['P'], 'H', S[5]['H'], f)
    V_sw = m * v4 / (n_rpm / 60) * r_v_scroll
    print(f"  Détendeur : v5/v4 = {v5/v4:.2f} (scroll : {r_v_scroll}), volume balayé requis "
          f"{V_sw*1e6:.0f} cm3 (article : {V_sw_scroll*1e6:.0f} cm3)")
    D, dp, Ed = tuyau(f, S[5]['P'], S[5]['H'], m)
    print(f"  Conduite vapeur BP : D = {D*1e3:.0f} mm, dp = {dp/1e3:.2f} kPa, perte d'exergie = {Ed:.1f} W")
    return UA_hx


def afficher_chp(R):
    C = indicateurs_chp(R)
    print(f"  {C['kWh_an']:.0f} kWh/an | phi = {C['phi']:.1f} | eta_overen = {C['eta_overen']*100:.1f} % | "
          f"PES = {C['PES']*100:+.1f} %")
    print("  PES selon la chaudière : " + ", ".join(
        f"{eg:.2f} -> {indicateurs_chp(R, eg)['PES']*100:+.1f} %" for eg in (0.85, 0.89, 0.92, 0.95)))
    return C


def validation_article(fluide):
    """Point nominal de la Table 3. La « heat input » de l'article est le gaz de la chaudière
    (compteur de gaz, Table 2) ; la chaleur reçue par l'ORC vaut W_shaft + Q_th."""
    d = {'R1233zd(E)': dict(P4=1.05e6, T4=135, P5=0.29e6, m=0.069, Q_gaz=17.6e3,
                            T5=102, W_shaft=1.34, P_E=0.98, Q_cd=14.36, eta_cycs=12.6),
         'n-Pentane': dict(P4=1.02e6, T4=136, P5=0.30e6, m=0.035, Q_gaz=17.8e3,
                           T5=104, W_shaft=1.31, P_E=0.95, Q_cd=14.44, eta_cycs=13.2)}[fluide]
    es, em = etas(fluide)
    m = d['m']
    Q_orc = (d['W_shaft'] + d['Q_cd']) * 1e3
    S4 = etat(fluide, 'P', d['P4'], 'T', d['T4'] + K)
    h5s = PropsSI('H', 'P', d['P5'], 'S', S4['S'], fluide)
    h5 = S4['H'] - es * (S4['H'] - h5s)
    h5_mes = PropsSI('H', 'P', d['P5'], 'T', d['T5'] + K, fluide)
    h1 = PropsSI('H', 'P', d['P5'], 'Q', 0, fluide)
    v1 = 1 / PropsSI('D', 'P', d['P5'], 'Q', 0, fluide)
    h2 = h1 + v1 * (d['P4'] - d['P5']) / eta_pump
    h3 = S4['H'] - Q_orc / m
    h6 = h5 - (h3 - h2)
    W_shaft = em * m * (S4['H'] - h5)
    P_E = eta_elme * W_shaft - m * (h2 - h1) - W_pompes_eau
    lignes = [("T5 [°C]", PropsSI('T', 'P', d['P5'], 'H', h5, fluide) - K, d['T5']),
              ("eta_cyc,s [%]", (S4['H'] - h5s) / (S4['H'] - h3) * 100, d['eta_cycs']),
              ("Chaleur au condenseur [kW]", m * (h6 - h1) / 1e3, d['Q_cd']),
              ("Puissance à l'arbre [kW]", W_shaft / 1e3, d['W_shaft']),
              ("  avec T5 mesurée [kW]", em * m * (S4['H'] - h5_mes) / 1e3, d['W_shaft']),
              ("Électricité nette [kW]", P_E / 1e3, d['P_E'])]
    print(f"\n{fluide} : chaleur reçue par l'ORC = {Q_orc/1e3:.2f} kW, chaudière = {Q_orc/d['Q_gaz']*100:.1f} %")
    print(f"  {'':28s} {'modèle':>7s} {'article':>8s} {'écart':>7s}")
    for nom, mod, art in lignes:
        print(f"  {nom:28s} {mod:7.2f} {art:8.2f} {(mod-art)/art*100:+6.1f} %")


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def fig_validation_fig4(fichier, p5=0.29e6):
    """Fig. 4 de l'article : eta_cyc en fonction de T4 pour deux PR."""
    lus = {'R1233zd(E)': {3.65: (6.6, 10.3), 4.85: (9.0, 13.6)},     # lus sur la Fig. 4
           'n-Pentane': {3.65: (6.2, 10.3), 4.85: (8.4, 13.8)}}
    T4s = np.arange(125, 166, 5) + K
    fig, axs = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, fluide in zip(axs, lus):
        em = etas(fluide)[1]
        t_sat5 = PropsSI('T', 'P', p5, 'Q', 0, fluide)
        for PR, c in ((3.65, BLEU), (4.85, ORANGE)):
            t_sat4 = PropsSI('T', 'P', PR * p5, 'Q', 1, fluide)
            eta = []
            for T4 in T4s:
                if T4 < t_sat4 + 1:
                    eta.append(np.nan)
                    continue
                S = cycle(fluide, t_sat4, T4 - t_sat4, t_sat5)
                eta.append(em * (S[4]['H'] - S[5]['H']) / (S[4]['H'] - S[3]['H']) * 100)
            print(f"  Fig. 4, {fluide}, PR = {PR} : modèle {np.nanmin(eta):.1f} -> {np.nanmax(eta):.1f} %, "
                  f"article {lus[fluide][PR][0]} -> {lus[fluide][PR][1]} %")
            ax.plot(T4s - K, eta, color=c, label=f"modèle, PR = {PR}")
            ax.plot([125, 165], lus[fluide][PR], 'o', color=c, mfc='white', label=f"article, PR = {PR}")
        ax.set_title(fluide)
        ax.set_xlabel("T4 [°C]")
    axs[0].set_ylabel("eta_cyc [%]")
    axs[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(fichier, dpi=150)


def fig_TQ(R, fichier, titre):
    HX = echangeurs(R)
    fig, axs = plt.subplots(1, len(HX), figsize=(4 * len(HX), 3.6))
    for ax, (nom, (Q, Tc, Tf)) in zip(axs, HX.items()):
        ax.plot(Q / 1e3, Tc - K, color=ORANGE, label="chaud")
        ax.plot(Q / 1e3, Tf - K, color=BLEU, label="froid")
        ax.set_title(f"{nom}\npincement = {min(Tc - Tf):.1f} K", fontsize=9)
        ax.set_xlabel("Q [kW]")
    axs[0].set_ylabel("T [°C]")
    axs[0].legend(fontsize=8)
    fig.suptitle(titre, fontsize=10)
    fig.tight_layout()
    fig.savefig(fichier, dpi=150)


def fig_bilans(R, fichier):
    """Bilans d'énergie et d'exergie en % de l'entrée."""
    energie = {"Chaleur utile": Q_heat, "Électricité nette": R['P_E'],
               "Pertes mécaniques": R['W_exp'] - R['W_shaft'],
               "Alternateur": (1 - eta_elme) * R['W_shaft'], "Pompes à eau": W_pompes_eau}
    exergie = {"Exergie de la chaleur": R['E_Q'], "Électricité nette": R['P_E'], **R['D']}
    produits = ("Chaleur utile", "Électricité nette", "Exergie de la chaleur")
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, (nom, d, tot) in zip(axs, (("Énergie, Q_in", energie, R['Q_in']), ("Exergie, E_in", exergie, R['E_in']))):
        items = sorted(d.items(), key=lambda kv: kv[1])
        ax.barh([k for k, _ in items], [v / tot * 100 for _, v in items],
                color=[BLEU if k in produits else ORANGE for k, _ in items])
        for i, (_, v) in enumerate(items):
            ax.text(v / tot * 100 + 0.8, i, f"{v/tot*100:.1f} %", va='center', fontsize=8)
        ax.set_title(f"{nom} = {tot/1e3:.2f} kW")
        ax.set_xlabel("% de l'entrée")
    fig.suptitle("Cycle de base : produits (bleu) et pertes (orange)")
    fig.tight_layout()
    fig.savefig(fichier, dpi=150)


def fig_sensibilites(fichier):
    """P_E et pertes principales quand on change T_ev ou la surchauffe (cycle de base)."""
    fig, axs = plt.subplots(1, 2, figsize=(10, 4))
    balayages = (("T_ev [°C]", np.arange(95, 131, 5), lambda v: (v + K, dt_sh0)),
                 ("Surchauffe [K]", np.arange(2, 16, 2), lambda v: (t_ev0, v)))
    for ax, (lab, valeurs, args) in zip(axs, balayages):
        res = []
        for v in valeurs:
            try:
                R = simulate('R1233zd(E)', *args(v))
                res.append((R['P_E'], R['D']["Évaporateur + préchauffeur"], R['D']["Détendeur (interne)"]))
            except Exception:
                res.append((np.nan,) * 3)
        res = np.array(res)
        ax.plot(valeurs, res[:, 0], '^-', color=BLEU, label="électricité nette")
        ax.plot(valeurs, res[:, 1], 'o-', color=ORANGE, label="exergie détruite, évaporateur")
        ax.plot(valeurs, res[:, 2], 's-', color=OCRE, label="exergie détruite, détendeur")
        ax.set_xlabel(lab)
        ax.set_ylabel("[W]")
    axs[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(fichier, dpi=150)


def fig_optimum(fluide, R_opt, fichier):
    """eta_ex en fonction de T_ev : surchauffe minimale (2 K) et T4 = T_max."""
    t_PR = PropsSI('T', 'P', PR_max * R_opt['p_cd'], 'Q', 1, fluide)    # T_ev où PR = PR_max
    T_evs = np.append(np.arange(100 + K, t_PR - 0.05, 0.5), t_PR - 0.05)  # jusqu'à la limite exacte
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for lab, dt, c in (("surchauffe minimale (2 K)", lambda te: 2.0, BLEU),
                       (f"T4 = T_max = {t_max-K:.0f} °C", lambda te: t_max - te, ORANGE)):
        eta = []
        for te in T_evs:
            try:
                eta.append(simulate(fluide, te, max(dt(te), 1.0))['eta_ex'] * 100)
            except Exception:
                eta.append(np.nan)
        ax.plot(T_evs - K, eta, color=c, lw=2, label=lab)
    ax.axvline(t_PR - K, color='0.3', ls='--', lw=1, label=f"limite PR = {PR_max}")
    ax.plot(R_opt['t_ev'] - K, R_opt['eta_ex'] * 100, 'o', color='0.15', ms=5)
    ax.annotate(f"optimum : T_ev = {R_opt['t_ev']-K:.1f} °C, surchauffe = {R_opt['dt_sh']:.1f} K",
                (R_opt['t_ev'] - K, R_opt['eta_ex'] * 100), xytext=(-20, -45), textcoords='offset points',
                ha='right', fontsize=8, arrowprops=dict(arrowstyle='-', color='0.4'))
    ax.set_xlabel("T_ev [°C]")
    ax.set_ylabel("eta_ex [%]")
    ax.legend(fontsize=8, loc='upper left')
    fig.tight_layout()
    fig.savefig(fichier, dpi=150)


def fig_Ts(liste, fichier):
    """Plusieurs cycles sur un même diagramme T-s."""
    f = liste[0][1]['fluide']
    T_dome = np.linspace(t_0 - 10, PropsSI('Tcrit', f) - 1, 120)
    fig, ax = plt.subplots(figsize=(7, 4.8))
    for q in (0, 1):
        ax.plot([PropsSI('S', 'T', T, 'Q', q, f) / 1e3 for T in T_dome], T_dome - K, 'k', lw=0.8)

    def isobare(P, ha, hb):
        hs = np.linspace(ha, hb, 40)
        return ([PropsSI('S', 'P', P, 'H', h, f) / 1e3 for h in hs], [PropsSI('T', 'P', P, 'H', h, f) - K for h in hs])

    for (nom, R), c in zip(liste, (BLEU, ORANGE, VERT)):
        S = R['S']
        ax.plot(*isobare(R['p_ev'], S[2]['H'], S[4]['H']), color=c)
        ax.plot(*isobare(R['p_cd'], S[5]['H'], S[1]['H']), color=c)
        for a, b in ((1, 2), (4, 5)):
            ax.plot([S[a]['S'] / 1e3, S[b]['S'] / 1e3], [S[a]['T'] - K, S[b]['T'] - K], color=c)
        ax.plot([], [], color=c, label=f"{nom} : P_E = {R['P_E']:.0f} W")
    ax.axhline(t_vap - K, color=OCRE, ls='--', lw=1, label="vapeur 150 °C")
    ax.axhspan(t_w_in - K, t_w_out - K, color=VERT, alpha=0.15, label="eau 45-55 °C")
    ax.set_xlabel("s [kJ/kg/K]")
    ax.set_ylabel("T [°C]")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(fichier, dpi=150)


def fig_destructions(liste, fichier):
    """Exergie détruite par composant pour plusieurs cycles (cycle de base en bleu, final en doré)."""
    noms = list(liste[0][1]['D'])
    y = np.arange(len(noms))
    h = 0.8 / len(liste)
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for k, ((nom, R), c) in enumerate(zip(liste, (BLEU, DORE, VERT))):
        pos = y + (k - (len(liste) - 1) / 2) * h
        vals = [R['D'][n] for n in noms]
        ax.barh(pos, vals, height=h, color=c, label=f"{nom} (eta_ex = {R['eta_ex']*100:.1f} %)")
        for yy, v in zip(pos, vals):
            ax.text(v + 8, yy, f"{v:.0f} W", va='center', fontsize=7)
    ax.set_xlim(right=ax.get_xlim()[1] * 1.1)
    ax.set_yticks(y)
    ax.set_yticklabels(noms)
    ax.invert_yaxis()
    ax.set_xlabel("Exergie détruite ou perdue [W]")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(fichier, dpi=150)


def camembert(ax, parts, couleurs, total, titre):
    """Un camembert avec, pour chaque part, une étiquette extérieure « nom / valeur W (% du total) ».
    Les étiquettes d'un même côté sont écartées verticalement pour ne pas se chevaucher."""
    noms, vals = list(parts), list(parts.values())
    coins, _ = ax.pie(vals, colors=couleurs, startangle=90, counterclock=False,
                      wedgeprops=dict(edgecolor='white', linewidth=1.5))
    etiq = []
    for c, n, v in zip(coins, noms, vals):
        a = np.deg2rad((c.theta1 + c.theta2) / 2)
        etiq.append((np.cos(a), np.sin(a), n, v))
    for cote in (1, -1):
        groupe = sorted([e for e in etiq if (e[0] >= 0) == (cote > 0)], key=lambda e: e[1])
        y_txt = [1.25 * e[1] for e in groupe]
        for i in range(1, len(y_txt)):                        # écart minimal entre deux étiquettes
            y_txt[i] = max(y_txt[i], y_txt[i - 1] + 0.24)
        for (x, y, n, v), yt in zip(groupe, y_txt):
            ax.annotate(f"{n}\n{v:.0f} W ({v / total * 100:.1f} %)", xy=(x, y), xytext=(1.35 * cote, yt),
                        ha='left' if cote > 0 else 'right', va='center', fontsize=8,
                        arrowprops=dict(arrowstyle='-', color='0.5', lw=0.7,
                                        connectionstyle="angle,angleA=0,angleB=90"))
    ax.set_title(titre, fontsize=10, pad=30)
    ax.set_xlim(-2.1, 2.1)
    ax.set_ylim(-1.4, 1.75)


def fig_camemberts(liste, fichier):
    """Répartition de l'exergie reçue E_in (produits et pertes), un camembert par cycle :
    cycle de base en nuances de bleu, cycle optimisé en nuances de doré.
    Les trois plus petits postes (pompes à eau, régénérateur, pompe ORC) sont regroupés."""
    teintes = (["#0B2545", "#13315C", "#1F4E89", "#2B6CB0", "#5A8FD0", "#8DB3E2", "#BCD3EF", "#DDE8F6"],
               ["#5C4300", "#7A5A00", "#9C7400", "#C29110", "#D4A017", "#E2BC4F", "#EDD58C", "#F6EAC4"])
    petits = ("Pompes à eau", "Régénérateur", "Pompe ORC")
    fig, axs = plt.subplots(1, len(liste), figsize=(7.5 * len(liste), 6.2))
    for ax, (nom, R), couleurs in zip(np.atleast_1d(axs), liste, teintes):
        parts = {"Exergie de la chaleur": R['E_Q'], "Électricité nette": R['P_E']}
        for k, v in R['D'].items():
            if k not in petits:
                parts[k.replace(" (interne)", "")] = v
        parts["Pompes + régénérateur"] = sum(R['D'][k] for k in petits)
        camembert(ax, parts, couleurs[:len(parts)], R['E_in'],
                  f"{nom}\nE_in = {R['E_in']:.0f} W, eta_ex = {R['eta_ex']*100:.1f} %")
    fig.tight_layout()
    fig.savefig(fichier, dpi=150)


def fig_bilans_camemberts(R, fichier):
    """Bilans d'énergie et d'exergie du cycle de base en camemberts :
    produits en nuances de bleu, pertes en nuances d'orange."""
    bleus = ["#13315C", "#2B6CB0", "#8DB3E2"]
    oranges = ["#8C2F0E", "#C4501F", "#DE7A4A", "#EBA07A", "#F3C3A6", "#F9E0D0"]
    petits = ("Pompes à eau", "Régénérateur", "Pompe ORC")
    energie = {"Chaleur utile": Q_heat, "Électricité nette": R['P_E'],
               "Alternateur": (1 - eta_elme) * R['W_shaft'],
               "Pertes mécaniques": R['W_exp'] - R['W_shaft'], "Pompes à eau": W_pompes_eau}
    exergie = {"Exergie de la chaleur": R['E_Q'], "Électricité nette": R['P_E']}
    for k, v in sorted(R['D'].items(), key=lambda kv: -kv[1]):
        if k not in petits:
            exergie[k.replace(" (interne)", "")] = v
    exergie["Pompes + régénérateur"] = sum(R['D'][k] for k in petits)
    fig, axs = plt.subplots(1, 2, figsize=(15, 6.2))
    for ax, (nom, d, tot) in zip(axs, (("Énergie, Q_in", energie, R['Q_in']),
                                       ("Exergie, E_in", exergie, R['E_in']))):
        produits = [k for k in d if k in ("Chaleur utile", "Électricité nette", "Exergie de la chaleur")]
        couleurs = bleus[:len(produits)] + oranges[:len(d) - len(produits)]
        camembert(ax, d, couleurs, tot, f"{nom} = {tot / 1e3:.2f} kW")
    fig.suptitle("Cycle de base : produits (bleu) et pertes (orange)")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(fichier, dpi=150)


def fig_cascade(etapes, fichier):
    """Cascade de l'électricité nette : cycle de base, gain de chaque optimisation, total final.
    etapes = [(nom, R, type)], type = 'total', 'cycle' (paramètres du cycle) ou 'machine'."""
    fig, ax = plt.subplots(figsize=(8, 4.5))
    couleurs = {'total': '#14213D', 'cycle': BLEU, 'machine': ORANGE}
    niveau = 0
    for i, (nom, P, kind) in enumerate(etapes):
        if kind == 'total':
            bas, haut, lab = 0, P, f"{P:.0f} W"
        else:
            bas, haut, lab = niveau, P, f"{P - niveau:+.0f} W"
        ax.bar(i, haut - bas, bottom=bas, width=0.62, color=couleurs[kind])
        ax.text(i, haut + 15, lab, ha='center', va='bottom', fontsize=9, fontweight='bold')
        if i < len(etapes) - 1:                      # trait de liaison vers la barre suivante
            ax.plot([i + 0.31, i + 0.69], [haut, haut], color='0.4', lw=0.8)
        niveau = haut
    ax.set_xticks(range(len(etapes)))
    ax.set_xticklabels([e[0] for e in etapes], fontsize=8)
    ax.set_ylim(0, max(e[1] for e in etapes) * 1.12)
    ax.set_ylabel("Électricité nette [W]")
    ax.grid(axis='x', visible=False)
    ax.legend(handles=[Patch(color=BLEU, label="paramètres du cycle"), Patch(color=ORANGE, label="machine")],
              fontsize=8, loc='upper left')
    fig.tight_layout()
    fig.savefig(fichier, dpi=150)


# ---------------------------------------------------------------------------
# 1. Validation sur l'expérience de l'article
# ---------------------------------------------------------------------------
print("\n1. Validation sur l'article (Table 3 et Fig. 4)")
for fl in ('R1233zd(E)', 'n-Pentane'):
    validation_article(fl)
fig_validation_fig4("validation_fig4.png")

# ---------------------------------------------------------------------------
# 2. Cycle de base : cycle du schéma de l'énoncé
# ---------------------------------------------------------------------------
print("\n2. Cycle de base (pompe -> préchauffeur -> régénérateur -> évaporateur)")
R_dep = simulate('R1233zd(E)', t_ev0, dt_sh0)
afficher(R_dep)
afficher_taille(R_dep)
afficher_chp(R_dep)
fig_TQ(R_dep, "TQ_depart.png", "Cycle de base")
fig_bilans(R_dep, "bilans_depart.png")
fig_bilans_camemberts(R_dep, "bilans_depart_camemberts.png")

# ---------------------------------------------------------------------------
# 3. Effet de l'ordre des échangeurs au même point
# ---------------------------------------------------------------------------
print("\n3. Même point, régénérateur avant le préchauffeur")
ordre_schema = False
R1 = simulate('R1233zd(E)', t_ev0, dt_sh0)
ordre_schema = True
afficher(R1)
print(f"Gain : {R1['P_E'] - R_dep['P_E']:+.0f} W d'électricité, "
      f"débit ORC {R_dep['m']:.4f} -> {R1['m']:.4f} kg/s, T6 {R_dep['S'][6]['T']-K:.1f} -> {R1['S'][6]['T']-K:.1f} °C, "
      f"PES {indicateurs_chp(R_dep)['PES']*100:+.2f} -> {indicateurs_chp(R1)['PES']*100:+.2f} %")
fig_TQ(R1, "TQ_inverse.png", "Régénérateur avant le préchauffeur")

# ---------------------------------------------------------------------------
# 4. Sensibilités (une variable à la fois)
# ---------------------------------------------------------------------------
print("\n4. Sensibilités autour du cycle de base : voir sensibilites.png")
fig_sensibilites("sensibilites.png")

# ---------------------------------------------------------------------------
# 5. Optimisation 1 : T_ev et surchauffe pour chaque fluide (max eta_ex)
# ---------------------------------------------------------------------------
resultats = {}
if FAIRE_FLUIDES:
    print("\n5. Optimisation 1 : T_ev et surchauffe pour chaque fluide (cycle de base, max eta_ex)")
    for fl in fluides:
        R = optimum(fl)
        if R is None:
            print(f"  {fl} écarté (point critique trop bas ou aucun point admissible)")
        else:
            resultats[fl] = R
    print(f"  {'fluide':12s} {'T_ev':>6s} {'surch':>6s} {'T4':>6s} {'PR':>5s} {'p_ev':>6s} {'P_E':>6s} {'eta_ex':>7s}")
    for fl, R in sorted(resultats.items(), key=lambda kv: -kv[1]['eta_ex']):
        print(f"  {fl:12s} {R['t_ev']-K:6.1f} {R['dt_sh']:6.1f} {R['S'][4]['T']-K:6.1f} {R['PR']:5.2f} "
              f"{R['p_ev']/1e5:6.1f} {R['P_E']:6.0f} {R['eta_ex']*100:6.1f}%")
R_opt = resultats.get('R1233zd(E)') or optimum('R1233zd(E)')

print("\n6. Lecture de l'optimum (R1233zd(E), cycle de base)")
print(f"  T_ev = {R_opt['t_ev']-K:.1f} °C, surchauffe = {R_opt['dt_sh']:.1f} K, "
      f"T4 = {R_opt['S'][4]['T']-K:.1f} °C (limite {t_max-K:.0f}), PR = {R_opt['PR']:.2f} (limite {PR_max})")
fig_optimum('R1233zd(E)', R_opt, "optimum_courbes.png")

if FAIRE_ROBUSTESSE:
    print("  Même optimum avec un autre objectif ?")
    for crit in ('eta_ex', 'P_E', 'PES'):
        R = optimum('R1233zd(E)', critere=crit)
        print(f"  max {crit:6s} : T_ev = {R['t_ev']-K:.1f} °C, surchauffe = {R['dt_sh']:.1f} K, "
              f"P_E = {R['P_E']:.0f} W, eta_ex = {R['eta_ex']*100:.1f} %")

R_o2 = None
if FAIRE_SCENARIOS:
    print("\n  Scénarios (optimum recalculé à chaque fois) :")

    def scenario(nom):
        R = optimum('R1233zd(E)')
        if R is None:
            print(f"  {nom:38s} : aucun point admissible")
            return None
        print(f"  {nom:38s} : P_E = {R['P_E']:5.0f} W ({R['P_E'] - R_opt['P_E']:+4.0f} W), "
              f"eta_ex = {R['eta_ex']*100:.1f} %, T_ev = {R['t_ev']-K:.1f} °C, PR = {R['PR']:.2f}")
        return R

    t_max = 140 + K                  # au-delà, c'est la vapeur (150 - 10 K) qui limite T4
    scenario("T_max = 140 °C")
    t_max = 135 + K

    PR_max, eta_s_hautPR = 6.0, 0.70
    scenario("PR jusqu'à 6, eta_s = 0,70 au-delà de 4,85")
    PR_max, eta_s_hautPR = 4.85, None

    avec_regenerateur = False
    scenario("sans régénérateur")
    avec_regenerateur = True

    ordre_schema = False
    R_o2 = scenario("régénérateur avant le préchauffeur")    # = optimisation 2, reprise au point 7
    ordre_schema = True

if FAIRE_COMPROMIS_UA:
    print("\n  Taille des échangeurs contre performance (cycle de base) :")
    pinchs, UA_tot, eta_tot = [3, 5, 7, 10, 15], [], []
    for p in pinchs:
        pinch_cd = pinch_rec = pinch_ev = p
        R = simulate('R1233zd(E)', t_ev0, dt_sh0)
        UA_tot.append(sum(UA(*prof) for prof in echangeurs(R, 40).values()))
        eta_tot.append(R['eta_ex'] * 100)
        print(f"  pincements de {p:2d} K : UA total = {UA_tot[-1]:5.0f} W/K, eta_ex = {eta_tot[-1]:.1f} %")
    pinch_cd, pinch_rec, pinch_ev = 5, 5, 10
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(np.array(UA_tot) / 1e3, eta_tot, 'o-', color=BLEU)
    for p, x, y in zip(pinchs, UA_tot, eta_tot):
        ax.annotate(f"{p} K", (x / 1e3, y), textcoords='offset points', xytext=(6, -12), fontsize=8)
    ax.set_xlabel("UA total des échangeurs [kW/K]")
    ax.set_ylabel("eta_ex [%]")
    fig.tight_layout()
    fig.savefig("compromis_UA.png", dpi=150)

# ---------------------------------------------------------------------------
# 7. Conception finale : toutes les optimisations cumulées
# ---------------------------------------------------------------------------
print("\n7. Optimisations cumulées (R1233zd(E))")
ordre_schema = False                           # 2. + régénérateur avant le préchauffeur
if R_o2 is None:                               #    (déjà calculé dans les scénarios)
    R_o2 = optimum('R1233zd(E)')
pinch_ev = 5
R_fin = optimum('R1233zd(E)', maxiter=40)      # 3. + pincement de 5 K à l'évaporateur
print("\n  Conception finale :")
afficher(R_fin)
afficher_taille(R_fin)
afficher_chp(R_fin)
fig_TQ(R_fin, "TQ_final.png", "Conception finale")

print("\n  Optimisation 4 : un meilleur alternateur (même cycle)")
for val in (0.80, 0.85, 0.90, 0.95):
    eta_elme = val
    R = simulate('R1233zd(E)', R_fin['t_ev'], R_fin['dt_sh'])
    print(f"  eta_elme = {val:.2f} : P_E = {R['P_E']:5.0f} W ({R['P_E'] - R_fin['P_E']:+4.0f} W), "
          f"eta_ex = {R['eta_ex']*100:.1f} %, PES = {indicateurs_chp(R)['PES']*100:+.1f} %")
eta_elme = 0.90
R_alt = simulate('R1233zd(E)', R_fin['t_ev'], R_fin['dt_sh'])
R_alt_opt = optimum('R1233zd(E)')
print(f"  Ré-optimisé avec eta_elme = 0,90 : T_ev = {R_alt_opt['t_ev']-K:.1f} °C, "
      f"surchauffe = {R_alt_opt['dt_sh']:.1f} K (le cycle optimal ne change pas)")
eta_elme = 0.80
pinch_ev = 10
ordre_schema = True

liste = [("Cycle de base", R_dep), ("Conception finale", R_fin)]
fig_Ts(liste, "Ts_comparaison.png")
fig_destructions(liste, "destructions_comparaison.png")
fig_camemberts([("Cycle de base", R_dep), ("Conception finale (opt. 1 à 4)", R_alt)], "camemberts_exergie.png")

# ---------------------------------------------------------------------------
# 8. Résumé en cascade
# ---------------------------------------------------------------------------
print("\n8. Résumé : ce que rapporte chaque optimisation (R1233zd(E), 14 kW de chaleur)")
etapes = [("Cycle de base (120 °C, 10 K)", R_dep),
          ("1. T_ev et surchauffe optimisées", R_opt),
          ("2. + régénérateur avant le préchauffeur", R_o2),
          ("3. + pincement évaporateur 5 K", R_fin),
          ("4. + alternateur 0,90", R_alt)]
print(f"  {'':42s} {'T_ev':>6s} {'surch':>6s} {'P_E':>6s} {'gain':>6s} {'eta_el':>7s} {'eta_ex':>7s} {'PES':>7s}")
P_prec = R_dep['P_E']
for nom, R in etapes:
    print(f"  {nom:42s} {R['t_ev']-K:6.1f} {R['dt_sh']:6.1f} {R['P_E']:6.0f} {R['P_E'] - P_prec:+6.0f} "
          f"{R['eta_el']*100:6.1f}% {R['eta_ex']*100:6.1f}% {indicateurs_chp(R)['PES']*100:+6.1f}%")
    P_prec = R['P_E']
print(f"  Gain total : {R_alt['P_E'] - R_dep['P_E']:+.0f} W ({(R_alt['P_E']/R_dep['P_E'] - 1)*100:+.0f} %)")

fig_cascade([("Cycle\nde base", R_dep['P_E'], 'total'),
             ("1. T_ev et\nsurchauffe", R_opt['P_E'], 'cycle'),
             ("2. Régén.\nd'abord", R_o2['P_E'], 'cycle'),
             ("3. Pincement\névap. 5 K", R_fin['P_E'], 'cycle'),
             ("4. Alternateur\n0,90", R_alt['P_E'], 'machine'),
             ("Final", R_alt['P_E'], 'total')], "cascade.png")

# plt.show()