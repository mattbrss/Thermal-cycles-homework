"""
LELME2150 - Thermal cycles
Homework 5 - Microcogénération domestique par ORC régénératif

Group 02 - B. Matthieu and D. Loïc

Usage :
    mc = micro_chp(Q_heat, params, verbose)
    mc.evaluate()

CYCLE (2 pressions différentes)
    1  : sortie condenseur / entrée pompe (liquide saturé, p_cd)
    2  : sortie pompe (liquide, p_ev)
    3  : sortie régénérateur / entrée préchauffeur (liquide, p_ev)
    3' : sortie préchauffeur / entrée évaporateur (liquide saturé, p_ev)
    4  : entrée détendeur (vapeur surchauffée, p_ev)
    5  : sortie détendeur (vapeur, p_cd)
    6  : sortie régénérateur / entrée condenseur (vapeur, p_cd)
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import differential_evolution, brentq
from CoolProp.CoolProp import PropsSI

K = 273.15

# Noms des postes de destruction d'exergie (clés du dictionnaire self.D)
D_EVAP = "Évaporateur + préch."
D_DET = "Détendeur (interne)"
D_COND = "Condenseur"
D_ALT = "Alternateur"
D_MEC = "Pertes mécaniques"
D_WPUMP = "Pompes à eau"
D_REG = "Régénérateur"
D_PUMP = "Pompe ORC"

# =============================================================================
# DONNÉES PAR DÉFAUT (toutes surchargeables via le dictionnaire params)
# =============================================================================
DEFAULT_PARAMS = dict(
    # --- point de fonctionnement (variables de conception) ---
    fluide='R1233zd(E)',
    T_ev=120 + K,            # [K]  température d'évaporation
    dt_sh=10,                # [K]  surchauffe

    # --- état de référence du cours ---
    T_ref=15 + K,            # [K]
    p_ref=100e3,             # [Pa]

    # --- données imposées par le cas d'étude ---
    T_cd_in=45 + K,          # [K] eau de chauffage, entrée condenseur (retour)
    T_cd_out=55 + K,         # [K] eau de chauffage, sortie condenseur (départ)
    T_steam=150 + K,         # [K] vapeur d'eau saturée, entrée évaporateur
    p_W=2e5,                 # [Pa] circuit de chauffage

    # --- composants (article, Tables 4 et 5) ---
    eta_s=0.734,             # rendement isentropique du scroll
    eta_mec=0.87,            # rendement mécanique du scroll
    eta_pump=0.85,           # pompe : eta_pump = v*dp/dh
    eta_elme=0.8,            # alternateur : hypothèse (non donné)
    w_water_pump=45,         # [W] pompes à eau
    # (eta_s, eta_mec) des fluides testés ; les autres : même détendeur que R1233zd(E)
    eta_fluide={'R1233zd(E)': (0.734, 0.87), 'n-Pentane': (0.722, 0.836)},

    # --- échangeurs ---
    T_pinch_cd=5,            # [K]
    T_pinch_rec=5,           # [K]
    T_pinch_ev=10,           # [K]
    regenerateur=True,

    # --- contraintes ---
    T_max=135 + K,           # [K] T max à l'entrée du détendeur (domaine testé dans l'article)
    PR_max=4.85,             # rapport de pression max (domaine où eta_s a été mesuré)
    PR_mesure=4.85,
    eta_s_hautPR=None,       # eta_s supposé si PR > PR_mesure (None : pas de dégradation)
    p_ev_max=25e5,           # [Pa] pression de service max
    p_cd_min=1e5,            # [Pa] pas d'infiltration d'air
    frac_pcrit=0.9,          # p_ev <= 0.9 p_crit : cycle sous-critique

    # --- cas d'étude : chaudière et critères de cogénération (cours, S3 et S13) ---
    eta_gen=0.89,            # (W_shaft + Q_th) / Q_gaz = (1.34 + 14.36) / 17.6 (Table 3)
    eta_E_ref=0.55,
    eta_Q_ref=0.90,
    heures_an=2000,          # [h/an] heures de chauffage équivalentes : hypothèse

    # --- dimensionnement (hypothèses) ---
    U_hx=2000,               # [W/m2/K] échangeur à plaques
    n_rpm=3218,              # [tr/min] (article, Table 3)
    r_v_scroll=3.85,         # rapport volumique intégré du scroll (article, Table 5)
    V_sw_scroll=65e-6,       # [m3] volume balayé en mode compresseur (article, Table 5)
    u_vapeur=15,             # [m/s] vitesse dans la conduite vapeur basse pression
    L_tuyau=2,               # [m]
    mu_vapeur=1.2e-5,        # [Pa s] viscosité supposée si CoolProp n'en a pas
)


class micro_chp:
    """Micro-cogénération domestique : ORC régénératif alimenté par de la vapeur d'eau à 150 °C
    et délivrant Q_heat à l'eau de chauffage 45 -> 55 °C.

    inputs  : Q_heat [W], puissance thermique à fournir au circuit de chauffage
    params  : dictionnaire (voir DEFAULT_PARAMS) ; les clés absentes prennent la valeur par défaut
    verbose : si True, evaluate() affiche le résultat
    """

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------
    def __init__(self, inputs, params=None, verbose=False):
        self.Q_heat = inputs
        self.params = {**DEFAULT_PARAMS, **(params or {})}
        for k, v in self.params.items():
            setattr(self, k, v)
        self.verbose = verbose

        # vapeur saturée à T_steam et eau de chauffage (indépendantes du cycle)
        self.p_satvap = PropsSI('P', 'T', self.T_steam, 'Q', 1, "Water")
        self.hw_in = PropsSI('H', 'P', self.p_W, 'T', self.T_cd_in, "Water")
        self.hw_out = PropsSI('H', 'P', self.p_W, 'T', self.T_cd_out, "Water")
        self.sw_in = PropsSI('S', 'P', self.p_W, 'T', self.T_cd_in, "Water")
        self.sw_out = PropsSI('S', 'P', self.p_W, 'T', self.T_cd_out, "Water")
        self.m_w = self.Q_heat / (self.hw_out - self.hw_in)

    # ------------------------------------------------------------------
    # Outils thermodynamiques
    # ------------------------------------------------------------------
    def ex(self, h, s):
        """Exergie spécifique ; h0 et s0 s'annulent dans toutes les différences."""
        return h - self.T_ref * s

    def etas(self):
        """(eta_s, eta_mec) du détendeur pour le fluide courant."""
        return self.eta_fluide.get(self.fluide, (self.eta_s, self.eta_mec))

    @staticmethod
    def state(n1, v1, n2, v2, fluide):
        return {k: PropsSI(k.upper(), n1, v1, n2, v2, fluide) for k in ['T', 'P', 'H', 'S']}

    @staticmethod
    def TQ_diagram(hot, cold, N=30):
        """Profils T-Q d'un échangeur à contre-courant (Q compté depuis le bout froid).
        hot, cold = (fluide, p, h_in, h_out, m_dot)."""
        f_h, p_h, h_h_in, h_h_out, m_h = hot
        f_c, p_c, h_c_in, h_c_out, m_c = cold
        Q = np.linspace(0, m_h * (h_h_in - h_h_out), N)
        t_h = np.array([PropsSI('T', 'P', p_h, 'H', h_h_out + q / m_h, f_h) for q in Q])
        t_c = np.array([PropsSI('T', 'P', p_c, 'H', h_c_in + q / m_c, f_c) for q in Q])
        return Q, t_h, t_c

    @staticmethod
    def UA_from_TQ(Q, t_h, t_c):
        """UA par la méthode LMTD, tranche par tranche (valable avec changement de phase)."""
        dT = t_h - t_c
        dT_a, dT_b = dT[:-1], dT[1:]
        with np.errstate(divide='ignore', invalid='ignore'):
            dT_lm = np.where(np.abs(dT_a - dT_b) < 1e-6, dT_a,
                             (dT_a - dT_b) / np.log(dT_a / dT_b))
        return np.sum(np.diff(Q) / dT_lm)

    # ------------------------------------------------------------------
    # Cycle
    # ------------------------------------------------------------------
    def recuperator(self, h_5, h_2, t_2, p_ev, p_cd):
        """Chaleur récupérée (par kg) au pincement : d'abord au bout froid
        (T6 = T2 + pinch), sinon recherche du pincement par bissection."""
        f = self.fluide
        if not self.regenerateur:
            return 0
        q = h_5 - PropsSI('H', 'P', p_cd, 'T', t_2 + self.T_pinch_rec, f)
        if q <= 0:
            return 0

        def dt_min(q):
            _, t_h, t_c = self.TQ_diagram((f, p_cd, h_5, h_5 - q, 1),
                                          (f, p_ev, h_2, h_2 + q, 1), N=20)
            return np.min(t_h - t_c)

        if dt_min(q) >= self.T_pinch_rec - 0.01:
            return q
        return brentq(lambda x: dt_min(x) - self.T_pinch_rec, 0, q)

    def cycle(self, T_ev, dt_sh, T_cd):
        """États 1 à 6 du cycle (par kg)."""
        f = self.fluide
        p_ev = PropsSI('P', 'T', T_ev, 'Q', 1, f)
        p_cd = PropsSI('P', 'T', T_cd, 'Q', 0, f)
        es = self.etas()[0]
        if self.eta_s_hautPR is not None and p_ev / p_cd > self.PR_mesure:
            es = self.eta_s_hautPR                       # hors du domaine mesuré
        S = {}
        S[1] = self.state('P', p_cd, 'Q', 0, f)
        v_1 = 1 / PropsSI('D', 'P', p_cd, 'Q', 0, f)
        S[2] = self.state('P', p_ev, 'H', S[1]['H'] + v_1 * (p_ev - p_cd) / self.eta_pump, f)
        S[4] = self.state('P', p_ev, 'T', T_ev + dt_sh, f)
        h_5s = PropsSI('H', 'P', p_cd, 'S', S[4]['S'], f)
        S[5] = self.state('P', p_cd, 'H', S[4]['H'] - es * (S[4]['H'] - h_5s), f)
        q_rec = self.recuperator(S[5]['H'], S[2]['H'], S[2]['T'], p_ev, p_cd)
        S[6] = self.state('P', p_cd, 'H', S[5]['H'] - q_rec, f)
        S[3] = self.state('P', p_ev, 'H', S[2]['H'] + q_rec, f)
        S["3'"] = self.state('P', p_ev, 'Q', 0, f)
        S["h5s"] = h_5s
        return S

    def condenser_pinch(self, T_ev, dt_sh, T_cd=60 + K):
        """Pincement au point de rosée -> T_cd (itération)."""
        f = self.fluide
        for _ in range(30):
            S = self.cycle(T_ev, dt_sh, T_cd)
            h_dew = PropsSI('H', 'P', S[1]['P'], 'Q', 1, f)
            frac = (h_dew - S[1]['H']) / (S[6]['H'] - S[1]['H'])   # part cédée en condensant
            T_cd_new = self.T_cd_in + frac * (self.T_cd_out - self.T_cd_in) + self.T_pinch_cd
            if abs(T_cd_new - T_cd) < 1e-3:
                return T_cd_new, S
            T_cd = T_cd_new
        raise RuntimeError("Convergence not reached in condenser_pinch")

    def evaporator_pinch(self, S, m):
        """Méthode du pincement : point de bulle ou bout froid (le plus contraignant)."""
        ps, pin = self.p_satvap, self.T_pinch_ev
        h_st_in = PropsSI('H', 'P', ps, 'Q', 1, "Water")
        Q_evap = m * (S[4]['H'] - S["3'"]['H'])
        Q_in = m * (S[4]['H'] - S[3]['H'])
        m_st_a = Q_evap / (h_st_in - PropsSI('H', 'P', ps, 'T', S["3'"]['T'] + pin, "Water"))
        m_st_b = Q_in / (h_st_in - PropsSI('H', 'P', ps, 'T', S[3]['T'] + pin, "Water"))
        m_st = max(m_st_a, m_st_b)
        h_mid = h_st_in - Q_evap / m_st
        h_out = h_st_in - Q_in / m_st
        return dict(m_st=m_st, h_in=h_st_in, h_mid=h_mid, h_out=h_out, Q_evap=Q_evap, Q_in=Q_in,
                    t_mid=PropsSI('T', 'P', ps, 'H', h_mid, "Water"),
                    x_mid=PropsSI('Q', 'P', ps, 'H', h_mid, "Water"),
                    t_out=PropsSI('T', 'P', ps, 'H', h_out, "Water"),
                    pinch_at="point de bulle" if m_st_a >= m_st_b else "bout froid")

    # ------------------------------------------------------------------
    # Évaluation d'un point de fonctionnement (énergie + exergie)
    # ------------------------------------------------------------------
    def evaluate(self):
        """Calcule le point (fluide, T_ev, dt_sh). Lève ValueError si une contrainte est violée.
        Remplit les attributs : S, m, EV, W_exp, W_shaft, W_pump, W_mcy, P_E, Q_in, E_in, E_Q,
        D, eta_cyclen, eta_el, eta_ex, residu, T_cd, p_ev, p_cd, PR."""
        f, T_ev, dt_sh = self.fluide, self.T_ev, self.dt_sh
        if T_ev + dt_sh > self.T_steam - self.T_pinch_ev:
            raise ValueError("T4 trop haute pour la source à 150 °C")
        if T_ev + dt_sh > self.T_max:
            raise ValueError("T4 > température maximale admissible")
        p_ev = PropsSI('P', 'T', T_ev, 'Q', 1, f)
        if p_ev > self.frac_pcrit * PropsSI('Pcrit', f):
            raise ValueError("p_ev trop proche du point critique")
        if p_ev > self.p_ev_max:
            raise ValueError("p_ev > pression de service maximale")

        T_cd, S = self.condenser_pinch(T_ev, dt_sh)
        p_cd = S[1]['P']
        if p_cd < self.p_cd_min:
            raise ValueError("p_cd < 1 bar")
        if p_ev / p_cd > self.PR_max:
            raise ValueError("PR trop élevé")
        if S[5]['H'] < PropsSI('H', 'P', p_cd, 'Q', 1, f):
            raise ValueError("détente humide")
        m = self.Q_heat / (S[6]['H'] - S[1]['H'])         # débit imposé par la chaleur à fournir
        EV = self.evaporator_pinch(S, m)

        em = self.etas()[1]
        W_exp = m * (S[4]['H'] - S[5]['H'])
        W_shaft = em * W_exp
        W_pump = m * (S[2]['H'] - S[1]['H'])
        P_E = self.eta_elme * W_shaft - W_pump - self.w_water_pump
        W_mcy = W_exp - W_pump

        E = {i: self.ex(S[i]['H'], S[i]['S']) for i in (1, 2, 3, 4, 5, 6)}
        s_st_in = PropsSI('S', 'P', self.p_satvap, 'H', EV['h_in'], "Water")
        s_st_out = PropsSI('S', 'P', self.p_satvap, 'H', EV['h_out'], "Water")
        E_in = EV['m_st'] * (self.ex(EV['h_in'], s_st_in) - self.ex(EV['h_out'], s_st_out))
        E_Q = self.m_w * (self.ex(self.hw_out, self.sw_out) - self.ex(self.hw_in, self.sw_in))
        D = {
            D_EVAP:   E_in - m * (E[4] - E[3]),
            D_DET:    m * self.T_ref * (S[5]['S'] - S[4]['S']),
            D_COND:   m * (E[6] - E[1]) - E_Q,
            D_ALT:    (1 - self.eta_elme) * W_shaft,
            D_MEC:    (1 - em) * W_exp,
            D_WPUMP:  self.w_water_pump,
            D_REG:    m * ((E[5] - E[6]) - (E[3] - E[2])),
            D_PUMP:   m * self.T_ref * (S[2]['S'] - S[1]['S']),
        }

        self.T_cd, self.p_ev, self.p_cd, self.PR = T_cd, p_ev, p_cd, p_ev / p_cd
        self.S, self.m, self.EV = S, m, EV
        self.W_exp, self.W_shaft, self.W_pump, self.W_mcy = W_exp, W_shaft, W_pump, W_mcy
        self.P_E, self.Q_in = P_E, EV['Q_in']
        self.E_in, self.E_Q, self.D = E_in, E_Q, D
        self.eta_cyclen = W_mcy / EV['Q_in']
        self.eta_el = P_E / EV['Q_in']
        self.eta_ex = (P_E + E_Q) / E_in
        self.residu = E_in - P_E - E_Q - sum(D.values())

        if self.verbose:
            self.print_results()
        return self

    # ------------------------------------------------------------------
    # Critères de cogénération et score d'optimisation
    # ------------------------------------------------------------------
    def chp_indicators(self, eta_g=None):
        """Critères de cogénération du cours (S13), chaudière de rendement eta_gen."""
        eta_g = self.eta_gen if eta_g is None else eta_g
        fuel = self.Q_in / eta_g
        aE, aQ = self.P_E / fuel, self.Q_heat / fuel
        return dict(fuel=fuel, alpha_E=aE, alpha_Q=aQ, phi=self.Q_heat / self.P_E,
                    eta_overen=aE + aQ,
                    PES=1 - 1 / (aE / self.eta_E_ref + aQ / self.eta_Q_ref),
                    kWh_an=self.P_E * self.heures_an / 1e3,
                    eta_E_marg=eta_g * self.P_E / self.W_mcy)

    def score(self, critere):
        if critere == 'eta_ex':
            return self.eta_ex
        if critere == 'P_E':
            return self.P_E / 1e3
        if critere == 'PES':
            return self.chp_indicators()['PES']
        raise ValueError(critere)

    @classmethod
    def optimum(cls, inputs, params=None, critere='eta_ex', maxiter=25):
        """Optimum (T_ev, dt_sh) pour le fluide de params et un critère.
        Renvoie une instance déjà évaluée, ou None si rien d'admissible."""
        p = {**DEFAULT_PARAMS, **(params or {})}
        fl = p['fluide']
        T_ev_max = min(p['T_steam'] - p['T_pinch_ev'], p['T_max'], PropsSI('Tcrit', fl) - 5) - 1
        if T_ev_max < 70 + K:
            return None

        def objectif(x):
            try:
                return -cls(inputs, {**p, 'T_ev': x[0], 'dt_sh': x[1]}).evaluate().score(critere)
            except Exception:
                return 10.0                                # point non admissible

        res = differential_evolution(objectif, [(70 + K, T_ev_max), (1, 25)], seed=0,
                                     maxiter=maxiter, popsize=10, polish=False)
        if res.fun >= 9:
            return None
        return cls(inputs, {**p, 'T_ev': res.x[0], 'dt_sh': res.x[1]}).evaluate()

    # ------------------------------------------------------------------
    # Échangeurs et dimensionnement
    # ------------------------------------------------------------------
    def exchangers(self, N=100):
        """Profils T-Q des échangeurs du point évalué."""
        S, EV, m, f = self.S, self.EV, self.m, self.fluide
        HX = {
            "Évaporateur + préchauffeur": self.TQ_diagram(
                ("Water", self.p_satvap, EV["h_in"], EV["h_out"], EV["m_st"]),
                (f, S[4]["P"], S[3]["H"], S[4]["H"], m), N),
            "Condenseur": self.TQ_diagram(
                (f, S[6]["P"], S[6]["H"], S[1]["H"], m),
                ("Water", self.p_W, self.hw_in, self.hw_out, self.m_w), N),
        }
        if S[5]["H"] - S[6]["H"] > 1.0:
            HX["Régénérateur"] = self.TQ_diagram(
                (f, S[5]["P"], S[5]["H"], S[6]["H"], m),
                (f, S[2]["P"], S[2]["H"], S[3]["H"], m), N)
        return HX

    def UA_total(self, N=50):
        return sum(self.UA_from_TQ(*prof) for prof in self.exchangers(N).values())

    def pipe(self, P, h, u, L, rugosite=1.5e-6):
        """Diamètre pour une vitesse u, perte de charge (Haaland) et perte d'exergie."""
        f, m = self.fluide, self.m
        rho = PropsSI('D', 'P', P, 'H', h, f)
        try:
            mu = PropsSI('V', 'P', P, 'H', h, f)
        except ValueError:
            mu = self.mu_vapeur                      # pas de modèle de viscosité dans CoolProp
        T = PropsSI('T', 'P', P, 'H', h, f)
        D = np.sqrt(4 * m / (np.pi * rho * u))
        Re = rho * u * D / mu
        fr = (-1.8 * np.log10((rugosite / D / 3.7) ** 1.11 + 6.9 / Re)) ** -2
        dp = fr * (L / D) * rho * u ** 2 / 2
        return D, Re, dp, m * self.T_ref * dp / (rho * T)     # laminage : T ds = -v dp

    def sizing(self, verbose=True):
        """Surfaces d'échange, détendeur scroll, conduite BP. Renvoie le dict des UA."""
        UA = {nom: self.UA_from_TQ(*prof) for nom, prof in self.exchangers().items()}
        S, m, f = self.S, self.m, self.fluide
        v4 = 1 / PropsSI('D', 'P', S[4]['P'], 'H', S[4]['H'], f)
        v5 = 1 / PropsSI('D', 'P', S[5]['P'], 'H', S[5]['H'], f)
        V_suc = m * v4 / (self.n_rpm / 60)
        D, Re, dp, Ed = self.pipe(S[5]['P'], S[5]['H'], self.u_vapeur, self.L_tuyau)
        self.UA, self.A_hx = UA, {n: ua / self.U_hx for n, ua in UA.items()}
        self.sizing_exp = dict(V4=m * v4, ratio_v=v5 / v4, V_sw_req=V_suc * self.r_v_scroll)
        self.sizing_pipe = dict(D=D, Re=Re, dp=dp, E_dest=Ed)
        if verbose:
            print("Échangeurs (U = %d W/m2/K) :" % self.U_hx)
            for nom, ua in UA.items():
                print(f"  {nom:28s} UA = {ua:6.0f} W/K -> A = {ua / self.U_hx:.2f} m2")
            print(f"  {'Total':28s} UA = {sum(UA.values()):6.0f} W/K")
            print(f"Détendeur : V4 = {m * v4 * 1e3:.2f} L/s | v5/v4 = {v5 / v4:.2f} "
                  f"(scroll : {self.r_v_scroll}, "
                  f"{'sous-détente' if v5 / v4 > self.r_v_scroll else 'sur-détente'}) | "
                  f"volume balayé requis = {V_suc * self.r_v_scroll * 1e6:.0f} cm3 "
                  f"(article : {self.V_sw_scroll * 1e6:.0f} cm3)")
            print(f"Conduite vapeur BP ({self.L_tuyau} m à {self.u_vapeur} m/s) : "
                  f"D = {D * 1e3:.0f} mm, Re = {Re:.0f}, dp = {dp / 1e3:.2f} kPa "
                  f"({dp / S[5]['P'] * 100:.1f} % de p_cd), perte d'exergie = {Ed:.1f} W")
        return UA

    # ------------------------------------------------------------------
    # Affichages
    # ------------------------------------------------------------------
    def print_results(self):
        S, EV = self.S, self.EV
        print(f"Fluide {self.fluide} | T_ev = {self.T_ev - K:.1f} °C (p_ev = {self.p_ev / 1e5:.2f} bar) | "
              f"surchauffe = {self.dt_sh:.1f} K | T4 = {S[4]['T'] - K:.1f} °C")
        print(f"T_cd = {self.T_cd - K:.1f} °C (p_cd = {self.p_cd / 1e5:.2f} bar) | PR = {self.PR:.2f} | "
              f"débits : ORC {self.m:.4f} kg/s, vapeur {EV['m_st'] * 3600:.1f} kg/h, "
              f"eau {self.m_w:.3f} kg/s")
        print(f"Vapeur : T_mid = {EV['t_mid'] - K:.1f} °C (titre {EV['x_mid']:.2f}), "
              f"sortie {EV['t_out'] - K:.1f} °C, pincement au {EV['pinch_at']}")
        print(" État   T [°C]   P [bar]   h [kJ/kg]   s [kJ/kg/K]")
        for i in (1, 2, 3, "3'", 4, 5, 6):
            print(f"  {str(i):3s}  {S[i]['T'] - K:7.1f}  {S[i]['P'] / 1e5:7.2f}   "
                  f"{S[i]['H'] / 1e3:9.2f}   {S[i]['S'] / 1e3:9.4f}")
        print(f"Q_in = {self.Q_in / 1e3:.2f} kW | W_mcy = {self.W_mcy:.0f} W | P_E = {self.P_E:.0f} W | "
              f"eta_cyclen = {self.eta_cyclen * 100:.1f} % | eta_el = {self.eta_el * 100:.1f} %")
        print(f"Exergie : E_in = {self.E_in:.0f} W, P_E = {self.P_E:.0f} W, E_Q = {self.E_Q:.0f} W, "
              f"eta_ex = {self.eta_ex * 100:.1f} % (résidu {self.residu:.1e} W)")
        for k, v in sorted(self.D.items(), key=lambda kv: -kv[1]):
            print(f"  {k:22s} {v:6.0f} W  ({v / self.E_in * 100:4.1f} %)")

    def print_chp(self):
        C = self.chp_indicators()
        print(f"Cas d'étude : P_E = {self.P_E / 1e3:.2f} kW -> {C['kWh_an']:.0f} kWh/an | "
              f"phi = {C['phi']:.1f} | eta_overen = {C['eta_overen'] * 100:.1f} % | "
              f"PES = {C['PES'] * 100:+.1f} % | rendement électrique marginal = "
              f"{C['eta_E_marg'] * 100:.0f} %")
        print("  PES selon le rendement de la chaudière : " + " | ".join(
            f"eta_gen = {eg:.2f} -> {self.chp_indicators(eg)['PES'] * 100:+.1f} %"
            for eg in (0.85, 0.89, 0.92, 0.95)))
        return C

    # ------------------------------------------------------------------
    # Figures du point évalué
    # ------------------------------------------------------------------
    def plot_TQ(self, fichier=None):
        """Diagrammes T-Q des échangeurs (méthode du pincement)."""
        HX = self.exchangers()
        fig, axs = plt.subplots(1, len(HX), figsize=(4.3 * len(HX), 3.8))
        for ax, (nom, (Q, Th, Tc)) in zip(axs, HX.items()):
            ax.plot(Q / 1e3, Th - K, color="#C4501F", label="fluide chaud")
            ax.plot(Q / 1e3, Tc - K, color="#2B6CB0", label="fluide froid")
            ax.set_title(f"{nom}\npincement = {np.min(Th - Tc):.1f} K", fontsize=10)
            ax.set_xlabel("Q [kW]")
            ax.set_ylabel("T [°C]")
            ax.grid(True, alpha=0.3)
            ax.legend(fontsize=8)
        fig.tight_layout()
        if fichier:
            fig.savefig(fichier, dpi=150)
        return fig

    def plot_balances(self, fichier=None):
        """Bilans d'énergie et d'exergie côte à côte (produits en bleu, pertes en orange)."""
        energie = {"Chaleur utile": self.Q_heat, "Électricité nette": self.P_E,
                   "Pertes mécaniques": self.W_exp - self.W_shaft,
                   "Alternateur": (1 - self.eta_elme) * self.W_shaft,
                   "Pompes à eau": self.w_water_pump}
        exergie = {"Exergie de la chaleur": self.E_Q, "Électricité nette": self.P_E, **self.D}
        produits = ("Chaleur utile", "Électricité nette", "Exergie de la chaleur")
        fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
        for ax, (nom, d, tot) in zip(axs, (("Énergie, Q_in", energie, self.Q_in),
                                           ("Exergie, E_in", exergie, self.E_in))):
            items = sorted(d.items(), key=lambda kv: kv[1])
            ax.barh([k for k, _ in items], [v / tot * 100 for _, v in items],
                    color=["#2B6CB0" if k in produits else "#C4501F" for k, _ in items])
            for i, (_, v) in enumerate(items):
                ax.text(v / tot * 100 + 0.8, i, f"{v / tot * 100:.1f} %", va='center', fontsize=8)
            ax.set_title(f"{nom} = {tot / 1e3:.2f} kW")
            ax.set_xlabel("% de l'entrée")
            ax.grid(True, alpha=0.3)
        fig.suptitle("Produits (bleu) et pertes (orange)")
        fig.tight_layout()
        if fichier:
            fig.savefig(fichier, dpi=150)
        return fig
