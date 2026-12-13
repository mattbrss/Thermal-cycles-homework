#
# === IMPORT PACKAGES ==========================================================
#

import CoolProp.CoolProp as CP
import numpy as np
import matplotlib.pyplot as plt

#
# === Micro-CHP ================================================================
#

class microCHP:

    def __init__(self,  inputs, parameters, display):
        Q_heat = inputs
        self.Q_heat = Q_heat

        self.T_ref           = parameters['T_ref']               # [K]  reference temperature for exergy
        self.p_ref           = parameters['p_ref']               # [Pa] reference pressure for exergy
        self.h_0_water = CP.PropsSI('H','T',self.T_ref,'P',self.p_ref,'Water') # [J/kg] reference enthalpy for exergy
        self.s_0_water = CP.PropsSI('S','T',self.T_ref,'P',self.p_ref,'Water') # [J/kgK] reference entropy for exergy

        self.T_win          = parameters['T_win']                # [K]  temperature of cooling water inlet
        self.T_wout         = parameters['T_wout']               # [K]  temperature of cooling water outlet
        self.T_hot_in        = parameters['T_hot_in']             # [K]  temperature of hot water inlet

        self.T_evap           = parameters['T_evap']               # [K]  evaporator temperature
        self.T_superheater    = parameters['T_superheater']        # [K]  superheater temperature < 150°C

        self.eta_is_T = parameters['eta_is_T']             # [-]  isentropic efficiency of the turbine
        self.eta_i_P = parameters['eta_i_P']             # [-]  internal efficiency of the pump
        self.eta_mec = parameters['eta_mec']             # [-]  mechanical efficiency of the turbine
        self.eta_boiler = parameters['eta_boiler']             # [-]  boiler efficiency
        self.eta_alternator = parameters['eta_alternator']             # [-]  alternator efficiency

        self.pinch_evap = parameters['pinch_evap']             # [K]  pinch temperature difference in the heat exchangers
        self.pinch_preheater = parameters['pinch_preheater']             # [K]  pinch temperature difference in the heat exchangers
        self.pinch_condenser = parameters['pinch_condenser']             # [K]  pinch temperature difference in the heat exchangers
        self.pinch_regenerator = parameters['pinch_regenerator']             # [K]  pinch temperature difference in the heat exchangers

        self.fluid = parameters['fluid']             # [-]  working fluid

        self.display = display

    def get_state(self, prop1_name, prop1_val, prop2_name, prop2_val):
        """
        Calcule p, T, h, s, x, e à partir de 2 propriétés d'état connues via CoolProp.
        """
        p = CP.PropsSI('P', prop1_name, prop1_val, prop2_name, prop2_val, self.fluid)
        T = CP.PropsSI('T', prop1_name, prop1_val, prop2_name, prop2_val, self.fluid)
        h = CP.PropsSI('H', prop1_name, prop1_val, prop2_name, prop2_val, self.fluid)
        s = CP.PropsSI('S', prop1_name, prop1_val, prop2_name, prop2_val, self.fluid)
        
        # Gestion du titre en vapeur (Q) : CoolProp renvoie -1 hors zone diphasique
        q_raw = CP.PropsSI('Q', prop1_name, prop1_val, prop2_name, prop2_val, self.fluid)
        if 0.0 <= q_raw <= 1.0:
            x = q_raw
        else:
            x = np.nan  # ou None, ou laisser q_raw (-1) selon la convention de ton cours
        self.h_0 = CP.PropsSI('H','T',self.T_ref,'P',self.p_ref,self.fluid)
        self.s_0 = CP.PropsSI('S','T',self.T_ref,'P',self.p_ref,self.fluid)
        # Calcul de l'exergie physique spécifique : e = (h - h_0) - T_ref * (s - s_0)
        e = (h - self.h_0) - self.T_ref * (s - self.s_0)

        return p, T, h, s, x, e
    
    def evaluate(self):

        # Pressure in the evaporator (equal to all other pressure between pump and turbine cause heat exchangers isobaric)
        self.p_4 = CP.PropsSI('P','T',self.T_evap,'Q',1,self.fluid)
        self.p_2 = self.p_4
        self.p_2_star = self.p_4
        self.p_3 = self.p_4
        # state 4
        self.T_4 = self.T_superheater # from parameters
        self.p_4, self.T_4, self.h_4, self.s_4, self.x_4, self.e_4 = self.get_state('P', self.p_4, 'T', self.T_4)
        # Propriétés vapeur primaire à 150°C
        p_hot = CP.PropsSI('P', 'T', self.T_hot_in, 'Q', 1, 'Water')
        h_hot_in = CP.PropsSI('H', 'T', self.T_hot_in, 'Q', 1, 'Water')
        s_hot_in = CP.PropsSI('S', 'T', self.T_hot_in, 'Q', 1, 'Water')

        # Résolution itérative couplée (Condenseur T_1 + Préchauffeur T_2*)
        self.alpha = 0.8
        self.T_1 = self.T_win + self.alpha * (self.T_wout - self.T_win) + self.pinch_condenser # initial guess for T_1
        self.T_2_star = self.T_win + self.pinch_preheater # initial guess for T_2*
        for _ in range(100):
            prev_T_1, prev_T_2_star = self.T_1, self.T_2_star

            self.h_1 = CP.PropsSI('H', 'T', self.T_1, 'Q', 0, self.fluid)
            self.p_1 = CP.PropsSI('P', 'T', self.T_1, 'Q', 0, self.fluid)
            self.T_6 = self.T_2_star + self.pinch_regenerator
            self.h_6 = CP.PropsSI('H', 'T', self.T_6, 'P', self.p_1, self.fluid)

            h_vap_sat = CP.PropsSI('H', 'T', self.T_1, 'Q', 1, self.fluid)
            self.alpha = (h_vap_sat - self.h_1) / (self.h_6 - self.h_1)
            self.T_1 = self.T_win + self.alpha * (self.T_wout - self.T_win) + self.pinch_condenser

            v_1 = 1 / CP.PropsSI('D', 'P', self.p_1, 'Q', 0, self.fluid)
            self.h_2 = self.h_1 + (((self.p_2 - self.p_1) * v_1) / self.eta_i_P)
            self.T_2 = CP.PropsSI('T', 'P', self.p_2, 'H', self.h_2, self.fluid)

            self.p_5 = self.p_1
            h_5_is = CP.PropsSI('H', 'P', self.p_5, 'S', self.s_4, self.fluid)
            self.h_5 = self.h_4 - self.eta_is_T * (self.h_4 - h_5_is)
            h_2_star_tmp = CP.PropsSI('H', 'P', self.p_2_star, 'T', self.T_2_star, self.fluid)
            self.h_3 = h_2_star_tmp + self.h_5 - self.h_6

            # Calcul automatique de T_2* via le pincement de la boucle vapeur primaire
            self.T_hot_out = self.T_2 + self.pinch_preheater
            h_hot_out = CP.PropsSI('H', 'T', self.T_hot_out, 'P', p_hot, 'Water')
            h_3_prime = CP.PropsSI('H', 'P', self.p_4, 'Q', 0, self.fluid)
            T_3_prime = CP.PropsSI('T', 'P', self.p_4, 'Q', 0, self.fluid)
            T_3_tmp = CP.PropsSI('T', 'P', self.p_3, 'H', self.h_3, self.fluid)

            h_hot_bubble = CP.PropsSI('H', 'T', T_3_prime + self.pinch_evap, 'P', p_hot, 'Water')
            h_hot_evap_in = CP.PropsSI('H', 'T', T_3_tmp + self.pinch_evap, 'P', p_hot, 'Water')
            ratio_m_water = max((self.h_4 - h_3_prime) / (h_hot_in - h_hot_bubble),
                                (self.h_4 - self.h_3) / (h_hot_in - h_hot_evap_in))

            h_hot_inter = h_hot_in - (self.h_4 - self.h_3) / ratio_m_water
            q_preh_max = ratio_m_water * (h_hot_inter - h_hot_out)
            self.T_2_star = CP.PropsSI('T', 'P', self.p_2_star, 'H', self.h_2 + max(0.0, q_preh_max), self.fluid)

            if abs(self.T_1 - prev_T_1) < 1e-6 and abs(self.T_2_star - prev_T_2_star) < 1e-6:
                break

        # Calcul complet des états via get_state
        self.p_1, self.T_1, self.h_1, self.s_1, self.x_1, self.e_1 = self.get_state('P', self.p_1, 'Q', 0)
        self.p_2, self.T_2, self.h_2, self.s_2, self.x_2, self.e_2 = self.get_state('P', self.p_2, 'H', self.h_2)
        self.p_2_star, self.T_2_star, self.h_2_star, self.s_2_star, self.x_2_star, self.e_2_star = self.get_state('P', self.p_2_star, 'T', self.T_2_star)
        self.p_6, self.T_6, self.h_6, self.s_6, self.x_6, self.e_6 = self.get_state('P', self.p_1, 'H', self.h_6)
        self.p_5, self.T_5, self.h_5, self.s_5, self.x_5, self.e_5 = self.get_state('P', self.p_5, 'H', self.h_5)
        self.p_3, self.T_3, self.h_3, self.s_3, self.x_3, self.e_3 = self.get_state('P', self.p_3, 'H', self.h_3)

        ### OUTPUTS ###########################################################

        # States ---------------------------------------------------------------
        self.p = (self.p_1, self.p_2, self.p_2_star, self.p_3, self.p_4, self.p_5, self.p_6) # Pa
        self.T = (self.T_1, self.T_2, self.T_2_star, self.T_3, self.T_4, self.T_5, self.T_6) # K
        self.h = (self.h_1, self.h_2, self.h_2_star, self.h_3, self.h_4, self.h_5, self.h_6) # J/kg
        self.s = (self.s_1, self.s_2, self.s_2_star, self.s_3, self.s_4, self.s_5, self.s_6) # J/kgK
        self.x = (self.x_1, self.x_2, self.x_2_star, self.x_3, self.x_4, self.x_5, self.x_6) # -
        self.e = (self.e_1, self.e_2, self.e_2_star, self.e_3, self.e_4, self.e_5, self.e_6) # J/kg
        self.DAT = self.p, self.T, self.h, self.s, self.x, self.e

        # Mass flow rates ------------------------------------------------------
        self.m_dot = self.Q_heat / ((self.h_6 - self.h_1)) # [kg/s]

        # Work & Power ---------------------------------------------------------
        self.W_dot_turb = self.m_dot * (self.h_4 - self.h_5) # [W]
        self.W_dot_pump = self.m_dot * (self.h_2 - self.h_1) # [W]
        self.W_dot_tot  = self.W_dot_turb - self.W_dot_pump  # [W]
        self.loss_water_pump = 45 # [W]
        self.W_dot_shaft = self.W_dot_turb * self.eta_mec # [W] puissance sur l'arbre
        self.P_e = (self.W_dot_shaft * self.eta_alternator) - self.W_dot_pump - self.loss_water_pump # [W]
        # Heat transfer -------------------------------------------------------
        self.Q_dot_evap = self.m_dot * (self.h_4 - self.h_3) # [W]
        self.Q_dot_cond = self.m_dot * (self.h_6 - self.h_1) # [W]
        self.Q_dot_preh = self.m_dot * (self.h_2_star - self.h_2) # [W]
        self.Q_dot_regen = self.m_dot * (self.h_5 - self.h_6) # [W]
        self.Q_I = self.Q_dot_evap + self.Q_dot_preh # [W]
        self.Q_II = self.Q_dot_cond # [W]
        # --- Boucle primaire vapeur saturée (à placer AVANT # Exergy transfers) ---
        self.T_hot_out = self.T_2 + self.pinch_preheater
        h_hot_out = CP.PropsSI('H', 'T', self.T_hot_out, 'P', p_hot, 'Water')
        s_hot_out = CP.PropsSI('S', 'T', self.T_hot_out, 'P', p_hot, 'Water')

        self.m_dot_water = self.Q_I / (h_hot_in - h_hot_out)
        h_hot_inter = h_hot_out + self.Q_dot_preh / self.m_dot_water
        self.T_hot_inter = CP.PropsSI('T', 'H', h_hot_inter, 'P', p_hot, 'Water')

        e_hot_in  = (h_hot_in  - self.h_0_water) - self.T_ref * (s_hot_in  - self.s_0_water)
        e_hot_out = (h_hot_out - self.h_0_water) - self.T_ref * (s_hot_out - self.s_0_water)
        self.E_I_source = self.m_dot_water * (e_hot_in - e_hot_out)
        # Exergy transfers -----------------------------------------------------
        self.E_dot_evap = self.m_dot * (self.e_4 - self.e_3) # [W]
        self.E_dot_cond = self.m_dot * (self.e_6 - self.e_1) # [W]
        self.E_dot_preh = self.m_dot * (self.e_2_star - self.e_2) # [W]
        self.E_dot_reg_hot = self.m_dot * (self.e_5 - self.e_6) # [W]
        self.E_dot_reg_cold = self.m_dot * (self.e_3 - self.e_2_star) # [W]
        self.E_I_orc = self.E_dot_evap + self.E_dot_preh
        self.E_I = self.E_I_source          # [W]
        self.E_II = self.E_dot_cond # [W]
        self.E_dot_turb = self.m_dot * (self.e_4 - self.e_5) # [W]
        self.E_dot_pump = self.m_dot * (self.e_2 - self.e_1) # [W]
        self.E_dot_rot = self.E_dot_turb - self.E_dot_pump # [W]
        # Exergie utile transmise à l'eau de chauffage (entre T_win et T_wout)
        p_w = 2e5 # [Pa] pression circuit eau
        h_win  = CP.PropsSI('H', 'P', p_w, 'T', self.T_win, 'Water')
        s_win  = CP.PropsSI('S', 'P', p_w, 'T', self.T_win, 'Water')
        h_wout = CP.PropsSI('H', 'P', p_w, 'T', self.T_wout, 'Water')
        s_wout = CP.PropsSI('S', 'P', p_w, 'T', self.T_wout, 'Water')
        m_dot_w = self.Q_II / (h_wout - h_win)
        self.E_Q = m_dot_w * ((h_wout - h_win) - self.T_ref * (s_wout - s_win)) # [W]
        # Efficiencies ---------------------------------------------------------
        self.eta_cyclen = (self.W_dot_tot) / (self.Q_I) # [-]
        self.eta_cyclex = (self.W_dot_tot) / (self.E_I) # [-]
        self.eta_chpen = (self.P_e + self.Q_II) / self.Q_I # [-] global micro-CHP efficiency
        self.eta_chpex = (self.P_e + self.E_Q) / self.E_I # [-] global micro-CHP exergy efficiency
        self.eta_rotex = (self.E_dot_rot) / (self.E_dot_turb) # [-]
        eta_E_ref = 0.55    # general reference values for micro-CHP (from lecture notes)
        eta_Q_ref = self.eta_boiler    # general reference values for micro-CHP (from paper)
        Q_fuel = self.Q_I / self.eta_boiler
        alpha_E = self.P_e / Q_fuel # % of fuel exergy converted to electricity
        alpha_Q = self.Q_II / Q_fuel # % of fuel exergy converted to useful heat
        self.PES = 1 - (1 / ((alpha_E / eta_E_ref) + (alpha_Q / eta_Q_ref)))
        # Losses --------------------------------------------------------
        self.loss_heatex     = self.E_I_source - self.E_I_orc # [W]
        self.loss_mec        = self.W_dot_turb * (1 - self.eta_mec) # [W]
        self.loss_alternator = self.W_dot_shaft * (1 - self.eta_alternator) # [W]
        self.loss_conden     = self.Q_II # [W]
        self.loss_rotex      = self.E_dot_rot - self.W_dot_tot # [W]
        self.loss_condex     = self.E_II - self.E_Q # [W] destruction au condenseur
        self.loss_regex      = self.E_dot_reg_hot - self.E_dot_reg_cold # [W]

        self.closure = (self.E_I - self.P_e - self.E_Q - self.loss_heatex - self.loss_mec
                        - self.loss_alternator - self.loss_rotex - self.loss_condex
                        - self.loss_regex - self.loss_water_pump)
        
        # ── Figures -----------------------------------------------------------
        if self.display:
            fluid = self.fluid

            # 1. Cloche de saturation (fermée au point critique)
            T_c   = CP.PropsSI('Tcrit', fluid)
            rho_c = CP.PropsSI('rhomass_critical', fluid)
            T_min = CP.PropsSI('Tmin', fluid) + 5.0
            Td    = np.linspace(max(273.15, T_min), T_c - 0.2, 250)

            s_liq = np.array([CP.PropsSI('S', 'T', t, 'Q', 0, fluid) for t in Td]) / 1e3
            s_vap = np.array([CP.PropsSI('S', 'T', t, 'Q', 1, fluid) for t in Td]) / 1e3
            h_liq = np.array([CP.PropsSI('H', 'T', t, 'Q', 0, fluid) for t in Td]) / 1e3
            h_vap = np.array([CP.PropsSI('H', 'T', t, 'Q', 1, fluid) for t in Td]) / 1e3

            s_c = CP.PropsSI('S', 'T', T_c, 'D', rho_c, fluid) / 1e3
            h_c = CP.PropsSI('H', 'T', T_c, 'D', rho_c, fluid) / 1e3

            Td    = np.append(Td, T_c)
            s_liq = np.append(s_liq, s_c)
            s_vap = np.append(s_vap, s_c)
            h_liq = np.append(h_liq, h_c)
            h_vap = np.append(h_vap, h_c)

            # Indices dans self.p, self.T, self.h, self.s :
            # 0: state 1 | 1: state 2 | 2: state 2* | 3: state 3 | 4: state 4 | 5: state 5 | 6: state 6
            state_labels = ['1', '2', '2*', '3', '4', '5', '6']

            # Échangeurs isobares tracés point par point (suivent les paliers de changement de phase)
            segs_isobar = [(1, 2), (2, 3), (3, 4), (5, 6), (6, 0)]
            # Machines (pompe 1->2 et turbine 4->5) tracées en segments droits
            segs_line   = [(0, 1), (4, 5)]

            def draw_cycle(ax, kind):
                # Tracés isobares (discrétisation en enthalpie)
                for idx_a, idx_b in segs_isobar:
                    p_iso = self.p[idx_a]
                    hh = np.linspace(self.h[idx_a], self.h[idx_b], 80)
                    ss = [CP.PropsSI('S', 'P', p_iso, 'H', hi, fluid) / 1e3 for hi in hh]
                    if kind == 'T':
                        yy = [CP.PropsSI('T', 'P', p_iso, 'H', hi, fluid) - 273.15 for hi in hh]
                    else:
                        yy = hh / 1e3
                    ax.plot(ss, yy, 'k-', lw=1.5)

                # Tracés machines (pompe et turbine)
                for idx_a, idx_b in segs_line:
                    if kind == 'T':
                        ya, yb = self.T[idx_a] - 273.15, self.T[idx_b] - 273.15
                    else:
                        ya, yb = self.h[idx_a] / 1e3, self.h[idx_b] / 1e3
                    ax.plot([self.s[idx_a] / 1e3, self.s[idx_b] / 1e3], [ya, yb], 'k-', lw=1.5)

                # Ligne pointillée pour le régénérateur (échange interne 5->6 vers 2*->3)
                if kind == 'T':
                    ax.plot([self.s[2]/1e3, self.s[6]/1e3], [self.T[2]-273.15, self.T[6]-273.15], 'g:', lw=1.0)
                    ax.plot([self.s[3]/1e3, self.s[5]/1e3], [self.T[3]-273.15, self.T[5]-273.15], 'g:', lw=1.0)

                # Points et annotations des 7 états
                for i, label in enumerate(state_labels):
                    yi = self.T[i] - 273.15 if kind == 'T' else self.h[i] / 1e3
                    ax.plot(self.s[i] / 1e3, yi, 'ro', ms=5, zorder=5)
                    # Décalage léger pour éviter que 1 et 2 ne se chevauchent
                    offset = (-10, -10) if label == '1' else ((-12, 5) if label == '2' else (5, 4))
                    ax.annotate(label, (self.s[i] / 1e3, yi), textcoords='offset points',
                                xytext=offset, fontsize=9, fontweight='bold')

                ax.set_xlabel('s [kJ/kg/K]')
                ax.grid(True, linestyle='--', alpha=0.6)

            # (1) Diagramme T-s
            self.fig_Ts, ax = plt.subplots(figsize=(8, 6))
            ax.plot(s_liq, Td - 273.15, 'b-', lw=1.0, label='Saturation curve')
            ax.plot(s_vap, Td - 273.15, 'b-', lw=1.0)
            draw_cycle(ax, 'T')
            ax.set_ylabel('T [°C]')
            ax.set_title('T-s diagram - Micro-CHP ORC (R1233zd(E))')
            plt.tight_layout()

            # (2) Diagramme h-s
            self.fig_hs, ax = plt.subplots(figsize=(8, 6))
            ax.plot(s_liq, h_liq, 'b-', lw=1.0)
            ax.plot(s_vap, h_vap, 'b-', lw=1.0)
            draw_cycle(ax, 'h')
            ax.set_ylabel('h [kJ/kg]')
            ax.set_title('h-s diagram - Micro-CHP ORC (R1233zd(E))')
            plt.tight_layout()

            # (3) Camembert énergétique (en kW)
            names_en = ['Electrical power', 'Mechanical losses', 'Condenser heat', 'Alternator losses', 'Water pump losses']
            vals_en  = [self.P_e, self.loss_mec, self.loss_conden, self.loss_alternator, self.loss_water_pump]
            self.fig_pie_en, ax = plt.subplots(figsize=(7, 6))
            ax.pie(vals_en,
                   labels=[f"{n}\n{v/1e3:.2f} kW" for n, v in zip(names_en, vals_en)],
                   autopct='%1.1f%%', startangle=90)
            ax.set_title(f'Energy balance : total input = {self.Q_I/1e3:.2f} kW')

            # (4) Camembert exergétique (en kW)
            names_ex = ['Electrical power', 'Heat exergy (E_Q)', 'Evap + Preheater', 'Mechanical losses',
                        'Condenser', 'Alternator losses', 'Water pump losses', 'Rotor losses', 'Regenerator']
            vals_ex  = [self.P_e, self.E_Q, self.loss_heatex, self.loss_mec,
                        self.loss_condex, self.loss_alternator, self.loss_water_pump, self.loss_rotex, self.loss_regex]
            self.fig_pie_ex, ax = plt.subplots(figsize=(7, 6))
            ax.pie(vals_ex,
                   labels=[f"{n}\n{v/1e3:.2f} kW" for n, v in zip(names_ex, vals_ex)],
                   autopct='%1.1f%%', startangle=90)
            ax.set_title(f'Exergy balance : total input = {self.E_I/1e3:.2f} kW')

            self.FIG = self.fig_pie_en, self.fig_pie_ex, self.fig_Ts, self.fig_hs
        else:
            self.FIG = None, None, None, None