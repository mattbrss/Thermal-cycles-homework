#
#===IMPORT PACKAGES============================================================
#

import os
import sys
import matplotlib.pyplot as plt
HW4 = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HW4)

from microCHP_group_02 import microCHP

Q_heat = 14e3
T_ref           = 288.15
p_ref           = 1e+5
T_win           = 273.15+45
T_wout          = 273.15+55
T_hot_in       = 273.15+150
T_evap          = 273.15+120
T_superheater   = 273.15+130
eta_is_T        = 0.734
eta_i_P         = 0.85
eta_mec         = 0.87
eta_boiler      = 0.89
eta_alternator  = 0.8
pinch_evap          = 10
pinch_preheater    = 10
pinch_condenser     = 5
pinch_regenerator     = 5
fluid = 'R1233zd(E)'



inputs = Q_heat
params = {'T_ref':        T_ref,
          'p_ref':        p_ref,
          'T_evap':       T_evap,
          'T_superheater': T_superheater,
          'eta_is_T':     eta_is_T,
          'eta_i_P':      eta_i_P,
          'eta_mec':      eta_mec,
          'eta_boiler':      eta_boiler,
          'eta_alternator':      eta_alternator,
          'pinch_evap':          pinch_evap,
          'pinch_preheater':    pinch_preheater,
          'pinch_condenser':     pinch_condenser,
          'pinch_regenerator':     pinch_regenerator,
          'T_win':        T_win,
          'T_wout':       T_wout,
          'T_hot_in':     T_hot_in,
          'fluid':        fluid}

my_microCHP = microCHP(inputs, params, True)
my_microCHP.evaluate()
print(f"Flows rate : m_dot = {my_microCHP.m_dot:.3f} kg/s")
print(f"Efficiencies : eta_cyclen = {my_microCHP.eta_cyclen:.3f} | eta_cyclex = {my_microCHP.eta_cyclex:.3f} | eta_rotex = {my_microCHP.eta_rotex:.3f} | eta_chpen = {my_microCHP.eta_chpen:.3f} | eta_chpex = {my_microCHP.eta_chpex:.3f}")
print(f"Losses : loss_mec = {my_microCHP.loss_mec/1e3:.3f} kW | loss_conden = {my_microCHP.loss_conden/1e3:.3f} kW | loss_rotex = {my_microCHP.loss_rotex/1e3:.3f} kW | loss_condex = {my_microCHP.loss_condex/1e3:.3f} kW | loss_regex = {my_microCHP.loss_regex/1e3:.3f} kW")
print(f"Electrical power : P_e = {my_microCHP.P_e/1e3:.3f} kW | Q_II = {my_microCHP.Q_II/1e3:.3f} kW | E_II = {my_microCHP.E_II/1e3:.3f} kW")
print(f"Performance : PES = {my_microCHP.PES:.3f}")
state_names = ['1', '2', '2*', '3', '4', '5', '6']
print(f"{'State':>5} {'p [bar]':>12} {'T [K]':>12} {'T [°C]':>12} {'h [kJ/kg]':>12} {'s [kJ/kgK]':>12} {'x [-]':>10} {'e [kJ/kg]':>12}")
print("-" * 81)

for i, name in enumerate(state_names):
    p = my_microCHP.p[i]
    T = my_microCHP.T[i]
    T_celcius = T - 273.15
    h = my_microCHP.h[i]
    s = my_microCHP.s[i]
    x = my_microCHP.x[i]
    e = my_microCHP.e[i]

    print(f"{name:>5} {p/1e5:>12.4f} {T:>12.2f} {T_celcius:>12.2f} "
          f"{h/1e3:>12.2f} {s/1e3:>12.4f} "
          f"{x:>10.3f} {e/1e3:>12.2f}")

print("Closure :", my_microCHP.closure)
# print primary cycle data
print(f"Primary cycle data: Q_I = {my_microCHP.Q_I/1e3:.2f} kW, E_I = {my_microCHP.E_I/1e3:.2f} kW, W_dot_tot = {my_microCHP.W_dot_tot/1e3:.2f} kW, P_e = {my_microCHP.P_e/1e3:.2f} kW, Q_II = {my_microCHP.Q_II/1e3:.2f} kW, E_II = {my_microCHP.E_II/1e3:.2f} kW, E_Q = {my_microCHP.E_Q/1e3:.2f} kW")
print(f"Losses: loss_heatex = {my_microCHP.loss_heatex/1e3:.2f} kW, loss_mec = {my_microCHP.loss_mec/1e3:.2f} kW, loss_alternator = {my_microCHP.loss_alternator/1e3:.2f} kW, loss_conden = {my_microCHP.loss_conden/1e3:.2f} kW, loss_rotex = {my_microCHP.loss_rotex/1e3:.2f} kW, loss_condex = {my_microCHP.loss_condex/1e3:.2f} kW, loss_regex = {my_microCHP.loss_regex/1e3:.2f} kW, loss_water_pump = {my_microCHP.loss_water_pump/1e3:.2f} kW")
print(f"Efficiencies: eta_cyclen = {my_microCHP.eta_cyclen:.4f}, eta_cyclex = {my_microCHP.eta_cyclex:.4f}, eta_chpen = {my_microCHP.eta_chpen:.4f}, eta_chpex = {my_microCHP.eta_chpex:.4f}, eta_rotex = {my_microCHP.eta_rotex:.4f}, PES = {my_microCHP.PES:.4f}")
print(f"Mechanical power: W_dot_turb = {my_microCHP.W_dot_turb/1e3:.2f} kW, W_dot_pump = {my_microCHP.W_dot_pump/1e3:.2f} kW, W_dot_tot = {my_microCHP.W_dot_tot/1e3:.2f} kW, W_dot_shaft = {my_microCHP.W_dot_shaft/1e3:.2f} kW")
print(f"Exergy rates: E_dot_turb = {my_microCHP.E_dot_turb/1e3:.2f} kW, E_dot_pump = {my_microCHP.E_dot_pump/1e3:.2f} kW, E_dot_rot = {my_microCHP.E_dot_rot/1e3:.2f} kW, E_Q = {my_microCHP.E_Q/1e3:.2f} kW")
# print primary cycle temperatures in °C
print(f"Primary cycle temperatures: T_hot_in = {my_microCHP.T_hot_in-273.15:.2f} °C, T_hot_inter = {my_microCHP.T_hot_inter-273.15:.2f} °C, T_hot_out = {my_microCHP.T_hot_out-273.15:.2f} °C, T_1 = {my_microCHP.T_1-273.15:.2f} °C, T_2_star = {my_microCHP.T_2_star-273.15:.2f} °C")
plt.show()