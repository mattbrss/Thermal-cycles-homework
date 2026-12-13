"""
LELME2150 - Thermal cycles
Homework 5 - Micro-CHP (ORC régénératif)

Test code for your function

Group 02 - B. Matthieu and D. Loïc
"""

#
#===IMPORT PACKAGES============================================================
#

import os
import sys
import matplotlib.pyplot as plt
HW5 = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HW5)

from micro_chp_group_02 import micro_chp, K

Q_heat = 14e3                 # [W] chaleur à fournir à l'eau de chauffage

params = {'fluide':       'R1233zd(E)',
          'T_ev':         120 + K,
          'dt_sh':        10,
          'T_ref':        15 + K,
          'p_ref':        100e3,
          'T_cd_in':      45 + K,
          'T_cd_out':     55 + K,
          'T_steam':      150 + K,
          'p_W':          2e5,
          'eta_s':        0.734,
          'eta_mec':      0.87,
          'eta_pump':     0.85,
          'eta_elme':     0.8,
          'w_water_pump': 45,
          'T_pinch_cd':   5,
          'T_pinch_rec':  5,
          'T_pinch_ev':   10,
          'regenerateur': True,
          'T_max':        135 + K,
          'PR_max':       4.85,
          'p_ev_max':     25e5,
          'p_cd_min':     1e5,
          'frac_pcrit':   0.9,
          'eta_gen':      0.89,
          'heures_an':    2000,
          'U_hx':         2000,
          }

inputs = Q_heat

my_CHP = micro_chp(inputs, params, True)     # True : evaluate() affiche les résultats
my_CHP.evaluate()

print("\n--- Dimensionnement ---")
my_CHP.sizing()
print("\n--- Cogénération ---")
my_CHP.print_chp()

# Show charts
my_CHP.plot_TQ()
my_CHP.plot_balances()
plt.show()
