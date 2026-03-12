import numpy as np
########-Constantes Physiques-########
g = 9.81 # pesenteur
rho_w = 1000 # masse volumique eau
rho_atm = 1.225 # masse volumique air a pression atmospherique
Pa = 101325 # pression atmospherique
R_M = 287 # constante des gaz parfait pour l'air
gamma = 1.4 # coefficient adiabatique de l'air
#######################################

########-Constantes Fusée-########
mb = 0.482 # masse de la fusée vide
Vb = 0.00155 # volume du réservoir
Surface = 0.00684  # aire de référence fusée
Cd = 0.185 # coefficient de trainée
A_out = np.pi * (0.009/2)**2  # aire sortie buse
At = np.pi * (0.086/2)**2    # aire interne reservoir
CdW = 0.93 # coefficient de décharge de la buse
L_noz = 0.021 # longueur de la buse
###################################

########-Conditions Initiales-########
Pg = 5.0 # pression relative initiale 
P0 = Pg * Pa + Pa# pression initiale dans le réservoir
V_w0 = 0.000400 # volume initial d'eau dans le réservoir
m_w0 = V_w0 * rho_w # masse initiale d'eau dans le réservoir
T0 = 300.0 # température initiale de l'air dans le réservoir
m_a0 = (P0 * (Vb - V_w0)) / (R_M * T0) # masse initiale d'air dans le réservoir
H0 = V_w0 / At # hauteur initiale de l'interface eau-air
#######################################

########-Dimensions Tube-########
L_T = 0.21 # longueur du tube
A_TO = A_out # aire de sortie du tube
A_TI = np.pi*(0.008/2)**2 # aire interne du tube
V_init = Vb - V_w0 - L_T*(A_TO-A_TI) # volume initial d'air avec tube
###################################

N_wh = 60
L_wh = 0.25
a_wh = 500.0
t_wh = 0.015
A_wh = A_out
L_eq_wh = 0.10

