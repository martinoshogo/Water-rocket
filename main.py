import numpy as np
from scipy.integrate import solve_ivp
from tube import info_tube
from parametres import g,rho_w,rho_atm,Pa,R_M,gamma,Cd,Surface,mb,Vb,A_out,At,Pg,V_w0
from water import info_water, y2, v2, I_water, t_water, F_water, Fnet, P2, T2, rho2,V2
from air_sub import y3, v3, I_air, t_air, F_air, m_air, u_air, W0_air, Pe_air
import matplotlib.pyplot as plt
from air_sub3 import rho_tank, zeta_from_u
import os



###### Accelération #######
def dv_dt(t,y,v):
    Fdrag = (1/2)*rho_atm*Cd*Surface*v*abs(v)
    mtot = mb # masse totale de la fusée
    return  - Fdrag/mtot - g

###### Ballistique #######
def rhs(t,W):
    y , v = W
    dydt = v
    dvdt = dv_dt(t,y,v)
    return [dydt, dvdt]

### Résolution numérique de l'EDO #######
W0 = [y3,v3]
t_span = (0, 10)

sol = solve_ivp(rhs, t_span, W0, max_step=0.01)

t = sol.t
y = sol.y[0]
v = sol.y[1]

### Résultats finales ###
y_max = np.max(y)
idx_max = np.argmax(y)
t_at_max = t[idx_max]


print("Altitude maximale atteinte : {:.2f} m".format(y_max))
print("Temps Ã  l'altitude maximale : {:.2f} s".format(t_at_max))
print("Impulsion totale eau : {:.2f} Ns".format(I_water))
print("Impulsion totale air : {:.2f} Ns".format(I_air))
print ("Impulsion totale : {:.2f} Ns".format( I_water + I_air))


# Build thrust vs time by concatenating hammer + water + air phases
t_water_global =  t_water
t_air_global = t_water_global[-1] + t_air

t_all = np.concatenate([ t_water_global, t_air_global])
F_all = np.concatenate([ Fnet, F_air])
F_all = np.maximum(F_all, 0)  # clip to zero for better matching thrust-stand data

out_path = os.path.join(os.path.dirname(__file__), f"Poussée_{Pg}bar_{V_w0*1e6}mL.csv")
data = np.column_stack([t_all, F_all])
np.savetxt(out_path, data, delimiter=",", header="t (s),Force (N)", comments="")

print(f"CSV saved: {out_path}")




