import numpy as np
from scipy.integrate import solve_ivp
from water import P2,T2,rho2,y2,v2,V2
from parametres import CdW, gamma,R_M,A_out,Vb,Pa,rho_atm,g,Cd,Surface,mb


###### - Pression #########

def P_t(t):
    c2 = np.sqrt(gamma*R_M*T2)
    tau = Vb/(A_out*c2)*(2/(gamma-1))*((gamma+1)/2)**((gamma+1)/(2*(gamma-1)))
    x = np.maximum(1+(t/tau),0.0)
    P = P2*(x)**(2*gamma/(1-gamma)) 
    return P

P_trans = Pa * ((gamma + 1)/2)**(gamma/(gamma - 1))

P_beta = Pa * (1.03 + 0.021*gamma)
 ############################

######## Force de Poussée ###########

def F_thrust(t):
    Pt = P_t(t)
    if Pt <= P_trans:
        return 0
    Pterm = 2*P_t(t)*(2/(gamma+1))**(1/(gamma-1))
    return A_out*Pterm - A_out*Pa

##########################################

def dv_dt(t,y,v):
    Fthr = F_thrust(t)
    Fdrag = (1/2)*rho_atm*Cd*Surface*v*abs(v)
    mtot = mb 

    return (Fthr - Fdrag)/mtot - g

########################################

### Résolution numérique de l'EDO #######

def rhs (t, W):
    y, v = W
    dydt = v
    dvdt = dv_dt(t, y, v)
    return [dydt, dvdt]

def event_exit_choked(t,W):
    return P_t(t) - P_beta

event_exit_choked.terminal = True   
event_exit_choked.direction = -1


W0 = [y2, v2]  # conditions initiales [position, vitesse]
t_span = (0, 2.0)  # intervalle de temps pour la simulation

sol = solve_ivp(
    rhs,
    t_span,
    W0,
    method='RK45',
    dense_output=True,
    events=event_exit_choked,
    atol=1e-9,
    max_step=1e-3,

)

t = sol.t
F = np.array([F_thrust(ti) for ti in t])
y = sol.y[0]
v = sol.y[1]

# export for main
t_air = t
F_air = F
###########################################

####### Conditions finales de la phase air ##########
v3 = v[-1]  # vitesse de la fusée à la fin de la phase air
y3 = y[-1]  # position de la fusée à la fin de la phase air
I_air = np.trapz(F,t)
###############################################

def info_air():
    print("Conditions à la fin de la phase air :")
    print("Altitude de la fusée : {:.2f} m".format(y3))
    print("Vitesse de la fusée : {:.2f} m/s".format(v3))
###############################################

c2 = np.sqrt(gamma*R_M*T2)
tau = Vb/(A_out*c2)*(2/(gamma-1))*((gamma+1)/2)**((gamma+1)/(2*(gamma-1)))


