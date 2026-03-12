import numpy as np
from scipy.integrate import solve_ivp
from tube import T1, rho1, y1,v1,P1,V1  # keep these if you still need them (or recompute later)
from parametres import A_out,At,Vb,V_w0,gamma,rho_w,rho_atm,Cd,Surface,mb,m_a0,Pa,g,R_M,CdW,H0,L_noz


# rename to your expected variable names


import numpy as np

def CdW_eff(H):
    return CdW

###### - fonction dans Bernoulli - ######
def B(H):
    return np.maximum((A_out*H)/At + L_noz,1e-8) 

def Vw(H):
    return At*H 

C = (1/2)*((A_out/At)**2-1)

def D(H):
    Vw0 = Vw(H0)
    num = np.maximum(Vb - Vw0, 1e-8)
    denom = np.maximum(Vb - Vw(H),1e-8)
    return (num/denom)**gamma
###########################################

###### Expression dérivé ###############


def dv_dt(t,H,v,u):

    Fthr = (CdW_eff(H)**2)*rho_w*A_out*u**2
    Fdrag = (1/2)*rho_atm*Cd*Surface*v*abs(v)
    Fint = rho_w*A_out*(H*CdW_eff(H)*du_dt(t,H,v,u) + (A_out/At)*(CdW_eff(H)**2)*u**2)
    mtot = mb + rho_w*Vw(H) + m_a0

    return (Fthr - Fdrag - Fint )/mtot - g

def du_dt(t,H,v,u):

    ### Forces ###
    Fthr = (CdW_eff(H)**2)*rho_w*A_out*u**2
    Fdrag = (1/2)*rho_atm*Cd*Surface*v*abs(v)
    mtot = mb + rho_w*Vw(H) + m_a0

    #### Expressions ###
    K = rho_w*A_out
    S = -(C*u**2)/B(H)-(D(H)*P1 - Pa)/(rho_w*B(H))-(g*H)/B(H)
    A = (Fthr - Fdrag)/ mtot - K*(A_out/At)*(CdW_eff(H)**2)*u**2/mtot -g
    beta = K*H/mtot

    return (S-(H*A)/B(H))/(1-(H*beta)/B(H))

def dH_dt(u,H):
    return   CdW_eff(H) * A_out * u / At
###########################################

####### Système d'équations différentielles ##########
def RHS(t,vec):
    y, H, v, u = vec
    dy = v
    dH = dH_dt(u,H)
    dv = dv_dt(t, H, v, u)
    du = du_dt(t, H, v, u)
    return [dy,dH, dv, du]

def event_water_empty(t, vec):
    y, H, v, u = vec
    return H - 0.009 # stop quand H atteint le diametre de la buse

event_water_empty.terminal = True
event_water_empty.direction = -1   # seulement si H diminue

u0 = 0
y0 = [y1,H0, v1, u0]  # conditions initiales à la sortie du tube

t_span = (0.0, 5.0)  

sol = solve_ivp(
    RHS,
    t_span,
    y0,
    method="RK45",
    events=event_water_empty,
    rtol=1e-7,
    atol=1e-9,
    max_step=1e-3
)

t = sol.t
y = sol.y[0]
H = sol.y[1]
v = sol.y[2]
u = sol.y[3]

###############################################
# after solve_ivp in water.py
m_wa =  m_a0 + rho_w * Vw(H)   # mass at each stored time

def m_w(t_query):
    return np.interp(t_query, t, m_wa)

# uses arrays t, H, v, u from solve_ivp
du_num = np.gradient(u, t)

# CdW aligned with each stored H(t)
CdW_t = CdW_eff(H)
Fthr = (CdW_t**2) * rho_w * A_out * u**2
Fint = rho_w * A_out * ( H * (CdW_t * du_num) + (A_out/At) * (CdW_t**2) * u**2 )

Fnet = Fthr - Fint - (m_w(t)+mb) * g

# export for main
t_water = t
F_water = Fthr





####### Conditions finales de la phase eau ##########
v2 = v[-1]  # vitesse de la fusée à la fin de la phase eau
y2 = y[-1]  # position de la fusée à la fin de la phase eau
V2 = Vb - At*H[-1] # volume d'air à la fin de la phase eau
P2 = P1*(V1/V2)**gamma  # pression de l'air à la fin de la phase eau
T2 = P2*V2/(m_a0*R_M) # température de l'air à la fin de la phase eau
rho2 = P2/(R_M*T2) # masse volumique de l'air à la fin de la phase eau
I_water = np.trapz(Fnet, t)
###############################################




def info_water():
    print("Conditions à la fin de la phase eau :")
    print("Pression dans le réservoir : {:.2f} Pa".format(P2))
    print("Volume de l'air dans le réservoir : {:.6f} m³".format(V2))
    print("Température de l'air dans le réservoir : {:.2f} K".format(T2))
    print("Masse volumique de l'air dans le réservoir : {:.2f} kg/m³".format(rho2))
    print("Altitude de la fusée : {:.2f} m".format(y2))
    print("Vitesse de la fusée : {:.2f} m/s".format(v2))
