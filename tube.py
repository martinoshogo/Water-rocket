import numpy as np
from parametres import P0,V_init,A_TO,gamma,Pa,L_T,m_a0,R_M,A_TI,g,mb,rho_w,V_w0

m_tot = mb + rho_w*V_w0 + m_a0

def v_tube(z): #vitesse de la fusée durant la phase tube en fonction de z
    frac1 = P0*V_init/m_tot
    frac2 = ((1+(z*A_TO)/V_init)**(1-gamma)-1)/(1-gamma)
    frac3 = (A_TO*Pa*z)/m_tot
    v = np.sqrt(2*(frac1*frac2-frac3-g*z))
    return v

### Conditions finales de la phase tube ####
P1 = P0*(V_init/(V_init+L_T*(A_TO-A_TI)))**gamma #pression de l'air dans le réservoir à la sortie du tube
V1 = V_init + L_T*(A_TO - A_TI) #volume de l'air dans le réservoir à la sortie du tube
T1 = P1*V1/(m_a0*R_M) #température de l'air dans le réservoir à la sortie du tube
rho1 = P1/(R_M*T1) #masse volumique de l'air dans le réservoir à la sortie du tube
y1 = L_T #position de la fusée à la sortie du tube
v1 = v_tube(y1) #vitesse de la fusée à la sortie du tube
###########################################

def info_tube():
    print("Conditions à la sortie du tube :")
    print("Pression dans le réservoir : {:.2f} Pa".format(P1))
    print("Volume de l'air dans le réservoir : {:.6f} m³".format(V1))
    print("Température de l'air dans le réservoir : {:.2f} K".format(T1))
    print("Masse volumique de l'air dans le réservoir : {:.2f} kg/m³".format(rho1))
    print("Altitude de la fusée : {:.2f} m".format(y1))
    print("Vitesse de la fusée : {:.2f} m/s".format(v1))