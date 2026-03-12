import numpy as np
from scipy.integrate import solve_ivp

from water import P2, T2, rho2, y2, v2, V2
from parametres import (
    gamma,
    R_M,
    A_out,
    Pa,
    rho_atm,
    g,
    Cd,
    Surface,
    mb,
    L_noz,
    Vb,
)

mu = 1.81e-5
Dout = 0.009
tau = 0.67


# ============================================================
# Tank thermodynamics
# ============================================================

def rho_tank(m):
    return m / Vb


def P_tank(m):
    return P2 * (m / (rho2 * Vb)) ** gamma


def T_tank(m):
    return T2 * (m / (rho2 * Vb)) ** (gamma - 1.0)


def m_tot(m):
    return mb + m


# ============================================================
# Nozzle / flow relations
# ============================================================

def c(T):
    return np.sqrt(gamma * R_M * T)


def Mach(u, T):
    a = c(T)
    if a <= 0.0:
        return 0.0
    return abs(u) / a


def P_out(Pt, u, Tt):
    M = Mach(u, Tt)
    P = Pt * (1.0 + 0.5 * (gamma - 1.0) * M**2) ** (-gamma / (gamma - 1.0))
    return max(P, Pa)


def T_out(Pt, Pe, Tt):
    return Tt * (Pe / Pt) ** ((gamma - 1.0) / gamma)


def rho_out(Pt, Pe, Tt):
    Te = T_out(Pt, Pe, Tt)
    return Pe / (R_M * Te)


def Reyn(u, rho):
    return rho * abs(u) * Dout / mu


def Lambda(Re):
    Re = max(Re, 1e-8)
    return (1.8 * np.log10(Re) - 1.5) ** (-2)


def zeta_from_u(u, rho):
    Re = Reyn(u, rho)
    lam = Lambda(Re)
    return 1.5 + tau + lam * (L_noz / Dout)


# ============================================================
# Lagged cache:
#   u_out(n) from Pe(n-1), zeta(n-1)
# ============================================================

subsonic_cache = {
    "Pe_last": None,
    "zeta_last": None,
    "u_last": None,
    "t_last": -np.inf,
}


def reset_subsonic_cache():
    subsonic_cache["Pe_last"] = None
    subsonic_cache["zeta_last"] = None
    subsonic_cache["u_last"] = None
    subsonic_cache["t_last"] = -np.inf


def predictor_state(Pt, rho_t):
    """
    Returns the lagged predictor values.
    First call:
        Pe = Pa
        zeta = zeta_from_u(-1.0, rho_t)
    """
    Pe_seed = subsonic_cache["Pe_last"]
    if Pe_seed is None:
        Pe_seed = Pa

    zeta_seed = subsonic_cache["zeta_last"]
    if zeta_seed is None:
        zeta_seed = zeta_from_u(-1.0, rho_t)

    Pe_seed = max(min(Pe_seed, Pt * (1.0 - 1e-12)), Pa)
    zeta_seed = max(zeta_seed, 1e-12)

    return Pe_seed, zeta_seed


def u_from_lagged_state(Pt, rho_t, Pe_prev, zeta_prev):
    """
    Explicit computation:
        u_out(n) from Pe(n-1), zeta(n-1)
    """
    if Pt <= Pa or rho_t <= 0.0:
        return 0.0

    Pe_prev = max(min(Pe_prev, Pt * (1.0 - 1e-12)), Pa)
    zeta_prev = max(zeta_prev, 1e-12)

    bracket = 1.0 - (Pe_prev / Pt) ** ((gamma - 1.0) / gamma)
    val = (2.0 * gamma / (zeta_prev * (gamma - 1.0))) * (Pt / rho_t) * bracket

    if val <= 0.0:
        return 0.0

    return -np.sqrt(val)


def update_subsonic_cache(Pt, Tt, m, u, t=None):
    """
    Update the saved values after computing u_out.
    """
    rho_t = rho_tank(m)

    if u == 0.0:
        Pe_new = Pa
        zeta_new = zeta_from_u(-1.0, max(rho_t, 1e-12))
    else:
        Pe_new = P_out(Pt, u, Tt)
        zeta_new = zeta_from_u(u, rho_t)

    if t is None or t >= subsonic_cache["t_last"]:
        subsonic_cache["Pe_last"] = Pe_new
        subsonic_cache["zeta_last"] = zeta_new
        subsonic_cache["u_last"] = u
        if t is not None:
            subsonic_cache["t_last"] = t


def u_out(Pt, Tt, m, t=None):
    """
    Lagged explicit model:
      - first call: Pe = Pa, default zeta
      - later calls: Pe(n) ~ Pe(n-1), zeta(n) ~ zeta(n-1)
    """
    rho_t = rho_tank(m)

    if Pt <= Pa or rho_t <= 0.0:
        return 0.0

    Pe_seed, zeta_seed = predictor_state(Pt, rho_t)
    u = u_from_lagged_state(Pt, rho_t, Pe_seed, zeta_seed)

    update_subsonic_cache(Pt, Tt, m, u, t=t)
    return u


# ============================================================
# Forces and ODE system
# ============================================================

def dm_dt(Pt, Tt, m, t=None):
    u = u_out(Pt, Tt, m, t=t)
    if u == 0.0:
        return 0.0

    Pe = P_out(Pt, u, Tt)
    rho_e = rho_out(Pt, Pe, Tt)
    return -rho_e * A_out * abs(u)


def Thrust(Pt, Tt, m, t=None):
    u = u_out(Pt, Tt, m, t=t)
    if u == 0.0:
        return 0.0

    Pe = P_out(Pt, u, Tt)
    rho_e = rho_out(Pt, Pe, Tt)
    return A_out * (Pe - Pa) + rho_e * A_out * u**2


def Drag(v):
    return 0.5 * rho_atm * Cd * Surface * v * abs(v)


def dv_dt(v, Pt, Tt, m, t=None):
    F_thrust = Thrust(Pt, Tt, m, t=t)
    F_drag = Drag(v)
    return (F_thrust - F_drag) / m_tot(m) - g


def rhs(t, W):
    y, v, m = W
    m = max(m, 1e-12)

    Pt = P_tank(m)
    Tt = T_tank(m)

    dydt = v
    dvdt = dv_dt(v, Pt, Tt, m, t=t)
    dmdt = dm_dt(Pt, Tt, m, t=t)

    return [dydt, dvdt, dmdt]


# ============================================================
# Events
# ============================================================

def event_pressure_equal_ambient(t, W):
    _, _, m = W
    m = max(m, 1e-12)
    return P_tank(m) - Pa


event_pressure_equal_ambient.terminal = True
event_pressure_equal_ambient.direction = -1


def event_no_gas_left(t, W):
    _, _, m = W
    return m - 1e-8


event_no_gas_left.terminal = True
event_no_gas_left.direction = -1


# ============================================================
# Initial conditions
# ============================================================

W0 = [y2, v2, rho2 * Vb]
t_span = (0.0, 5.0)

W0_air = W0
m0_air = W0[2]


# ============================================================
# Integration
# ============================================================

reset_subsonic_cache()

sol = solve_ivp(
    rhs,
    t_span,
    W0,
    events=[event_pressure_equal_ambient, event_no_gas_left],
    max_step=1e-3,
    rtol=1e-7,
    atol=1e-9,
)

t = sol.t
y = sol.y[0]
v = sol.y[1]
m = sol.y[2]

t_air = t
m_air = m


# ============================================================
# Reconstruct diagnostic arrays consistently
# ============================================================

reset_subsonic_cache()

Pt_air = np.array([P_tank(max(mi, 1e-12)) for mi in m])
Tt_air = np.array([T_tank(max(mi, 1e-12)) for mi in m])

u_air = np.array([
    u_out(P_tank(max(mi, 1e-12)), T_tank(max(mi, 1e-12)), max(mi, 1e-12), t=ti)
    for ti, mi in zip(t, m)
])

Pe_air = np.array([P_out(Pt, u, Tt) for Pt, u, Tt in zip(Pt_air, u_air, Tt_air)])
zeta_air = np.array([zeta_from_u(u, rho_tank(max(mi, 1e-12))) for u, mi in zip(u_air, m)])
Te_air = np.array([T_out(Pt, Pe, Tt) for Pt, Pe, Tt in zip(Pt_air, Pe_air, Tt_air)])
rhoe_air = np.array([rho_out(Pt, Pe, Tt) for Pt, Pe, Tt in zip(Pt_air, Pe_air, Tt_air)])

dm_air_dt = np.array([
    -rho_e * A_out * abs(u)
    for rho_e, u in zip(rhoe_air, u_air)
])

F_thrust_air = np.array([
    A_out * (Pe - Pa) + rho_e * A_out * u**2
    for Pe, rho_e, u in zip(Pe_air, rhoe_air, u_air)
])

F_net_air = np.array([
    Fth - Drag(vi) - m_tot(mi) * g
    for Fth, vi, mi in zip(F_thrust_air, v, m)
])

F_air = F_net_air

y3 = y[-1]
v3 = v[-1]
I_air = np.trapz(F_thrust_air, t)