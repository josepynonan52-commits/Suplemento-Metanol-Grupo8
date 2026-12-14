"""Reactor multitubular 1D pseudohomogeneo con cinetica de Nestler et al. (2021).
Variables por tubo: F_j (mol/s), T (K), P (Pa).
Convencion: fugacidades en Pa en la cinetica; termino de equilibrio con actividades f/p0,
equivalentemente K1,Pa = K1°/p0^2 (Pa^-2), K2 adimensional (dnu = 0).
"""
import numpy as np
from scipy.integrate import solve_ivp
from eqm import logK_mbatha, NU, A_EL, F_S11, ln_phi
import thermo

R = 8.314462618
P0 = 1e5
MW = np.array([44.0095, 2.01588, 28.0101, 32.0419, 18.01528]) * 1e-3  # kg/mol
CP_CONST = np.array([45.0, 29.2, 29.8, 55.0, 35.0])
DH_CONST = np.array([-49.43e3, 41.12e3])
D, L, RHOB, U = 0.038, 7.022, 1132.0, 400.0
EPS, DP, MU = 0.40, 5e-3, 2e-5
AREA = np.pi * D**2 / 4
VTUBE = AREA * L
T_STD, P_STD = 273.15, 101325.0


def n_tubes(Ftot, ghsv):
    vdot_std = Ftot * R * T_STD / P_STD * 3600  # m3/h a 0 °C y 1 atm
    return vdot_std / (ghsv * VTUBE), vdot_std


def rates(F, T, P, fug="ideal", K1=None, K2=None):
    y = F / F.sum()
    if fug == "PR":
        phi = np.exp(ln_phi(T, P, y)[0])
    else:
        phi = np.ones(5)
    f = y * phi * P  # Pa
    fCO2, fH2, fCO, fM, fW = f
    k1 = 2.385e-5 * np.exp(-14709 / (R * T))
    k2 = 244.433 * np.exp(-53741 / (R * T))
    Ka = 1.440e-17 * np.exp(-570 / (R * T))
    Kb = 4.223e-6
    Kc = 6.407e-13 * np.exp(126843 / (R * T))
    lk1, lk2 = logK_mbatha(T)
    K1a = np.exp(lk1) if K1 is None else K1     # adimensional
    K2a = np.exp(lk2) if K2 is None else K2
    Q1 = (fM / P0) * (fW / P0) / ((fCO2 / P0) * (fH2 / P0)**3)
    Q2 = (fCO / P0) * (fW / P0) / ((fCO2 / P0) * (fH2 / P0))
    E1 = 1 - Q1 / K1a
    E2 = 1 - Q2 / K2a
    den = (1 + Ka * fCO + Kb * fCO2) * (fH2**0.5 + Kc * fW)
    r1 = k1 * Kb * fCO2 * fH2**1.5 * E1 / den
    r2 = k2 * Kb * fCO2 * fH2 * E2 / den
    return np.array([r1, r2]), np.array([E1, E2]), np.array([Q1 / K1a, Q2 / K2a])


def make_rhs(Tc, fug="ideal", cp_mode="const", ergun=True):
    def rhs(z, x):
        F, T, P = x[:5], x[5], x[6]
        r, _, _ = rates(F, T, P, fug)
        dF = RHOB * AREA * (NU.T @ r)
        if cp_mode == "const":
            cpv, dH = CP_CONST, DH_CONST
        else:
            cpv, dH = thermo.cp(T), np.array([thermo.dH(0, T), thermo.dH(1, T)])
        qgen = RHOB * AREA * np.sum(-dH * r)          # W/m
        qret = np.pi * D * U * (T - Tc)                # W/m (positivo = sale al refrigerante)
        dT = (qgen - qret) / np.sum(F * cpv)
        if ergun:
            Mmix = F @ MW / F.sum()
            rho = P * Mmix / (R * T)
            u = (F.sum() * R * T / P) / AREA           # velocidad superficial, m/s
            dP = -(150 * MU * (1 - EPS)**2 * u / (EPS**3 * DP**2) + 1.75 * (1 - EPS) * rho * u**2 / (EPS**3 * DP))
        else:
            dP = 0.0
        return np.concatenate([dF, [dT, dP]])
    return rhs


def run(ghsv=6000, F0=F_S11, T0=523.15, P0in=69.5e5, Tc=523.15, fug="ideal", cp_mode="const",
        rtol=1e-8, atol=1e-12, npts=1405, N=None):
    Nt, vstd = n_tubes(F0.sum(), ghsv)
    if N is None:
        N = Nt
    Ft = F0 / N
    zs = np.linspace(0, L, npts)
    sol = solve_ivp(make_rhs(Tc, fug, cp_mode), (0, L), np.concatenate([Ft, [T0, P0in]]),
                    method="Radau", rtol=rtol, atol=atol, t_eval=zs, dense_output=True)
    Fz, Tz, Pz = sol.y[:5], sol.y[5], sol.y[6]
    r = np.array([rates(Fz[:, k], Tz[k], Pz[k], fug)[0] for k in range(len(zs))]).T
    E = np.array([rates(Fz[:, k], Tz[k], Pz[k], fug)[1] for k in range(len(zs))]).T
    Fout = Fz[:, -1]
    xi = np.array([Fout[3] - Ft[3], Fout[2] - Ft[2]])
    # energia (por tubo)
    if cp_mode == "const":
        cpv = lambda T: CP_CONST
        dHf = lambda T: DH_CONST
    else:
        cpv = thermo.cp
        dHf = lambda T: np.array([thermo.dH(0, T), thermo.dH(1, T)])
    qret = np.trapezoid(np.pi * D * U * (Tz - Tc), zs)  # W por tubo
    qgen = np.trapezoid([RHOB * AREA * np.sum(-dHf(Tz[k]) * r[:, k]) for k in range(len(zs))], zs)
    sens = np.trapezoid([np.sum(Fz[:, k] * cpv(Tz[k])) * np.gradient(Tz, zs)[k] for k in range(len(zs))], zs)
    out = dict(N=N, Nt=Nt, vstd=vstd, z=zs, F=Fz, T=Tz, P=Pz, r=r, E=E, xi=xi, Ft=Ft,
               X_MeOH=100 * xi[0] / Ft[0], X_CO=100 * xi[1] / Ft[0], X_tot=100 * (Ft[0] - Fout[0]) / Ft[0],
               Tmax=Tz.max() - 273.15, zmax=zs[Tz.argmax()], Tout=Tz[-1] - 273.15, Pout=Pz[-1] / 1e5,
               qret=qret, qgen=qgen, sens=sens,
               atoms=A_EL @ (Fout - Ft), QK=rates(Fout, Tz[-1], Pz[-1], fug)[2],
               QK_PR=rates(Fout, Tz[-1], Pz[-1], "PR")[2], QK_id=rates(Fout, Tz[-1], Pz[-1], "ideal")[2],
               mcat=RHOB * VTUBE * N, nfev=sol.nfev, status=sol.status)
    return out


if __name__ == "__main__":
    o = run()
    print({k: o[k] for k in ["N", "X_MeOH", "X_CO", "X_tot", "Tmax", "zmax", "Tout", "Pout", "atoms", "QK", "qret", "qgen", "sens", "status"]})
