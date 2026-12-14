"""K° de datos estandar: dHf, S° (298,15 K) y Cp(T) de Poling (polinomio Cp/R)."""
import numpy as np
import chemicals
from chemicals import heat_capacity as h
from scipy.integrate import quad

CAS = ["124-38-9", "1333-74-0", "630-08-0", "67-56-1", "7732-18-5"]
SP = ["CO2", "H2", "CO", "CH3OH", "H2O"]
R = 8.314462618
T0 = 298.15
HF = np.array([chemicals.Hfg(c) for c in CAS])
S0 = np.array([chemicals.S0g(c) for c in CAS])
COEF = [h.Cp_data_Poling.loc[c, ["a0", "a1", "a2", "a3", "a4"]].values.astype(float) for c in CAS]
NU = np.array([[-1, -3, 0, 1, 1], [-1, -1, 1, 0, 1]])


def cp(T):
    return np.array([R * np.polyval(c[::-1], T) for c in COEF])


def dH(i, T):
    return NU[i] @ HF + quad(lambda t: NU[i] @ cp(t), T0, T)[0]


def dS(i, T):
    return NU[i] @ S0 + quad(lambda t: NU[i] @ cp(t) / t, T0, T)[0]


def lnK(i, T, const_cp=None):
    if const_cp is None:
        return -(dH(i, T) - T * dS(i, T)) / (R * T)
    dcp = NU[i] @ const_cp
    H = NU[i] @ HF + dcp * (T - T0)
    S = NU[i] @ S0 + dcp * np.log(T / T0)
    return -(H - T * S) / (R * T)


if __name__ == "__main__":
    from eqm import logK_mbatha, logK_graaf
    print(chemicals.__version__)
    for k, s in enumerate(SP):
        print(s, HF[k], S0[k], cp(298.15)[k], cp(523.15)[k])
    for T in [493.15, 503.15, 513.15, 523.15, 533.15]:
        print(T - 273.15, np.exp(lnK(0, T)), np.exp(logK_mbatha(T)[0]), np.exp(logK_graaf(T)),
              np.exp(lnK(1, T)), np.exp(logK_mbatha(T)[1]), dH(0, T), dH(1, T))
