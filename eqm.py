"""Equilibrio CO2 + H2 -> CH3OH (R1) y RWGS (R2) con Peng-Robinson y Mbatha.
Especies: 0 CO2, 1 H2, 2 CO, 3 CH3OH, 4 H2O.
Convencion: K adimensional referida a p0 = 1 bar; Q con actividades a_i = f_i/p0.
"""
import numpy as np
from scipy.optimize import least_squares, brentq

R = 8.314462618
SP = ["CO2", "H2", "CO", "CH3OH", "H2O"]
# Tc (K), Pc (Pa), omega  (valores tipo base DWSIM/ChemSep)
TC = np.array([304.21, 33.19, 132.92, 512.64, 647.14])
PC = np.array([73.83e5, 13.13e5, 34.99e5, 80.92e5, 220.64e5])
OM = np.array([0.2236, -0.215993, 0.048, 0.565831, 0.344])
KIJ = np.zeros((5, 5))
for (i, j, v) in [(1, 2, 0.0919), (1, 0, -0.1622), (0, 3, 0.022), (0, 4, -0.12155), (3, 4, -0.0778)]:
    KIJ[i, j] = KIJ[j, i] = v
NU = np.array([[-1, -3, 0, 1, 1],    # R1
               [-1, -1, 1, 0, 1]])   # R2
A_EL = np.array([[1, 0, 1, 1, 0],    # C
                 [0, 2, 0, 4, 2],    # H
                 [2, 0, 1, 1, 1]])   # O
F_S11 = np.array([2249.1470, 13063.8202, 202.4590, 38.4376, 8.0921])
P0 = 1e5  # Pa


def logK_mbatha(T):
    l1 = 15.0921 + 1581.7 / T - 8.7639 * np.log10(T) + 2.1105e-3 * T - 1.9303e-7 * T**2
    l2 = 1.2777 - 2167.0 / T + 0.5194 * np.log10(T) - 1.037e-3 * T + 2.331e-7 * T**2
    return l1 * np.log(10), l2 * np.log(10)


def logK_graaf(T):
    return (3066.0 / T - 10.592) * np.log(10)


def pr_params(T):
    kap = 0.37464 + 1.54226 * OM - 0.26992 * OM**2
    alpha = (1 + kap * (1 - np.sqrt(T / TC)))**2
    a = 0.45724 * R**2 * TC**2 / PC * alpha
    b = 0.07780 * R * TC / PC
    return a, b


def pr_roots(T, P, y):
    a, b = pr_params(T)
    aij = np.sqrt(np.outer(a, a)) * (1 - KIJ)
    am = y @ aij @ y
    bm = y @ b
    A = am * P / (R * T)**2
    B = bm * P / (R * T)
    c = [1, -(1 - B), A - 3 * B**2 - 2 * B, -(A * B - B**2 - B**3)]
    r = np.roots(c)
    r = np.sort(r[np.abs(r.imag) < 1e-10].real)
    r = r[r > B]
    return r, A, B, aij, am, b, bm


def ln_phi(T, P, y, root="vapor"):
    r, A, B, aij, am, b, bm = pr_roots(T, P, y)
    Z = r.max() if root == "vapor" else r.min()
    s2 = np.sqrt(2)
    t = 2 * (aij @ y) / am - b / bm
    lnphi = (b / bm * (Z - 1) - np.log(Z - B)
             - A / (2 * s2 * B) * t * np.log((Z + (1 + s2) * B) / (Z + (1 - s2) * B)))
    return lnphi, Z, len(r)


def outlet(xi, F0=F_S11):
    return F0 + NU.T @ xi


def ln_QK(xi, T, P, ideal=False, K=None, F0=F_S11):
    F = outlet(xi, F0)
    y = F / F.sum()
    lnphi = np.zeros(5) if ideal else ln_phi(T, P, y)[0]
    lnf = np.log(y) + lnphi + np.log(P / P0)  # ln(a_i), a_i = f_i/p0
    lnK = logK_mbatha(T) if K is None else K
    return NU @ lnf - np.array(lnK)


def solve_eq(T, P, ideal=False, K=None, F0=F_S11, guesses=None, seed=None, n_random=0):
    xmax1 = min(F0[0], F0[1] / 3)
    def feas(x):
        return np.all(outlet(x, F0) > 0)
    starts = guesses or [[0.3 * xmax1, 0.0], [0.5 * xmax1, -0.01 * F0[2]], [0.2 * xmax1, 0.01 * F0[0]]]
    rng = np.random.default_rng(seed)
    starts = list(starts) + [list(rng.uniform([-F0[3], -F0[2]], [xmax1, F0[0]])) for _ in range(n_random)]
    sols, rejected = [], []
    lb = [-F0[3] + 1e-9, -F0[2] + 1e-9]
    ub = [xmax1 - 1e-9, F0[0] - 1e-9]
    for x0 in starts:
        if not feas(np.array(x0)):
            rejected.append((x0, "estimacion inicial fuera del dominio (algun F<=0)"))
            continue
        try:
            s = least_squares(lambda x: ln_QK(x, T, P, ideal, K, F0) if feas(x) else np.full(2, 1e3),
                              x0, bounds=(lb, ub), xtol=1e-15, ftol=1e-15, gtol=1e-15, max_nfev=2000)
        except Exception as e:
            rejected.append((x0, str(e)))
            continue
        res = np.abs(ln_QK(s.x, T, P, ideal, K, F0)).max()
        if res < 1e-8 and feas(s.x):
            sols.append((s.x, res))
        else:
            rejected.append((x0, f"residuo {res:.2e}"))
    return sols, rejected


def atom_residual(F0, F):
    return A_EL @ (F - F0)


if __name__ == "__main__":
    T = 523.15
    for P in [69.5]:
        sols, rej = solve_eq(T, P * 1e5)
        x = sols[0][0]
        F = outlet(x)
        print(P, x, F, 100 * (F_S11[0] - F[0]) / F_S11[0], atom_residual(F_S11, F))
        y = F / F.sum()
        print(np.exp(ln_phi(T, P * 1e5, y)[0]))
    # phi at DWSIM outlet composition (Tabla 7)
    Fd = np.array([1271.3, 10019.2, 155.6, 1061.6, 997.6])
    print("phi DWSIM-out", np.exp(ln_phi(T, 69.5e5, Fd / Fd.sum())[0]))
