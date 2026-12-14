"""Genera todas las tablas/figuras/CSV del suplemento (corrida R1-R? identificadas)."""
import json, platform, sys
import numpy as np, pandas as pd, scipy
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import eqm, thermo, kin
from eqm import F_S11, NU, A_EL, outlet, ln_phi, solve_eq, logK_mbatha, logK_graaf, ln_QK

OUT = "out"
import os; os.makedirs(OUT, exist_ok=True)
T = 523.15
res = {}

# ---------- A. Equilibrio base -------------
cases = {
    "Mbatha_PR": dict(ideal=False, K=None), "Mbatha_ideal": dict(ideal=True, K=None),
    "Graaf_PR": dict(ideal=False, K=(logK_graaf(T), logK_mbatha(T)[1])),
    "Graaf_ideal": dict(ideal=True, K=(logK_graaf(T), logK_mbatha(T)[1])),
    "Kstd_PR": dict(ideal=False, K=(thermo.lnK(0, T), thermo.lnK(1, T))),
    "Kstd_ideal": dict(ideal=True, K=(thermo.lnK(0, T), thermo.lnK(1, T))),
}
rows = []
for name, c in cases.items():
    sols, _ = solve_eq(T, 69.5e5, **c)
    x = sols[0][0]
    F = outlet(x)
    rows.append(dict(caso=name, xi1=x[0], xi2=x[1], **{f"F_{s}": F[k] for k, s in enumerate(eqm.SP)},
                     X_CO2=100 * (F_S11[0] - F[0]) / F_S11[0],
                     res_lnQK=sols[0][1], **{f"R_{e}": v for e, v in zip("CHO", A_EL @ (F - F_S11))}))
eqA = pd.DataFrame(rows)
eqA.to_csv(f"{OUT}/A_equilibrio_6995bar.csv", index=False, float_format="%.10g")
res["A"] = eqA

# DWSIM archivada (Tabla 7) y salidas de Python: extensiones y cierre F = F0 + nu xi
Fd = np.array([1271.3, 10019.2, 155.6, 1061.6, 997.6])
xi_d = np.array([Fd[3] - F_S11[3], Fd[2] - F_S11[2]])
Fd_pred = outlet(xi_d)
res["dwsim_xi"] = xi_d
res["dwsim_species_gap"] = Fd - Fd_pred

# ---------- B. Multiarranque ----------
rng = np.random.default_rng(20261211)
xmax1 = min(F_S11[0], F_S11[1] / 3)
box = rng.uniform([0, -F_S11[2]], [xmax1, F_S11[0]], size=(60, 2))
inf_reason = []
feasible = []
for x0 in box:
    F = outlet(x0)
    neg = [eqm.SP[k] for k in range(5) if F[k] <= 0]
    if neg:
        inf_reason.append(",".join(neg))
    else:
        feasible.append(x0)
sols, rej = solve_eq(T, 69.5e5, guesses=[list(x) for x in feasible])
Xs = np.array([100 * (F_S11[0] - outlet(s[0])[0]) / F_S11[0] for s in sols])
res["B"] = dict(n=60, infeasible=len(inf_reason), reasons=pd.Series(inf_reason).value_counts().to_dict(),
                converged=len(sols), rejected_after=len(rej), Xmin=Xs.min(), Xmax=Xs.max(),
                spread=Xs.max() - Xs.min(), MeOH=outlet(sols[0][0])[3], seed=20261211)
pd.DataFrame([dict(x0_xi1=b[0], x0_xi2=b[1], factible=(not any(outlet(b) <= 0))) for b in box]).to_csv(
    f"{OUT}/B_multiarranque_estimaciones.csv", index=False)


# ---------- C. Barrido de presion + estabilidad de fase ----------
def tpd_stability(T, P, z):
    """Prueba del plano tangente (Michelsen) con fases de prueba tipo liquido y vapor (Wilson)."""
    lnphi_z = ln_phi(T, P, z)[0]
    d = np.log(z) + lnphi_z
    Kw = eqm.PC / P * np.exp(5.373 * (1 + eqm.OM) * (1 - eqm.TC / T))
    tm_min = np.inf
    for W in (z / Kw, z * Kw):
        for root in ("liquid", "vapor"):
            Wt = W.copy()
            for _ in range(500):
                y = Wt / Wt.sum()
                lp = ln_phi(T, P, y, root)[0]
                Wn = np.exp(d - lp)
                if np.max(np.abs(np.log(Wn) - np.log(Wt))) < 1e-12:
                    Wt = Wn
                    break
                Wt = Wn
            y = Wt / Wt.sum()
            tm = 1 + np.sum(Wt * (np.log(Wt) + ln_phi(T, P, y, root)[0] - d - 1))
            tm_min = min(tm_min, tm)
    return tm_min


rows = []
for P in [5, 20, 50, 60, 69.5, 77, 80]:
    for ideal in (False, True):
        sols, rej = solve_eq(T, P * 1e5, ideal=ideal, seed=1, n_random=20)
        xs = np.array([s[0] for s in sols])
        x = xs[0]
        F = outlet(x)
        y = F / F.sum()
        lp, Z, nroots = ln_phi(T, P * 1e5, y)
        phi = np.exp(lp)
        fac = phi[3] * phi[4] / (phi[0] * phi[1]**3)
        qk = np.exp(ln_QK(x, T, P * 1e5, ideal))
        rows.append(dict(P_bar=P, modelo="ideal" if ideal else "PR", xi1=x[0], xi2=x[1],
                         X_CO2=100 * (F_S11[0] - F[0]) / F_S11[0], X_MeOH=100 * x[0] / F_S11[0],
                         X_CO=100 * x[1] / F_S11[0], F_CH3OH=F[3],
                         QK1=qk[0], QK2=qk[1], factor_phi=fac if not ideal else 1.0, Z=Z,
                         raices_cubica=nroots, tpd_min=tpd_stability(T, P * 1e5, y),
                         sol_distintas=int(np.unique(np.round(xs, 6), axis=0).shape[0]),
                         n_conv=len(sols), n_rech=len(rej),
                         **{f"R_{e}": v for e, v in zip("CHO", A_EL @ (F - F_S11))}))
sweep = pd.DataFrame(rows)
sweep.to_csv(f"{OUT}/C_barrido_presion.csv", index=False, float_format="%.10g")
res["C"] = sweep

# ---------- D. K y Q de la salida archivada ----------
phi_paper = dict(M=0.890781, W=0.883829, CO2=0.964215, H2=1.027194)
yd = Fd / Fd.sum()
P = 69.5
Q1_app = yd[3] * yd[4] / (yd[0] * yd[1]**3 * P**2)
Q2_app = yd[2] * yd[4] / (yd[0] * yd[1])
phid = np.exp(ln_phi(T, P * 1e5, yd)[0])
Q1_cor = Q1_app * phid[3] * phid[4] / (phid[0] * phid[1]**3)
Q2_cor = Q2_app * phid[2] * phid[4] / (phid[0] * phid[1])
Kt = pd.DataFrame([
    dict(fuente="Datos estandar + Cp(T) [Poling]", K1=np.exp(thermo.lnK(0, T)), K2=np.exp(thermo.lnK(1, T))),
    dict(fuente="Mbatha [3]", K1=np.exp(logK_mbatha(T)[0]), K2=np.exp(logK_mbatha(T)[1])),
    dict(fuente="Graaf [4]", K1=np.exp(logK_graaf(T)), K2=np.nan),
    dict(fuente="Q aparente salida archivada DWSIM", K1=Q1_app, K2=Q2_app),
    dict(fuente="Q corregido (PR) salida archivada DWSIM", K1=Q1_cor, K2=Q2_cor),
])
K0 = Kt.iloc[0]
Kt["lnQ_K0_1"] = np.log(Kt.K1 / K0.K1)
Kt["lnQ_K0_2"] = np.log(Kt.K2 / K0.K2)
Kt.to_csv(f"{OUT}/D_constantes.csv", index=False, float_format="%.6g")
res["D"] = Kt
res["phid"] = phid
# K vs T
KT = pd.DataFrame([dict(T_C=t, Kstd=np.exp(thermo.lnK(0, t + 273.15)), Mbatha=np.exp(logK_mbatha(t + 273.15)[0]),
                        Graaf=np.exp(logK_graaf(t + 273.15)), K2std=np.exp(thermo.lnK(1, t + 273.15)),
                        K2Mbatha=np.exp(logK_mbatha(t + 273.15)[1])) for t in [220, 230, 240, 250, 260]])
KT.to_csv(f"{OUT}/D_K_vs_T.csv", index=False, float_format="%.6g")
res["KT"] = KT
# Prueba de unidades: Q1 invariante bar -> Pa con p0
y0 = F_S11 / F_S11.sum()
Qbar = (y0[3] * 69.5) * (y0[4] * 69.5) / ((y0[0] * 69.5) * (y0[1] * 69.5)**3) * 1.0**2
Qpa = (y0[3] * 69.5e5 / 1e5) * (y0[4] * 69.5e5 / 1e5) / ((y0[0] * 69.5e5 / 1e5) * (y0[1] * 69.5e5 / 1e5)**3)
xe = eqA.loc[eqA.caso == "Mbatha_PR", ["xi1", "xi2"]].values[0]
Fe = outlet(xe); ye = Fe / Fe.sum()
_, Eeq, _ = kin.rates(Fe, T, 69.5e5, fug="PR")
res["units"] = dict(Qbar=Qbar, Qpa=Qpa, rel=abs(Qbar - Qpa) / Qbar, E_eq=Eeq,
                    K1Pa=np.exp(logK_mbatha(T)[0]) / 1e10)

# ---------- E. Reactor cinetico ----------
runs = {}
runs["K1-6000"] = kin.run(6000)
runs["K2-22859"] = kin.run(22859)
runs["K3-6000-CpT"] = kin.run(6000, cp_mode="CpT")
runs["K4-6000-PR"] = kin.run(6000, fug="PR")
runs["K5-22859-PR"] = kin.run(22859, fug="PR")
conv = {}
for tol in [(1e-6, 1e-9), (1e-8, 1e-12), (1e-10, 1e-14)]:
    o = kin.run(6000, rtol=tol[0], atol=tol[1])
    conv[tol] = (o["X_MeOH"], o["X_CO"], o["Tmax"], o["Tout"], o["nfev"])
res["conv"] = conv
# energia consistente: entalpias Hf + int Cp(T)
from scipy.integrate import quad
def Hstream(F, Tk):
    Hj = thermo.HF + np.array([quad(lambda t: thermo.cp(t)[j], 298.15, Tk)[0] for j in range(5)])
    return F @ Hj
krows = []
for name, o in runs.items():
    Fin, Fout = o["Ft"], o["F"][:, -1]
    dH_true = Hstream(Fout, o["T"][-1]) - Hstream(Fin, o["T"][0])
    krows.append(dict(corrida=name, N=o["N"], X_MeOH=o["X_MeOH"], X_CO=o["X_CO"], X_tot=o["X_tot"],
                      xi1_tubo=o["xi"][0], xi2_tubo=o["xi"][1],
                      Tmax=o["Tmax"], zmax=o["zmax"], Tout=o["Tout"], Pout=o["Pout"],
                      QK1=o["QK"][0], QK2=o["QK"][1], QK1_PR=o["QK_PR"][0], QK2_PR=o["QK_PR"][1],
                      QK1_id=o["QK_id"][0], QK2_id=o["QK_id"][1],
                      Qgen_W_tubo=o["qgen"], Qret_W_tubo=o["qret"], dH_cons_W_tubo=dH_true,
                      res_energia_cons=(dH_true + o["qret"]) / o["qret"],
                      mcat_t=o["mcat"] / 1000, vstd=o["vstd"],
                      **{f"R_{e}": v for e, v in zip("CHO", o["atoms"])}))
kt = pd.DataFrame(krows)
kt.to_csv(f"{OUT}/E_reactor_cinetico.csv", index=False, float_format="%.10g")
res["E"] = kt
o = runs["K1-6000"]
prof = pd.DataFrame(dict(z_m=o["z"], T_C=o["T"] - 273.15, P_bar=o["P"] / 1e5,
                         X_CO2=100 * (o["Ft"][0] - o["F"][0]) / o["Ft"][0],
                         r1=o["r"][0], r2=o["r"][1], E1=o["E"][0], E2=o["E"][1],
                         qgen_Wm=kin.RHOB * kin.AREA * (-kin.DH_CONST @ o["r"]),
                         qret_Wm=np.pi * kin.D * kin.U * (o["T"] - 523.15)))
prof.to_csv(f"{OUT}/E_perfiles_K1.csv", index=False, float_format="%.8g")
res["prof"] = prof

# Cierre interno de energia del modelo (integracion fina con estados acumulados)
from scipy.integrate import solve_ivp
def energy_closure(ghsv, cp_mode):
    Nt, _ = kin.n_tubes(F_S11.sum(), ghsv)
    Ft = F_S11 / Nt
    base = kin.make_rhs(523.15, "ideal", cp_mode)
    def rhs(z, x):
        d = base(z, x[:7])
        F, Tk, P = x[:5], x[5], x[6]
        r, _, _ = kin.rates(F, Tk, P)
        dHv = kin.DH_CONST if cp_mode == "const" else np.array([thermo.dH(0, Tk), thermo.dH(1, Tk)])
        cpv = kin.CP_CONST if cp_mode == "const" else thermo.cp(Tk)
        return np.concatenate([d, [kin.RHOB * kin.AREA * np.sum(-dHv * r), np.pi * kin.D * kin.U * (Tk - 523.15),
                                   np.sum(F * cpv) * d[5]]])
    s = solve_ivp(rhs, (0, kin.L), np.concatenate([Ft, [523.15, 69.5e5, 0, 0, 0]]), method="Radau",
                  rtol=1e-10, atol=1e-12)
    qg, qr, hs = s.y[7, -1], s.y[8, -1], s.y[9, -1]
    return qg, qr, hs, (hs + qr - qg) / qg, Nt
res["energy"] = {k: energy_closure(*k) for k in [(6000, "const"), (22859, "const"), (6000, "CpT")]}

# ---------- Figuras ----------
plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans"})
fig, ax = plt.subplots(2, 2, figsize=(6.6, 4.6), sharex=True)
z = prof.z_m
ax[0, 0].plot(z, prof.T_C, color="#c0392b"); ax[0, 0].set_ylabel("T (°C)")
ax0b = ax[0, 0].twinx(); ax0b.plot(z, prof.X_CO2, color="#2c3e50", ls="--"); ax0b.set_ylabel("X CO₂ (%)")
ax[0, 1].plot(z, prof.qgen_Wm / 1e3, label="generado"); ax[0, 1].plot(z, prof.qret_Wm / 1e3, label="retirado")
ax[0, 1].set_ylabel("Calor (kW/m por tubo)"); ax[0, 1].legend(frameon=False)
ax[1, 0].semilogy(z, np.abs(prof.r1), label="|r₁|"); ax[1, 0].semilogy(z, np.abs(prof.r2), label="|r₂|")
ax[1, 0].set_ylabel("mol/(kg·s)"); ax[1, 0].legend(frameon=False); ax[1, 0].set_xlabel("z (m)")
ax[1, 1].plot(z, prof.E1, label="E₁"); ax[1, 1].plot(z, prof.E2, label="E₂"); ax[1, 1].axhline(0, color="grey", lw=0.5)
ax[1, 1].set_ylabel("E (–)"); ax[1, 1].legend(frameon=False); ax[1, 1].set_xlabel("z (m)")
for a in ax.flat: a.set_xlim(0, 7.022)
fig.tight_layout(); fig.savefig(f"{OUT}/fig_perfiles.png", dpi=300)

fig, ax = plt.subplots(figsize=(4.2, 2.6))
for m, st in (("PR", "-o"), ("ideal", "--s")):
    d = sweep[sweep.modelo == m]
    ax.plot(d.P_bar, d.X_CO2, st, ms=3, label=m)
ax.set_xlabel("P (bar)"); ax.set_ylabel("X CO₂ equilibrio (%)"); ax.legend(frameon=False)
fig.tight_layout(); fig.savefig(f"{OUT}/fig_barrido.png", dpi=300)

meta = dict(python=sys.version.split()[0], numpy=np.__version__, scipy=scipy.__version__,
            pandas=pd.__version__, chemicals=thermo.chemicals.__version__, platform=platform.platform())
json.dump(meta, open(f"{OUT}/versiones.json", "w"), indent=1)

pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
for k, v in res.items():
    print("=====", k); print(v)
