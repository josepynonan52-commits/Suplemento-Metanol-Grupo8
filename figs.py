import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image, ImageDraw, ImageFont

OUT = "out"
plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans", "axes.grid": True, "grid.alpha": 0.3})
C = dict(mb="#1f77b4", gr="#2ca02c", st="#9467bd", dw="#7f7f7f", id="#ff7f0e", red="#d62728")
KT = pd.read_csv(f"{OUT}/D_K_vs_T.csv")
SW = pd.read_csv(f"{OUT}/C_barrido_presion.csv")
A = pd.read_csv(f"{OUT}/A_equilibrio_6995bar.csv").set_index("caso")
Q1ap, Q1co = 3.1275e-5, 3.1275e-5 * 0.7534

# Figura 3
fig, ax = plt.subplots(2, 1, figsize=(3.1, 3.7))
ax[0].plot(KT.T_C, KT.Mbatha * 1e5, "-o", ms=3, color=C["mb"], label="Mbatha [3]")
ax[0].plot(KT.T_C, KT.Graaf * 1e5, "--s", ms=3, color=C["gr"], label="Graaf [4, 14]")
ax[0].plot(KT.T_C, KT.Kstd * 1e5, ":^", ms=3, color=C["st"], label="Datos estándar, Cp(T)")
ax[0].plot([250], [Q1ap * 1e5], "x", color=C["dw"], ms=6, label="Q aparente DWSIM*")
ax[0].plot([250], [Q1co * 1e5], "D", mfc="none", color=C["dw"], ms=5, label="Q corregido DWSIM*")
ax[0].set_xlabel("T (°C)"); ax[0].set_ylabel("K° o Q (×10⁻⁵)"); ax[0].legend(fontsize=6, frameon=False)
for m, st, col in (("PR", "-o", C["mb"]), ("ideal", "--s", C["id"])):
    d = SW[SW.modelo == m]
    ax[1].plot(d.P_bar, d.X_CO2, st, ms=3, color=col, label="Peng-Robinson" if m == "PR" else "Gas ideal")
ax[1].set_xlabel("P (bar)"); ax[1].set_ylabel("X CO₂ equilibrio (%)"); ax[1].legend(fontsize=6, frameon=False)
fig.text(0.01, 0.005, "*Salida archivada no conservativa; solo diagnóstico.", fontsize=5.5)
fig.tight_layout(rect=(0, 0.02, 1, 1)); fig.savefig(f"{OUT}/fig3.png", dpi=300)

# Figura 4
fig, ax = plt.subplots(2, 1, figsize=(3.1, 3.7))
lab = ["Graaf", "Mbatha", "Datos\nestándar", "Q ap.\nDWSIM*", "Q corr.\nDWSIM*"]
val = [KT.Graaf[3], KT.Mbatha[3], KT.Kstd[3], Q1ap, Q1co]
cols = [C["gr"], C["mb"], C["st"], "white", "white"]
b = ax[0].bar(lab, np.array(val) * 1e5, color=cols, edgecolor="k", lw=0.5)
for k in (3, 4): b[k].set_hatch("///")
ax[0].set_ylabel("K° o Q a 250 °C (×10⁻⁵)"); ax[0].tick_params(axis="x", labelsize=6.5)
cases = [("Graaf", "Graaf"), ("Mbatha", "Mbatha"), ("Datos\nestándar", "Kstd")]
x = np.arange(3)
ax[1].bar(x - 0.2, [A.loc[f"{c}_PR", "X_CO2"] for _, c in cases], 0.4, color=C["mb"], label="Peng-Robinson")
ax[1].bar(x + 0.2, [A.loc[f"{c}_ideal", "X_CO2"] for _, c in cases], 0.4, color=C["id"], label="Gas ideal")
ax[1].set_xticks(x, [c for c, _ in cases]); ax[1].set_ylabel("X CO₂ (%)"); ax[1].set_ylim(0, 50)
ax[1].legend(fontsize=6, frameon=False, loc="lower right")
fig.text(0.01, 0.005, "*Salida archivada no conservativa; solo diagnóstico.", fontsize=5.5)
fig.tight_layout(rect=(0, 0.02, 1, 1)); fig.savefig(f"{OUT}/fig4.png", dpi=300)

# Figura 5
sp = ["CO₂", "H₂", "CO", "CH₃OH", "H₂O"]
col = A.loc["Mbatha_PR", ["F_CO2", "F_H2", "F_CO", "F_CH3OH", "F_H2O"]].values
dw = [1271.3, 10019.2, 155.6, 1061.6, 997.6]
fig, ax = plt.subplots(figsize=(3.1, 2.07))
x = np.arange(5)
ax.bar(x - 0.2, col, 0.4, color=C["mb"], label="Python (Mbatha, PR)")
ax.bar(x + 0.2, dw, 0.4, color="white", edgecolor=C["dw"], hatch="///", label="DWSIM archivada*")
ax.set_yscale("log"); ax.set_xticks(x, sp); ax.set_ylabel("Flujo de salida (mol/s)")
ax.legend(fontsize=6, frameon=False)
fig.text(0.01, 0.005, "*No cierra el balance elemental; contraste descriptivo.", fontsize=5.5)
fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig(f"{OUT}/fig5.png", dpi=300)

# Figura 7
E = pd.read_csv(f"{OUT}/E_reactor_cinetico.csv").set_index("corrida")
rows = [("Equilibrio, Mbatha + PR", A.loc["Mbatha_PR", "X_CO2"], "calc"),
        ("Equilibrio, datos estándar + PR", A.loc["Kstd_PR", "X_CO2"], "calc"),
        ("Equilibrio, Mbatha + ideal", A.loc["Mbatha_ideal", "X_CO2"], "calc"),
        ("Equilibrio, Graaf + ideal", A.loc["Graaf_ideal", "X_CO2"], "calc"),
        ("Cinético Python (6000 h⁻¹)", E.loc["K1-6000", "X_tot"], "calc"),
        ("DWSIM Gibbs, archivada*", 43.48, "diag"),
        ("DWSIM conversión (impuesta)", 31.0, "imp")]
fig, ax = plt.subplots(figsize=(3.1, 2.3))
for k, (n, v, t) in enumerate(rows[::-1]):
    if t == "calc":
        ax.barh(k, v, color=C["mb"])
    elif t == "diag":
        ax.barh(k, v, color="white", edgecolor=C["dw"], hatch="xxx")
    else:
        ax.barh(k, v, color="white", edgecolor="k", hatch="///")
    ax.text(v + 0.6, k, f"{v:.2f}".replace(".", ","), va="center", fontsize=6.5)
ax.set_yticks(range(len(rows)), [r[0] for r in rows[::-1]], fontsize=6.5)
ax.set_xlim(0, 52); ax.set_xlabel("Conversión de CO₂ (%)")
ax.grid(axis="y", visible=False)
fig.text(0.01, 0.005, "/// valor impuesto · xxx salida no conservativa (diagnóstico)", fontsize=5.5)
fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig(f"{OUT}/fig7.png", dpi=300)

# Figura 6 (perfiles) a ancho de pagina
P = pd.read_csv(f"{OUT}/E_perfiles_K1.csv")
fig, ax = plt.subplots(1, 4, figsize=(7.0, 2.1))
z = P.z_m
ax[0].plot(z, P.T_C, color=C["red"]); ax[0].set_ylabel("T (°C)", color=C["red"])
a2 = ax[0].twinx(); a2.plot(z, P.X_CO2, "--", color="k"); a2.set_ylabel("X CO₂ (%)"); a2.grid(False)
ax[0].set_title("a) Temperatura y conversión", fontsize=7)
ax[1].plot(z, P.qgen_Wm / 1e3, color=C["red"], label="generado")
ax[1].plot(z, P.qret_Wm / 1e3, color=C["mb"], label="retirado")
ax[1].set_yscale("log"); ax[1].set_ylabel("kW/m por tubo"); ax[1].legend(fontsize=6, frameon=False)
ax[1].set_title("b) Calor", fontsize=7)
ax[2].plot(z, P.r1, color=C["mb"], label="r₁")
ax[2].plot(z, P.r2, color=C["id"], label="r₂"); ax[2].axhline(0, color="grey", lw=0.5)
ax[2].set_yscale("symlog", linthresh=1e-4); ax[2].set_ylabel("mol/(kg·s)"); ax[2].legend(fontsize=6, frameon=False)
ax[2].set_title("c) Velocidades", fontsize=7)
ax[3].plot(z, P.E1, color=C["mb"], label="E₁"); ax[3].plot(z, P.E2, color=C["id"], label="E₂")
ax[3].axhline(0, color="grey", lw=0.5); ax[3].set_ylabel("E (–)"); ax[3].legend(fontsize=6, frameon=False)
ax[3].set_title("d) Desequilibrio", fontsize=7)
for a in ax:
    a.set_xlabel("z (m)"); a.set_xlim(0, 7.022)
fig.tight_layout(); fig.savefig(f"{OUT}/fig6.png", dpi=300)

# Figura 1 anotada
im = Image.open("../un/word/media/2.png").convert("RGB")
dr = ImageDraw.Draw(im)
x0, y0, x1, y1 = 568, 186, 840, 382
for i in range(x0, x1, 14):
    dr.line([(i, y0), (min(i + 8, x1), y0)], fill=(214, 39, 40), width=3)
    dr.line([(i, y1), (min(i + 8, x1), y1)], fill=(214, 39, 40), width=3)
for j in range(y0, y1, 14):
    dr.line([(x0, j), (x0, min(j + 8, y1))], fill=(214, 39, 40), width=3)
    dr.line([(x1, j), (x1, min(j + 8, y1))], fill=(214, 39, 40), width=3)
try:
    f = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 15)
except Exception:
    f = ImageFont.load_default()
dr.text((x0 + 92, y0 - 19), "Frontera del estudio (reactor)", fill=(214, 39, 40), font=f)
im.save(f"{OUT}/fig1.png")
