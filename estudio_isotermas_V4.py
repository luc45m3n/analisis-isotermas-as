import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
from scipy.stats import norm
import matplotlib.pyplot as plt

plt.rcParams.update({"font.family": "serif", "font.size": 10})

# ═════════════ 1. CARGA Y PROMEDIO ═════════════
df = pd.read_csv("DatosIsotermas.csv", sep=";", comment="#")
df.columns = [c.strip().lower() for c in df.columns]
df["condicion"] = df["condicion"].str.lstrip("#")

niveles = df.groupby(["condicion", "replica"]).agg(
    Ce=("ce", "mean"),
    Qe=("qexp", "mean"),
    s_Qe=("qexp", "std"),
    n=("qexp", "size")
).reset_index()

# ═════════════ 2. MODELOS ═════════════
def langmuir(Ce, Qmax, KL):
    return Qmax * KL * Ce / (1 + KL * Ce)

def freundlich(Ce, Kf, n):
    return Kf * Ce**(1/n)

MODELOS = {
    "Langmuir":   dict(f=langmuir,   names=["Qmax", "KL"],
                       init=lambda s: [s["Qe"].max()*1.5, 1/s["Ce"].median()],
                       bounds_phys=lambda p: 0 < p[0] < 50 and 1e-6 < p[1] < 10),
    "Freundlich": dict(f=freundlich, names=["Kf", "n"],
                       init=lambda s: [s["Qe"].median(), 1.0],
                       bounds_phys=lambda p: 0 < p[0] < 10 and 0.5 < p[1] < 5),
}

# ═════════════ 3. AJUSTE + BOOTSTRAP PARAMÉTRICO ═════════════
resultados = {}
rng = np.random.default_rng(42)
N_BOOT = 5000

for cond in niveles["condicion"].unique():
    sub = niveles[niveles["condicion"] == cond].copy()
    resultados[cond] = {}
    
    for nombre, spec in MODELOS.items():
        try:
            popt, pcov = curve_fit(
                spec["f"], sub["Ce"], sub["Qe"],
                sigma=sub["s_Qe"], absolute_sigma=True,
                p0=spec["init"](sub),
                bounds=([1e-10]*len(spec["names"]), [np.inf]*len(spec["names"]))
            )
        except Exception as e:
            print(f"  {cond} / {nombre}: no convergió ({e})")
            continue
        
        # Verificar que pcov sea válida
        if pcov is None or not np.all(np.isfinite(pcov)):
            print(f"  ⚠ {cond} / {nombre}: covarianza no estimada")
            continue
        
        # Calcular residuos y RSS
        y_pred = spec["f"](sub["Ce"], *popt)
        residuos = sub["Qe"] - y_pred
        rss = np.sum(residuos**2)
        
        # Bootstrap paramétrico: simular nuevos datos desde el modelo + ruido
        params_boot = []
        for _ in range(N_BOOT):
            # Simular Qe nuevos: modelo + ruido normal con σ de cada punto
            Qe_sim = y_pred + rng.normal(0, sub["s_Qe"])
            
            # Filtrar valores no físicos
            if np.any(Qe_sim <= 0):
                continue
            
            try:
                p, _ = curve_fit(
                    spec["f"], sub["Ce"], Qe_sim,
                    sigma=sub["s_Qe"], absolute_sigma=True,
                    p0=popt,
                    bounds=([1e-10]*len(spec["names"]), [np.inf]*len(spec["names"]))
                )
                # Filtrar parámetros físicamente razonables
                if spec["bounds_phys"](p):
                    params_boot.append(p)
            except:
                pass
        
        if len(params_boot) < 500:
            print(f"  ⚠ {cond} / {nombre}: bootstrap inestable ({len(params_boot)}/{N_BOOT} válidos)")
            if len(params_boot) < 100:
                continue
        
        params_boot = np.array(params_boot)
        
        # Usar percentiles robustos (5% y 95%) si hay outliers en el bootstrap
        ic95 = np.percentile(params_boot, [2.5, 97.5], axis=0)
        
        # Calcular AICc
        n = len(sub)
        k = len(spec["names"])
        aicc = n * np.log(rss/n) + 2*k + (2*k*(k+1))/(n-k-1) if n > k+1 else np.inf
        
        resultados[cond][nombre] = {
            "popt": popt, "pcov": pcov,
            "boot": params_boot, "ic95": ic95,
            "aicc": aicc, "rss": rss,
            "residuos": residuos.values,
            "residuos_std": (residuos / sub["s_Qe"]).values,
            "boot_rate": len(params_boot) / N_BOOT
        }
        
        print(f"{cond} / {nombre}:")
        print(f"  AICc = {aicc:.2f}  |  Bootstrap: {len(params_boot)}/{N_BOOT} ({len(params_boot)/N_BOOT*100:.0f}%)")
        for nm, val, lo, hi in zip(spec["names"], popt, ic95[0], ic95[1]):
            print(f"  {nm:<6} = {val:.4g}   IC95% [{lo:.4g}, {hi:.4g}]")

# ═════════════ 4. SELECCIÓN POR AICc ═════════════
print("\n" + "="*70)
print("SELECCIÓN DE MODELOS POR AICc")
print("="*70)
ganadores = {}
for cond in resultados:
    print(f"\n{cond}:")
    modelos_ord = sorted(resultados[cond].items(), key=lambda x: x[1]["aicc"])
    aicc_min = modelos_ord[0][1]["aicc"]
    for nombre, r in modelos_ord:
        delta = r["aicc"] - aicc_min
        weight = np.exp(-0.5 * delta)
        marker = " ← GANADOR" if delta == 0 else ""
        print(f"  {nombre:<12} AICc={r['aicc']:8.2f}  Δ={delta:5.2f}  weight={weight:.3f}{marker}")
    ganadores[cond] = modelos_ord[0][0]

# ═════════════ 5. GRÁFICO ═════════════
conds = sorted(resultados.keys())
fig, axes = plt.subplots(2, len(conds), figsize=(6.5 * len(conds), 8.5),
                         squeeze=False, gridspec_kw={"height_ratios": [3, 1]})
pal = plt.cm.tab10(np.arange(len(conds)))

for j, cond in enumerate(conds):
    sub = niveles[niveles["condicion"] == cond]
    ind = df[df["condicion"] == cond]
    nombre = ganadores[cond]
    spec = MODELOS[nombre]
    r = resultados[cond][nombre]
    ax, axr = axes[0, j], axes[1, j]
    
    # Puntos individuales en gris
    ax.scatter(ind["ce"], ind["qexp"], color="0.7", s=25, alpha=0.5,
               zorder=1, label="Flacones individuales")
    
    # Puntos promediados con barras de error
    ax.errorbar(sub["Ce"], sub["Qe"], yerr=sub["s_Qe"],
                fmt="o", color=pal[j], ms=7, capsize=3, zorder=3,
                label="Niveles (media ± SD)")
    
    # Curva ajustada
    xg = np.linspace(0.3 * sub["Ce"].min(), 1.08 * sub["Ce"].max(), 300)
    y_g = spec["f"](xg, *r["popt"])
    ax.plot(xg, y_g, "-", color=pal[j], lw=2.2, zorder=4,
            label=f"{nombre} (AICc={r['aicc']:.1f})")
    
    # Banda de confianza del bootstrap
    if len(r["boot"]) >= 100:
        curvas_boot = np.array([spec["f"](xg, *p) for p in r["boot"]])
        clo, chi = np.percentile(curvas_boot, [2.5, 97.5], axis=0)
        ax.fill_between(xg, clo, chi, color=pal[j], alpha=0.25,
                        label="IC 95% curva")
    
    ax.set_title(f"{cond}  (n={len(sub)} niveles)", fontweight="bold")
    ax.set_ylabel(r"$q_e$ (µg/mg)")
    ax.grid(ls="--", alpha=0.4)
    ax.legend(fontsize=7.5, loc="lower right")
    
    # Residuos
    axr.axhline(0, color="k", lw=1)
    axr.axhline(2, color="r", ls=":", alpha=0.6)
    axr.axhline(-2, color="r", ls=":", alpha=0.6)
    axr.scatter(sub["Ce"], r["residuos_std"], color=pal[j], s=50, zorder=3)
    axr.set_xlabel(r"$C_e$ (µg/L)")
    axr.set_ylabel("residuo estandarizado")
    axr.grid(ls="--", alpha=0.4)

plt.tight_layout()
fn = "isotermas_bootstrap_parametrico.png"
plt.savefig(fn, dpi=300, bbox_inches="tight")
print(f"\n✓ Figura guardada: {fn}")
plt.show()