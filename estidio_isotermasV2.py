#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Isotermas de adsorción As(V) - versión 2

Diferencias de fondo respecto a la versión anterior:
  1. Cada falcón (condicion, replica, Co) es UN punto independiente. No se agrupa
     por tolerancia ni se inventan SD (nada de fallbacks 1 % / 5 %).
  2. Incertidumbre MEDIDA por punto:
        - analítica: SEM de las lecturas FIASS del falcón (+ calibración + piso)
        - preparación: Co, masa y volumen, por propagación
     más UNA dispersión intrínseca sigma_int por (condición, modelo), estimada por
     máxima verosimilitud JUNTO con los parámetros.
  3. Qe = (Co - Ce)·V/m comparte Ce con el eje x. La varianza del residuo usa la
     varianza efectiva con esa correlación:
        r = Qe - f(Ce)  ->  Var(r) = (V/m + f')²·sCe² + (V/m)²·sCo² + términos de m y V
  4. AICc con verosimilitud real (k = parámetros + sigma_int): comparable entre
     modelos, a diferencia de forzar chi2/dof = 1 en cada uno.
  5. Bootstrap de PUNTOS (case resampling) refiteando todo, banda de confianza y de
     predicción, chequeo de identificabilidad y LOO-CV.
  6. Sin Qmax/DeltaG° "forzados": si el parámetro no es identificable se marca y se
     excluye de la selección. Remoción solo con aviso de extrapolación.
"""

import sys
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import minimize, brentq

warnings.filterwarnings("ignore", category=RuntimeWarning)

# ═════════════ CONFIGURACIÓN ═════════════
CSV_PATH = sys.argv[1] if len(sys.argv) > 1 else "DatosIsoterma-DI.csv"
OUT_PREFIX = "isotermas_v2"
MOSTRAR = True
B_BOOT = 300
SEED = 2026

# --- Incertidumbres de laboratorio: REEMPLAZAR por valores propios ---
REL_CAL_CE = 0.03     # incertidumbre relativa de la calibración FIASS (fracción de Ce)
S_CE_MIN   = 0.2      # µg/L, piso absoluto de Ce (cercano al LOD)
REL_CO     = 0.02     # incertidumbre relativa de Co (preparación del patrón)
S_MASA_MG  = 0.01     # mg, resolución/incertidumbre de la balanza
S_VOL_ML   = 0.03     # mL, incertidumbre del pipeteo de 25 mL

# --- Para la estimación de remoción (opcional) ---
CO_OBJETIVO_UGL = 10.0

plt.rcParams.update({"font.family": "serif", "font.size": 10})


# ═════════════ 1. MODELOS (cada parámetro estrictamente > 0, se ajusta en log) ═════════════
def langmuir(x, Qmax, KL):
    return Qmax * KL * x / (1 + KL * x)

def freundlich(x, Kf, n):
    return Kf * np.power(x, 1.0 / n)

def sips(x, Qmax, KL, n):
    z = KL * np.power(x, n)
    return Qmax * z / (1 + z)

def redlich_peterson(x, K, a, b):
    return K * x / (1 + a * np.power(x, b))


def _init_langmuir(d):  return [1.5 * d["Qe"].max(), 1.0 / np.median(d["Ce"])]
def _init_freundlich(d):
    p = np.polyfit(np.log(d["Ce"]), np.log(d["Qe"]), 1)
    n0 = np.clip(1.0 / max(p[0], 0.05), 0.6, 15)
    return [np.exp(p[1]), n0]
def _init_sips(d):      return [2.0 * d["Qe"].max(), 1.0 / np.median(d["Ce"]) ** 0.7, 0.7]
def _init_rp(d):        return [d["Qe"].max() / np.median(d["Ce"]), 0.01, 0.8]

MODELOS = {
    "Langmuir":         dict(f=langmuir,         names=["Qmax", "KL"],
                             lo=[1e-3, 1e-8],            hi=[1e3, 1e1],
                             init=_init_langmuir),
    "Freundlich":       dict(f=freundlich,       names=["Kf", "n"],
                             lo=[1e-8, 0.5],             hi=[1e3, 20.0],
                             init=_init_freundlich),
    "Sips":             dict(f=sips,             names=["Qmax", "KL", "n"],
                             lo=[1e-3, 1e-12, 0.2],      hi=[1e3, 1e2, 5.0],
                             init=_init_sips),
    "Redlich_Peterson": dict(f=redlich_peterson, names=["K_RP", "a_RP", "beta"],
                             lo=[1e-8, 1e-10, 0.05],     hi=[1e3, 1e4, 1.0],
                             init=_init_rp),
}


# ═════════════ 2. CARGA: UN PUNTO POR FALCÓN ═════════════
def cargar_puntos(csv_path):
    df = pd.read_csv(csv_path, sep=";", decimal=".", comment="#")
    df.columns = [c.strip().lower() for c in df.columns]
    need = ["co", "replica", "ce", "v_ml", "masa_mg"]
    falt = [c for c in need if c not in df.columns]
    if falt:
        raise ValueError(f"Faltan columnas en el CSV: {falt}")
    if "condicion" not in df.columns:
        df["condicion"] = "unica"

    g = (df.groupby(["condicion", "replica", "co"], as_index=False)
           .agg(Ce=("ce", "mean"), Ce_sd=("ce", "std"), n_lect=("ce", "count"),
                m=("masa_mg", "mean"), V_ml=("v_ml", "mean")))
    g = g.rename(columns={"co": "Co"})
    g["Ce_sem"] = (g["Ce_sd"] / np.sqrt(g["n_lect"])).fillna(0.0)   # medido, no inventado
    g["V"] = g["V_ml"] / 1000.0
    g["Qe"] = (g["Co"] - g["Ce"]) * g["V"] / g["m"]

    malos = g[(g["Ce"] <= 0) | (g["Qe"] <= 0)]
    if len(malos):
        print(f"\n[AVISO] {len(malos)} falcones descartados (Ce<=0 o Qe<=0). "
              "Descartarlos sesga la isoterma hacia arriba a bajo Ce; revisá cuáles son:")
        print(malos[["condicion", "replica", "Co", "Ce", "Qe"]].to_string(index=False))
    g = g[(g["Ce"] > 0) & (g["Qe"] > 0)].copy()

    g["sCe"] = np.sqrt(g["Ce_sem"] ** 2 + (REL_CAL_CE * g["Ce"]) ** 2 + S_CE_MIN ** 2)
    g["sCo"] = REL_CO * g["Co"]
    g["sm"] = S_MASA_MG
    g["sV"] = S_VOL_ML / 1000.0
    g = g.sort_values(["condicion", "Ce"]).reset_index(drop=True)

    print("\nPuntos independientes (falcones) por condición:")
    print(g.groupby("condicion").agg(n=("Ce", "size"), Ce_min=("Ce", "min"),
                                     Ce_max=("Ce", "max"), Qe_max=("Qe", "max"),
                                     lect_por_falcon=("n_lect", "mean")).round(3).to_string())
    return g


def pack(sub):
    return {k: sub[k].to_numpy(float) for k in ["Ce", "Qe", "Co", "m", "V", "sCe", "sCo", "sm", "sV"]}

def subset(d, idx):
    return {k: v[idx] for k, v in d.items()}


# ═════════════ 3. VEROSIMILITUD CON VARIANZA EFECTIVA ═════════════
def var_medida(f, th, d):
    """Varianza del residuo r = Qe - f(Ce) por incertidumbre de medición (sin sigma_int)."""
    x, h = d["Ce"], 1e-4
    fp = (f(x * (1 + h), *th) - f(x * (1 - h), *th)) / (2 * x * h)
    VM = d["V"] / d["m"]
    return ((VM + fp) ** 2 * d["sCe"] ** 2
            + VM ** 2 * d["sCo"] ** 2
            + (d["Qe"] * d["sm"] / d["m"]) ** 2
            + (d["Qe"] * d["sV"] / d["V"]) ** 2)

def nll(u, spec, d):
    th, s2 = np.exp(u[:-1]), np.exp(2 * u[-1])
    mu = spec["f"](d["Ce"], *th)
    v = var_medida(spec["f"], th, d) + s2
    if not (np.all(np.isfinite(mu)) and np.all(np.isfinite(v))) or np.any(v <= 0):
        return 1e12
    r = d["Qe"] - mu
    return 0.5 * np.sum(np.log(2 * np.pi * v) + r ** 2 / v)

def bounds_log(spec, d):
    lo = np.log(spec["lo"] + [1e-4])
    hi = np.log(spec["hi"] + [d["Qe"].max()])
    return lo, hi

def ajustar(spec, d, x0=None, n_rand=10, rng=None):
    lo, hi = bounds_log(spec, d)
    starts = []
    if x0 is not None:
        starts += [np.clip(u, lo, hi) for u in x0]
    else:
        try:
            ini = np.log(np.clip(spec["init"](d), spec["lo"], spec["hi"]))
            for s in (0.02, 0.1, 0.3):
                starts.append(np.append(ini, np.log(s * d["Qe"].max())))
        except Exception:
            pass
    rng = rng or np.random.default_rng(0)
    for _ in range(n_rand):
        starts.append(rng.uniform(lo, hi))
    best = None
    for u0 in starts:
        try:
            r = minimize(nll, u0, args=(spec, d), method="L-BFGS-B",
                         bounds=list(zip(lo, hi)), options=dict(maxiter=500))
        except Exception:
            continue
        if np.isfinite(r.fun) and r.fun < 1e11 and (best is None or r.fun < best.fun):
            best = r
    if best is None:
        return None
    u = best.x
    k = len(spec["names"]) + 1                       # parámetros + sigma_int
    n = len(d["Ce"])
    aicc = 2 * k + 2 * best.fun + (2 * k * (k + 1) / (n - k - 1) if n > k + 1 else np.inf)
    en_borde = [nm for nm, ui, a, b in zip(spec["names"], u[:-1], lo[:-1], hi[:-1])
                if min(ui - a, b - ui) < 0.02]
    th = np.exp(u[:-1])
    v = var_medida(spec["f"], th, d) + np.exp(2 * u[-1])
    return dict(u=u, th=th, s_int=float(np.exp(u[-1])), nll=float(best.fun), k=k, n=n,
                AICc=float(aicc), en_borde=en_borde,
                z=(d["Qe"] - spec["f"](d["Ce"], *th)) / np.sqrt(v))


def bootstrap_puntos(spec, d, fit, B, rng):
    """Remuestrea falcones con reposición y re-ajusta TODO (parámetros + sigma_int)."""
    n, out = len(d["Ce"]), []
    for _ in range(B):
        idx = rng.integers(0, n, n)
        if len(np.unique(idx)) < len(spec["names"]) + 2:
            continue
        f = ajustar(spec, subset(d, idx), x0=[fit["u"]], n_rand=0, rng=rng)
        if f is not None:
            out.append(f["u"])
    return np.array(out)


def loo_rmse(spec, d, fit, rng):
    n, err = len(d["Ce"]), []
    for i in range(n):
        idx = np.delete(np.arange(n), i)
        f = ajustar(spec, subset(d, idx), x0=[fit["u"]], n_rand=0, rng=rng)
        if f is None:
            return np.nan
        err.append(d["Qe"][i] - spec["f"](d["Ce"][i:i + 1], *f["th"])[0])
    return float(np.sqrt(np.mean(np.square(err))))


# ═════════════ 4. ANÁLISIS POR CONDICIÓN ═════════════
def ratio_ic(lo, hi):
    return hi / lo if lo > 0 else np.inf

def analizar_condicion(cond, d, rng):
    print(f"\n{'=' * 90}\n{cond}: {len(d['Ce'])} puntos independientes\n{'=' * 90}")
    res = {}
    for nombre, spec in MODELOS.items():
        k = len(spec["names"]) + 1
        if len(d["Ce"]) < k + 2:
            print(f"  {nombre:<17} omitido (pocos puntos para {k} parámetros)")
            continue
        fit = ajustar(spec, d, rng=rng)
        if fit is None:
            print(f"  {nombre:<17} no convergió")
            continue
        boot = bootstrap_puntos(spec, d, fit, B_BOOT, rng)
        fit["boot"] = boot
        fit["boot_ok"] = len(boot) / B_BOOT
        if len(boot) >= 30:
            lo, hi = np.percentile(np.exp(boot), [2.5, 97.5], axis=0)
            fit["ic"] = {nm: (lo[i], hi[i]) for i, nm in enumerate(spec["names"] + ["s_int"])}
        else:
            fit["ic"] = {}
        motivos = []
        if fit["en_borde"]:
            motivos.append(f"parámetro(s) en el límite: {fit['en_borde']}")
        for nm in spec["names"]:
            if nm in fit["ic"] and ratio_ic(*fit["ic"][nm]) > 50:
                motivos.append(f"IC de {nm} abarca >50x")
        if "Qmax" in spec["names"]:
            q = fit["th"][spec["names"].index("Qmax")]
            if q > 5 * d["Qe"].max():
                motivos.append(f"Qmax={q:.3g} >> Qe máx observado ({d['Qe'].max():.3g}): extrapolación")
        if len(boot) < 0.8 * B_BOOT:
            motivos.append(f"bootstrap solo convergió {fit['boot_ok']:.0%}")
        fit["motivos"] = motivos
        fit["ident"] = not motivos
        fit["loo"] = loo_rmse(spec, d, fit, rng)
        res[nombre] = fit
        print(f"  {nombre:<17} AICc={fit['AICc']:7.2f}  sigma_int={fit['s_int']:.3f}  "
              f"LOO-RMSE={fit['loo']:.3f}  {'OK' if fit['ident'] else 'NO IDENTIFICABLE'}")
    return res


def seleccionar(res):
    """Entre modelos identificables: ΔAICc<2 -> el de menos parámetros."""
    cand = {k: v for k, v in res.items() if v["ident"] and np.isfinite(v["AICc"])}
    if not cand:
        print("  [AVISO] ningún modelo es identificable; se elige por AICc sin filtro.")
        cand = {k: v for k, v in res.items() if np.isfinite(v["AICc"])}
    amin = min(v["AICc"] for v in cand.values())
    delta = {k: v["AICc"] - amin for k, v in cand.items()}
    w = np.exp(-0.5 * np.array(list(delta.values())))
    w = dict(zip(delta, w / w.sum()))
    equivalentes = [k for k, dl in delta.items() if dl < 2]
    ganador = min(equivalentes, key=lambda k: (len(MODELOS[k]["names"]), delta[k]))
    return ganador, delta, w, equivalentes


# ═════════════ 5. REPORTES ═════════════
def reportar(cond, res, ganador, delta, w, equivalentes):
    print(f"\n--- {cond}: tabla de comparación (σ_int estimado por ML en cada modelo) ---")
    print(f"{'Modelo':<18}{'k':<3}{'AICc':<9}{'ΔAICc':<8}{'peso':<7}{'LOO-RMSE':<10}{'σ_int':<8}{'ident.'}")
    for nm, r in sorted(res.items(), key=lambda kv: kv[1]["AICc"]):
        dl = f"{delta[nm]:.2f}" if nm in delta else "-"
        ww = f"{w[nm]:.2f}" if nm in w else "-"
        print(f"{nm:<18}{r['k']:<3}{r['AICc']:<9.2f}{dl:<8}{ww:<7}{r['loo']:<10.3f}{r['s_int']:<8.3f}"
              f"{'sí' if r['ident'] else 'NO'}")
        if r["motivos"]:
            print(f"{'':<18}-> " + "; ".join(r["motivos"]))
    print(f"\n  Estadísticamente equivalentes (ΔAICc<2): {equivalentes}")
    print(f"  Elegido por parsimonia: {ganador}")
    r, spec = res[ganador], MODELOS[ganador]
    print(f"  Parámetros de {ganador} (IC 95 % por bootstrap de puntos):")
    for i, nm in enumerate(spec["names"]):
        lo, hi = r["ic"].get(nm, (np.nan, np.nan))
        print(f"    {nm:<8} = {r['th'][i]:.4g}   [{lo:.4g}, {hi:.4g}]")
    lo, hi = r["ic"].get("s_int", (np.nan, np.nan))
    print(f"    sigma_int = {r['s_int']:.3g}   [{lo:.3g}, {hi:.3g}]  (dispersión extra más allá de la incertidumbre medida)")
    if ganador in ("Freundlich",):
        i = spec["names"].index("n")
        print(f"    1/n = {1 / r['th'][i]:.3f}  (<1: adsorción favorable)")
    if not any(k in spec["names"] for k in ("Qmax",)) or r["motivos"]:
        print("    Sin saturación identificable en el rango ensayado: no se reporta Qmax ni ΔG°.")


def remocion(d, res, ganador, nombre_cond, Co, dosis_mg_L):
    r, spec = res[ganador], MODELOS[ganador]
    f = spec["f"]

    def resolver(th):
        g = lambda ce: (Co - ce) / dosis_mg_L - f(np.array([ce]), *th)[0]
        return brentq(g, 1e-9, Co)

    try:
        ce = resolver(r["th"])
    except ValueError:
        print(f"  {nombre_cond}: sin raíz del balance de masa en [0, Co].")
        return
    ces = []
    for u in r["boot"][:200]:
        try:
            ces.append(resolver(np.exp(u[:-1])))
        except ValueError:
            pass
    lo, hi = np.percentile(ces, [2.5, 97.5]) if len(ces) > 20 else (np.nan, np.nan)
    extrap = "  [EXTRAPOLACIÓN: Ce_eq por debajo del menor Ce medido]" if ce < d["Ce"].min() else ""
    print(f"  {nombre_cond:<10} ({ganador}): Ce_eq={ce:.3g} µg/L [{lo:.3g}, {hi:.3g}]  "
          f"remoción={100 * (Co - ce) / Co:.1f} %{extrap}")


# ═════════════ 6. GRÁFICO ═════════════
def graficar(g, datos, resultados, ganadores, rng):
    conds = sorted(ganadores)
    fig, axes = plt.subplots(2, len(conds), figsize=(6.5 * len(conds), 8.5), squeeze=False,
                             gridspec_kw={"height_ratios": [3, 1]})
    pal = plt.cm.tab10(np.arange(len(conds)))
    for j, cond in enumerate(conds):
        d, res = datos[cond], resultados[cond]
        nm = ganadores[cond]
        spec, r = MODELOS[nm], res[nm]
        ax, axr = axes[0, j], axes[1, j]
        VM = d["V"] / d["m"]
        sQ = np.sqrt(VM ** 2 * (d["sCe"] ** 2 + d["sCo"] ** 2)
                     + (d["Qe"] * d["sm"] / d["m"]) ** 2 + (d["Qe"] * d["sV"] / d["V"]) ** 2)
        ax.errorbar(d["Ce"], d["Qe"], xerr=d["sCe"], yerr=sQ, fmt="o", ms=6, capsize=3,
                    color=pal[j], zorder=5, label="Datos (±1σ medida)")
        xg = np.linspace(0.3 * d["Ce"].min(), 1.08 * d["Ce"].max(), 300)
        B = r["boot"]
        if len(B) >= 30:
            curvas = np.array([spec["f"](xg, *np.exp(u[:-1])) for u in B])
            s_noise = np.sqrt(np.exp(2 * B[:, -1]) + np.median(sQ) ** 2)
            pred = curvas + rng.normal(0, 1, curvas.shape) * s_noise[:, None]
            plo, phi = np.percentile(pred, [2.5, 97.5], axis=0)
            clo, chi = np.percentile(curvas, [2.5, 97.5], axis=0)
            ax.fill_between(xg, plo, phi, color=pal[j], alpha=0.10, label="Predicción 95 % (incl. σ_int)")
            ax.fill_between(xg, clo, chi, color=pal[j], alpha=0.30, label="IC 95 % de la curva")
        ax.plot(xg, spec["f"](xg, *r["th"]), "-", color=pal[j], lw=2.2, label=f"{nm} (ganador)")
        for otro in res:
            if otro != nm and res[otro]["ident"] and res[otro]["AICc"] - r["AICc"] < 2:
                ax.plot(xg, MODELOS[otro]["f"](xg, *res[otro]["th"]), "--", lw=1.2, color="gray",
                        label=f"{otro} (ΔAICc<2)")
        ax.set_title(f"{cond}  (n={len(d['Ce'])}, σ_int={r['s_int']:.2f})", fontweight="bold")
        ax.set_ylabel(r"$q_e$ (µg/mg)")
        ax.grid(ls="--", alpha=.4)
        ax.legend(fontsize=7.5, loc="lower right")
        axr.axhline(0, color="k", lw=1)
        axr.axhline(2, color="r", ls=":"); axr.axhline(-2, color="r", ls=":")
        axr.scatter(d["Ce"], r["z"], color=pal[j])
        axr.set_xlabel(r"$C_e$ (µg/L)")
        axr.set_ylabel("residuo estandarizado")
        axr.grid(ls="--", alpha=.4)
    plt.tight_layout()
    fn = f"{OUT_PREFIX}_figura.png"
    plt.savefig(fn, dpi=300, bbox_inches="tight")
    print(f"\nFigura guardada: {fn}")
    if MOSTRAR:
        plt.show()
    plt.close("all")


# ═════════════ 7. MAIN ═════════════
def main():
    rng = np.random.default_rng(SEED)
    g = cargar_puntos(CSV_PATH)
    datos, resultados, ganadores, filas = {}, {}, {}, []
    for cond in sorted(g["condicion"].unique()):
        d = pack(g[g["condicion"] == cond])
        res = analizar_condicion(cond, d, rng)
        if not res:
            continue
        ganador, delta, w, eq = seleccionar(res)
        reportar(cond, res, ganador, delta, w, eq)
        datos[cond], resultados[cond], ganadores[cond] = d, res, ganador
        for nm, r in res.items():
            filas.append(dict(condicion=cond, modelo=nm, k=r["k"], AICc=r["AICc"],
                              dAICc=delta.get(nm, np.nan), peso=w.get(nm, np.nan),
                              LOO_RMSE=r["loo"], sigma_int=r["s_int"], identificable=r["ident"],
                              ganador=(nm == ganador),
                              params="; ".join(f"{n}={v:.4g}" for n, v in zip(MODELOS[nm]["names"], r["th"]))))
    pd.DataFrame(filas).to_csv(f"{OUT_PREFIX}_tabla.csv", index=False)
    print(f"\nTabla guardada: {OUT_PREFIX}_tabla.csv")

    graficar(g, datos, resultados, ganadores, rng)

    dosis = g["m"].mean() / g["V"].mean()      # mg/L
    print(f"\n{'=' * 90}\nRemoción estimada a Co={CO_OBJETIVO_UGL} µg/L, dosis={dosis:.1f} mg/L\n{'=' * 90}")
    for cond in ganadores:
        remocion(datos[cond], resultados[cond], ganadores[cond], cond, CO_OBJETIVO_UGL, dosis)

    print("\nNOTAS: (i) las incertidumbres de calibración, Co, masa y volumen son supuestos "
          "configurables arriba; (ii) con ~7-14 puntos por condición, las diferencias "
          "entre modelos suelen ser poco concluyentes: reportar ΔAICc, no solo el ganador.")


if __name__ == "__main__":
    main()