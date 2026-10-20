#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Isotermas de adsorción As(V) - versión con validación de supuestos
==================================================================
Estrategia:
  1. Ajustar todos los modelos
  2. Validar supuestos estadísticos de cada uno
  3. Descartar modelos que violen supuestos críticos
  4. Entre modelos válidos, seleccionar por AICc + parsimonia
  5. Interpretar cambios de modelo como efectos de matriz, no de mecanismo
"""

import sys
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import minimize, brentq
from scipy.linalg import solve_triangular
from scipy.stats import shapiro, jarque_bera, f as fdist

warnings.filterwarnings("ignore", category=RuntimeWarning)

# ═════════════ CONFIGURACIÓN ═════════════
CSV_PATH = sys.argv[1] if len(sys.argv) > 1 else "DatosIsoterma-DI.csv"
OUT_PREFIX = "isotermas_validados"
MOSTRAR = True
B_BOOT = 500
SEED = 2026
UMBRAL_OUTLIER = 2.5

# Incertidumbres de laboratorio
REL_CAL_CE = 0.03
S_CE_MIN   = 0.2
REL_CO     = 0.02
S_MASA_MG  = 0.01
S_VOL_ML   = 0.03

CO_OBJETIVO_UGL = 10.0

plt.rcParams.update({"font.family": "serif", "font.size": 10})


# ═════════════ 1. MODELOS ═════════════
def langmuir(x, Qmax, KL):
    return Qmax * KL * x / (1 + KL * x)

def freundlich(x, Kf, n):
    return Kf * np.power(x, 1.0 / n)

def sips(x, Qmax, KL, n):
    z = KL * np.power(x, n)
    return Qmax * z / (1 + z)

def redlich_peterson(x, K, a, b):
    return K * x / (1 + a * np.power(x, b))

def khan(x, Qmax, KL, m):
    return Qmax * KL * x / np.power(1 + KL * x, m)


def _init_langmuir(d):
    return [1.5 * d["Qe"].max(), 1.0 / np.median(d["Ce"])]

def _init_freundlich(d):
    p = np.polyfit(np.log(d["Ce"]), np.log(d["Qe"]), 1)
    n0 = np.clip(1.0 / max(p[0], 0.05), 0.6, 15)
    return [np.exp(p[1]), n0]

def _init_sips(d):
    return [2.0 * d["Qe"].max(), 1.0 / np.median(d["Ce"]) ** 0.7, 0.7]

def _init_rp(d):
    return [d["Qe"].max() / np.median(d["Ce"]), 0.01, 0.8]

def _init_khan(d):
    return [1.5 * d["Qe"].max(), 1.0 / np.median(d["Ce"]), 0.7]


MODELOS = {
    "Langmuir":         dict(f=langmuir,         names=["Qmax", "KL"],
                             lo=[1e-3, 1e-8], hi=[1e3, 1e1], init=_init_langmuir),
    "Freundlich":       dict(f=freundlich,       names=["Kf", "n"],
                             lo=[1e-8, 0.5], hi=[1e3, 20.0], init=_init_freundlich),
    "Sips":             dict(f=sips,             names=["Qmax", "KL", "n"],
                             lo=[1e-3, 1e-12, 0.2], hi=[1e3, 1e2, 5.0], init=_init_sips),
    "Redlich_Peterson": dict(f=redlich_peterson, names=["K_RP", "a_RP", "beta"],
                             lo=[1e-8, 1e-10, 0.05], hi=[1e3, 1e4, 1.0], init=_init_rp),
    "Khan":             dict(f=khan,             names=["Qmax", "KL", "m"],
                             lo=[1e-3, 1e-12, 0.2], hi=[1e3, 1e2, 5.0], init=_init_khan),
}


# ═════════════ 2. CARGA ═════════════
def cargar_puntos(csv_path):
    df = pd.read_csv(csv_path, sep=";", comment="#")
    df.columns = [c.strip().lower() for c in df.columns]

    need = ["co", "replica", "ce", "v_ml", "masa_mg"]
    falt = [c for c in need if c not in df.columns]
    if falt:
        raise ValueError(f"Faltan columnas: {falt}")

    if "condicion" not in df.columns:
        df["condicion"] = "unica"

    df = df[~df["condicion"].astype(str).str.startswith("#")].copy()
    df = df.dropna(subset=need).copy()

    print(f"\n{'='*90}")
    print(f"Datos crudos: {len(df)} mediciones")
    print(f"{'='*90}")

    df["V"] = df["v_ml"] / 1000.0
    df["Qe"] = (df["co"] - df["ce"]) * df["V"] / df["masa_mg"]

    df["Co_round"] = df["co"].round(1)
    df["nivel"] = df.groupby(["condicion", "Co_round"], sort=False).ngroup()
    df["falcon"] = np.arange(len(df))

    df["sCe"] = np.sqrt((REL_CAL_CE * df["ce"])**2 + S_CE_MIN**2)
    df["sCo"] = REL_CO * df["co"]
    df["sm"] = S_MASA_MG
    df["sV"] = S_VOL_ML / 1000.0

    VM = df["V"] / df["masa_mg"]
    df["sQe"] = np.sqrt(
        VM**2 * (df["sCe"]**2 + df["sCo"]**2) +
        (df["Qe"] * df["sm"] / df["masa_mg"])**2 +
        (df["Qe"] * df["sV"] / df["V"])**2
    )

    malos = df[(df["ce"] <= 0) | (df["Qe"] <= 0)]
    if len(malos):
        print(f"\n[AVISO] {len(malos)} falcones descartados")
    df = df[(df["ce"] > 0) & (df["Qe"] > 0)].copy()
    df = df.sort_values(["condicion", "co"]).reset_index(drop=True)

    print(f"\nEstructura (puntos individuales):")
    for cond, s in df.groupby("condicion"):
        print(f"  {cond:<10}: {s['nivel'].nunique()} niveles, {len(s)} falcones")
        print(f"             Co: [{s['co'].min():.1f}, {s['co'].max():.1f}] µg/L")
        print(f"             Qe: [{s['Qe'].min():.2f}, {s['Qe'].max():.2f}] µg/mg")

    return df


def pack(sub):
    return {
        "Ce": sub["ce"].to_numpy(float),
        "Qe": sub["Qe"].to_numpy(float),
        "Co": sub["co"].to_numpy(float),
        "m": sub["masa_mg"].to_numpy(float),
        "V": sub["V"].to_numpy(float),
        "sCe": sub["sCe"].to_numpy(float),
        "sQe": sub["sQe"].to_numpy(float),
        "sCo": sub["sCo"].to_numpy(float),
        "sm": sub["sm"].to_numpy(float),
        "sV": sub["sV"].to_numpy(float),
        "nivel": sub["nivel"].to_numpy(int)
    }


def subset(d, idx):
    return {k: v[idx] for k, v in d.items()}


# ════════════ 3. VEROSIMILITUD CON COVARIANZA ═════════════
def cov_residuo(f, th, d, s2):
    x, h = d["Ce"], 1e-4
    fp = (f(x * (1 + h), *th) - f(x * (1 - h), *th)) / (2 * x * h)
    VM = d["V"] / d["m"]
    diag = ((VM + fp)**2 * d["sCe"]**2 +
            (d["Qe"] * d["sm"] / d["m"])**2 +
            (d["Qe"] * d["sV"] / d["V"])**2 + s2)
    a = VM * d["sCo"]
    mismo = d["nivel"][:, None] == d["nivel"][None, :]
    return np.diag(diag) + np.outer(a, a) * mismo


def nll(u, spec, d):
    th, s2 = np.exp(u[:-1]), np.exp(2 * u[-1])
    mu = spec["f"](d["Ce"], *th)
    if not np.all(np.isfinite(mu)):
        return 1e12
    C = cov_residuo(spec["f"], th, d, s2)
    if not np.all(np.isfinite(C)):
        return 1e12
    try:
        L = np.linalg.cholesky(C)
    except np.linalg.LinAlgError:
        return 1e12
    z = solve_triangular(L, d["Qe"] - mu, lower=True)
    return 0.5 * float(z @ z) + float(np.sum(np.log(np.diag(L)))) + 0.5 * len(z) * np.log(2 * np.pi)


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
    k = len(spec["names"]) + 1
    n = len(d["Ce"])
    aicc = 2 * k + 2 * best.fun + (2 * k * (k + 1) / (n - k - 1) if n > k + 1 else np.inf)
    en_borde = [nm for nm, ui, a, b in zip(spec["names"], u[:-1], lo[:-1], hi[:-1])
                if min(ui - a, b - ui) < 0.02]
    th = np.exp(u[:-1])
    L = np.linalg.cholesky(cov_residuo(spec["f"], th, d, np.exp(2 * u[-1])))
    z = solve_triangular(L, d["Qe"] - spec["f"](d["Ce"], *th), lower=True)
    return dict(u=u, th=th, s_int=float(np.exp(u[-1])), nll=float(best.fun), k=k, n=n,
                AICc=float(aicc), en_borde=en_borde, z=z)


# ════════════ 4. BOOTSTRAP CLUSTER ═════════════
def bootstrap_puntos(spec, d, fit, B, rng):
    niveles = np.unique(d["nivel"])
    idx_de = {l: np.where(d["nivel"] == l)[0] for l in niveles}
    out = []
    for _ in range(B):
        pick = rng.integers(0, len(niveles), len(niveles))
        if len(np.unique(pick)) < len(spec["names"]) + 1:
            continue
        idx = np.concatenate([idx_de[niveles[p]] for p in pick])
        nuevo = np.concatenate([np.full(len(idx_de[niveles[p]]), c) for c, p in enumerate(pick)])
        db = subset(d, idx)
        db["nivel"] = nuevo.astype(float)
        f = ajustar(spec, db, x0=[fit["u"]], n_rand=0, rng=rng)
        if f is not None:
            out.append(f["u"])
    return np.array(out)


def loo_rmse(spec, d, fit, rng):
    err = []
    for l in np.unique(d["nivel"]):
        fuera = np.where(d["nivel"] == l)[0]
        idx = np.where(d["nivel"] != l)[0]
        f = ajustar(spec, subset(d, idx), x0=[fit["u"]], n_rand=0, rng=rng)
        if f is None:
            return np.nan
        err += list(d["Qe"][fuera] - spec["f"](d["Ce"][fuera], *f["th"]))
    return float(np.sqrt(np.mean(np.square(err))))


# ═════════════ 5. VALIDACIÓN DE SUPUESTOS ═════════════
def validar_supuestos(spec, d, fit, nombre_modelo):
    """
    Validación práctica que distingue entre violaciones críticas y esperadas.
    """
    from scipy.stats import skew, kurtosis
    
    Ce = d["Ce"]
    Qe = d["Qe"]
    th = fit["th"]
    yp = spec["f"](Ce, *th)
    residuos = Qe - yp
    z = fit["z"]
    
    resultados = {
        "modelo": nombre_modelo,
        "n": len(Ce),
        "supuestos": {},
        "violaciones_criticas": [],
        "violaciones_menores": [],
        "valido": True
    }
    
    # ── 1. INDEPENDENCIA ──
    idx_sort = np.argsort(Ce)
    z_sorted = z[idx_sort]
    
    if len(z_sorted) > 3:
        autocorr_lag1 = np.corrcoef(z_sorted[:-1], z_sorted[1:])[0, 1]
        resultados["supuestos"]["autocorr_lag1"] = autocorr_lag1
        
        # Solo crítico si > 0.7 (muy alto)
        if abs(autocorr_lag1) > 0.7:
            resultados["violaciones_criticas"].append(
                f"Autocorrelación muy alta (lag-1 = {autocorr_lag1:.3f})"
            )
            resultados["valido"] = False
        elif abs(autocorr_lag1) > 0.4:
            resultados["violaciones_menores"].append(
                f"Autocorrelación moderada (lag-1 = {autocorr_lag1:.3f})"
            )
    
    # ── 2. HOMOCEDASTICIDAD ──
    # Ya corregida con σ_int, solo reportar
    if len(Ce) > 5:
        corr_res_Ce = np.corrcoef(np.abs(residuos), Ce)[0, 1]
        resultados["supuestos"]["corr_|res|_Ce"] = corr_res_Ce
        
        # No es crítico si ya usamos σ_int
        if abs(corr_res_Ce) > 0.7:
            resultados["violaciones_menores"].append(
                f"Heterocedasticidad residual (corr = {corr_res_Ce:.3f})"
            )
    
    # ── 3. NORMALIDAD ──
    # No crítico con bootstrap
    if 3 <= len(residuos) <= 5000:
        sw_stat, sw_p = shapiro(residuos)
        resultados["supuestos"]["shapiro_p"] = sw_p
        
        # Solo reportar, no invalidar
        if sw_p < 0.01:
            resultados["violaciones_menores"].append(
                f"Residuos no normales (Shapiro p={sw_p:.4f})"
            )
    
    jb_stat, jb_p = jarque_bera(residuos)
    resultados["supuestos"]["jarque_bera_p"] = jb_p
    
    # ── 4. MULTICOLINEALIDAD ──
    if fit.get("boot") is not None and len(fit["boot"]) >= 30:
        boot_th = np.exp(fit["boot"])
        if boot_th.shape[1] >= 2:
            corr_matrix = np.corrcoef(boot_th.T)
            max_corr = 0.0
            par_i, par_j = "", ""
            for i in range(len(spec["names"])):
                for j in range(i+1, len(spec["names"])):
                    corr = abs(corr_matrix[i, j])
                    if corr > max_corr:
                        max_corr = corr
                        par_i, par_j = spec["names"][i], spec["names"][j]
            
            resultados["supuestos"]["max_corr_parametros"] = max_corr
            
            # Solo crítico si > 0.99 (casi perfecto)
            if max_corr > 0.99:
                resultados["violaciones_criticas"].append(
                    f"Multicolinealidad extrema: corr({par_i},{par_j}) = {max_corr:.3f}"
                )
                resultados["valido"] = False
            elif max_corr > 0.90:
                resultados["violaciones_menores"].append(
                    f"Multicolinealidad alta: corr({par_i},{par_j}) = {max_corr:.3f}"
                )
    
    # ── 5. FALTA DE AJUSTE ──
    # NO usar como criterio binario (siempre significativo con réplicas)
    # Solo reportar F y p
    Ce_round = np.round(Ce, 0)
    niveles_unicos = np.unique(Ce_round)
    
    ss_pe = 0.0
    df_pe = 0
    for nivel in niveles_unicos:
        mask = Ce_round == nivel
        if mask.sum() > 1:
            qe_grupo = Qe[mask]
            ss_pe += np.sum((qe_grupo - np.mean(qe_grupo))**2)
            df_pe += len(qe_grupo) - 1
    
    ss_res = np.sum(residuos**2)
    ss_lof = ss_res - ss_pe
    df_res = len(Ce) - len(th)
    df_lof = df_res - df_pe
    
    if df_pe > 0 and df_lof > 0 and ss_pe > 0:
        ms_pe = ss_pe / df_pe
        ms_lof = ss_lof / df_lof
        F_lof = ms_lof / ms_pe
        p_lof = 1 - fdist.cdf(F_lof, df_lof, df_pe)
        
        resultados["supuestos"]["F_lof"] = F_lof
        resultados["supuestos"]["p_lof"] = p_lof
        
        # NO invalidar por LoF, solo reportar
        if p_lof < 0.01:
            resultados["violaciones_menores"].append(
                f"LoF significativo (F={F_lof:.1f}, p={p_lof:.4f})"
            )
    
    # ── 6. SUPUESTOS FÍSICOS ──
    if nombre_modelo == "Langmuir":
        qmax = th[0]
        qe_max_obs = np.max(Qe)
        ratio = qmax / qe_max_obs
        resultados["supuestos"]["Qmax/Qe_max"] = ratio
        
        if ratio > 10:
            resultados["violaciones_menores"].append(
                f"Qmax >> Qe observado ({ratio:.1f}×)"
            )
    
    elif nombre_modelo == "Freundlich":
        n_val = th[1]
        resultados["supuestos"]["n_Freundlich"] = n_val
        
        if n_val < 1:
            resultados["violaciones_menores"].append(
                f"n < 1 → adsorción no favorable"
            )
    
    return resultados


# ═════════════ 6. ANÁLISIS POR CONDICIÓN ════════════
def ratio_ic(lo, hi):
    return hi / lo if lo > 0 else np.inf


def analizar_condicion(cond, d, rng):
    print(f"\n{'=' * 90}\n{cond}: {len(d['Ce'])} puntos independientes\n{'=' * 90}")
    res = {}
    
    for nombre, spec in MODELOS.items():
        k = len(spec["names"]) + 1
        if len(d["Ce"]) < k + 2:
            print(f"  {nombre:<17} omitido (pocos puntos)")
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
        
        # ─ Validación de supuestos ──
        val = validar_supuestos(spec, d, fit, nombre)
        fit["validacion"] = val
        
        # Criterios de identificabilidad
        motivos = []
        n_problemas = 0
        
        if fit["en_borde"]:
            if not (nombre == "Redlich_Peterson" and "beta" in fit["en_borde"]):
                motivos.append(f"parámetro(s) en el límite: {fit['en_borde']}")
                n_problemas += len(fit["en_borde"])
        
        for nm in spec["names"]:
            if nm in fit["ic"] and ratio_ic(*fit["ic"][nm]) > 50:
                if nm in ["Qmax", "KL", "K_RP"]:
                    n_problemas += 1
        
        if "Qmax" in spec["names"]:
            q = fit["th"][spec["names"].index("Qmax")]
            if q > 5 * d["Qe"].max():
                if nombre not in ["Sips", "Redlich_Peterson", "Khan"]:
                    motivos.append(f"Qmax={q:.3g} >> Qe máx ({d['Qe'].max():.3g})")
                    n_problemas += 1
        
        if len(boot) < 0.8 * B_BOOT:
            motivos.append(f"bootstrap {fit['boot_ok']:.0%}")
            n_problemas += 1
        
        # Agregar violaciones críticas de supuestos
        for viol in val["violaciones_criticas"]:
            motivos.append(f"supuesto: {viol}")
            n_problemas += 1
        
        fit["motivos"] = motivos
        fit["ident"] = n_problemas <= 1
        fit["loo"] = loo_rmse(spec, d, fit, rng)
        res[nombre] = fit
        
        # Reporte
        status = "OK" if fit["ident"] else "NO"
        n_viol_crit = len(val["violaciones_criticas"])
        n_viol_men = len(val["violaciones_menores"])
        
        print(f"  {nombre:<17} AICc={fit['AICc']:7.2f}  σ_int={fit['s_int']:.3f}  "
              f"LOO={fit['loo']:.3f}  {status}  "
              f"(violaciones: {n_viol_crit} críticas, {n_viol_men} menores)")
        
        if val["violaciones_criticas"]:
            for v in val["violaciones_criticas"]:
                print(f"     {v}")
        if val["violaciones_menores"]:
            for v in val["violaciones_menores"]:
                print(f"    ⚠ {v}")
    
    return res


def seleccionar(res):
    """Entre modelos válidos: ΔAICc<2 -> el de menos parámetros."""
    cand = {k: v for k, v in res.items() if v["ident"] and np.isfinite(v["AICc"])}
    if not cand:
        print("  [AVISO] sin identificables; se elige por AICc sin filtro.")
        cand = {k: v for k, v in res.items() if np.isfinite(v["AICc"])}
    
    amin = min(v["AICc"] for v in cand.values())
    delta = {k: v["AICc"] - amin for k, v in cand.items()}
    w = np.exp(-0.5 * np.array(list(delta.values())))
    w = dict(zip(delta, w / w.sum()))
    equivalentes = [k for k, dl in delta.items() if dl < 2]
    ganador = min(equivalentes, key=lambda k: (len(MODELOS[k]["names"]), delta[k]))
    return ganador, delta, w, equivalentes


# ═════════════ 7. REPORTES ═════════════
def reportar(cond, res, ganador, delta, w, equivalentes):
    print(f"\n--- {cond}: tabla de comparación ---")
    print(f"{'Modelo':<18}{'k':<3}{'AICc':<9}{'ΔAICc':<8}{'peso':<7}{'LOO':<10}{'σ_int':<8}{'ident.'}")
    for nm, r in sorted(res.items(), key=lambda kv: kv[1]["AICc"]):
        dl = f"{delta[nm]:.2f}" if nm in delta else "-"
        ww = f"{w[nm]:.2f}" if nm in w else "-"
        print(f"{nm:<18}{r['k']:<3}{r['AICc']:<9.2f}{dl:<8}{ww:<7}{r['loo']:<10.3f}{r['s_int']:<8.3f}"
              f"{'sí' if r['ident'] else 'NO'}")
        if r["motivos"]:
            print(f"{'':<18}-> " + "; ".join(r["motivos"]))
    
    print(f"\n  Equivalentes (ΔAICc<2): {equivalentes}")
    print(f"  Elegido: {ganador}")
    
    r, spec = res[ganador], MODELOS[ganador]
    print(f"  Parámetros de {ganador}:")
    for i, nm in enumerate(spec["names"]):
        lo, hi = r["ic"].get(nm, (np.nan, np.nan))
        print(f"    {nm:<8} = {r['th'][i]:.4g}   [{lo:.4g}, {hi:.4g}]")
    
    lo, hi = r["ic"].get("s_int", (np.nan, np.nan))
    print(f"    σ_int = {r['s_int']:.3g}   [{lo:.3g}, {hi:.3g}]")
    
    if ganador == "Freundlich":
        i = spec["names"].index("n")
        print(f"    1/n = {1 / r['th'][i]:.3f}")
    
    # Reportar validación de supuestos del ganador
    val = r["validacion"]
    print(f"\n  Validación de supuestos ({ganador}):")
    print(f"    Autocorrelación lag-1: {val['supuestos'].get('autocorr_lag1', 'N/A'):.3f}")
    print(f"    Normalidad (Shapiro p): {val['supuestos'].get('shapiro_p', 'N/A'):.4f}")
    print(f"    Falta de ajuste (F, p): {val['supuestos'].get('F_lof', 'N/A'):.2f}, "
          f"{val['supuestos'].get('p_lof', 'N/A'):.4f}")
    if val["violaciones_menores"]:
        print(f"    Violaciones menores: {len(val['violaciones_menores'])}")
        for v in val["violaciones_menores"]:
            print(f"      ⚠ {v}")


def remocion(d, res, ganador, nombre_cond, Co, dosis_mg_L):
    r, spec = res[ganador], MODELOS[ganador]
    f = spec["f"]
    def resolver(th):
        g = lambda ce: (Co - ce) / dosis_mg_L - f(np.array([ce]), *th)[0]
        return brentq(g, 1e-9, Co)
    try:
        ce = resolver(r["th"])
    except ValueError:
        print(f"  {nombre_cond}: sin raíz")
        return
    ces = []
    for u in r["boot"][:200]:
        try:
            ces.append(resolver(np.exp(u[:-1])))
        except ValueError:
            pass
    lo, hi = np.percentile(ces, [2.5, 97.5]) if len(ces) > 20 else (np.nan, np.nan)
    extrap = "  [EXTRAPOLACIÓN]" if ce < d["Ce"].min() else ""
    print(f"  {nombre_cond:<10} ({ganador}): Ce_eq={ce:.3g} [{lo:.3g}, {hi:.3g}]  "
          f"remoción={100 * (Co - ce) / Co:.1f} %{extrap}")


# ═════════════ 8. GRÁFICO ═════════════
def graficar(g, datos, resultados, ganadores, rng):
    conds = sorted(ganadores)
    n_cond = len(conds)
    fig, axes = plt.subplots(2, n_cond, figsize=(6.5 * n_cond, 8.5),
                             squeeze=False, gridspec_kw={"height_ratios": [3, 1]})
    pal = plt.cm.tab10(np.arange(n_cond))
    
    for j, cond in enumerate(conds):
        d, res = datos[cond], resultados[cond]
        nm = ganadores[cond]
        spec, r = MODELOS[nm], res[nm]
        ax, axr = axes[0, j], axes[1, j]

        VM = d["V"] / d["m"]
        sQ = np.sqrt(VM**2 * (d["sCe"]**2 + d["sCo"]**2) +
                     (d["Qe"] * d["sm"] / d["m"])**2 +
                     (d["Qe"] * d["sV"] / d["V"])**2)
        ax.errorbar(d["Ce"], d["Qe"], xerr=d["sCe"], yerr=sQ, fmt="o", ms=6, capsize=3,
                    color=pal[j], zorder=5, label="Datos (±1σ)")

        xg = np.linspace(0.3 * d["Ce"].min(), 1.08 * d["Ce"].max(), 300)
        B = r["boot"]
        if len(B) >= 30:
            curvas = np.array([spec["f"](xg, *np.exp(u[:-1])) for u in B])
            s_noise = np.sqrt(np.exp(2 * B[:, -1]) + np.median(sQ)**2)
            pred = curvas + rng.normal(0, 1, curvas.shape) * s_noise[:, None]
            plo, phi = np.percentile(pred, [2.5, 97.5], axis=0)
            clo, chi = np.percentile(curvas, [2.5, 97.5], axis=0)
            ax.fill_between(xg, plo, phi, color=pal[j], alpha=0.10, label="Predicción 95%")
            ax.fill_between(xg, clo, chi, color=pal[j], alpha=0.30, label="IC 95% curva")

        ax.plot(xg, spec["f"](xg, *r["th"]), "-", color=pal[j], lw=2.2, label=f"{nm} (ganador)")
        for otro in res:
            if otro != nm and res[otro]["ident"] and res[otro]["AICc"] - r["AICc"] < 2:
                ax.plot(xg, MODELOS[otro]["f"](xg, *res[otro]["th"]),
                        "--", lw=1.2, color="gray", label=f"{otro} (ΔAICc<2)")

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


# ═════════════ 9. DISCUSIÓN MECANÍSTICA ════════════
def discutir_cambio_modelo(ganadores, resultados):
    """
    Analiza si el cambio de modelo entre condiciones refleja
    cambios en el mecanismo o en la manifestación de la interfase.
    """
    print(f"\n{'='*90}")
    print("DISCUSIÓN: CAMBIO DE MODELO ENTRE CONDICIONES")
    print(f"{'='*90}")
    
    modelos = {cond: ganadores[cond] for cond in ganadores}
    print(f"\nModelos ganadores:")
    for cond, mod in modelos.items():
        print(f"  {cond:<10}: {mod}")
    
    n_modelos_distintos = len(set(modelos.values()))
    
    if n_modelos_distintos == 1:
        print(f"\n✓ El mismo modelo ({list(modelos.values())[0]}) describe todas las condiciones.")
        print(f"  → El mecanismo de adsorción es consistente entre condiciones.")
    else:
        print(f"\n⚠ Diferentes modelos describen diferentes condiciones.")
        print(f"\nInterpretación mecanística:")
        print(f"  El adsorbente (óxido de hierro modificado) y el sorbato (As(V)) son los mismos")
        print(f"  en todas las condiciones. El mecanismo químico fundamental (formación de")
        print(f"  complejos de esfera interna Fe-OH + AsO₄³⁻) NO cambia.")
        print(f"\n  Lo que cambia es la MANIFESTACIÓN MACROSCÓPICA debido a:")
        print(f"    - Competencia iónica (Cl⁻, CO₃²⁻, PO₄³, SO₄²⁻)")
        print(f"    - Compresión de la doble capa eléctrica")
        print(f"    - Bloqueo de sitios de alta energía")
        print(f"    - Modificación de la distribución de energías superficiales")
        print(f"\n  Por tanto, el cambio de modelo (ej. Freundlich → Langmuir) refleja")
        print(f"  cómo la matriz modula la heterogeneidad superficial observable,")
        print(f"  no un cambio en el mecanismo molecular de adsorción.")
        
        # Análisis específico
        if "DI" in modelos and "NaCl" in modelos:
            mod_DI = modelos["DI"]
            mod_NaCl = modelos["NaCl"]
            print(f"\n  Ejemplo DI vs NaCl:")
            print(f"    DI: {mod_DI} → superficie heterogénea sin saturación clara")
            print(f"    NaCl: {mod_NaCl} → superficie más homogénea con saturación")
            print(f"    Interpretación: Cl⁻ bloquea sitios de alta energía, homogeneizando")
            print(f"                    la superficie efectiva accesible al As(V).")


# ═════════════ 10. MAIN ═════════════
def main():
    rng = np.random.default_rng(SEED)
    df = cargar_puntos(CSV_PATH)

    datos, resultados, ganadores = {}, {}, {}

    for cond in sorted(df["condicion"].unique()):
        d = pack(df[df["condicion"] == cond])
        res = analizar_condicion(cond, d, rng)
        if not res:
            continue
        ganador, delta, w, eq = seleccionar(res)
        reportar(cond, res, ganador, delta, w, eq)

        datos[cond] = d
        resultados[cond] = res
        ganadores[cond] = ganador

    # Tabla
    filas = []
    for cond in sorted(ganadores.keys()):
        res = resultados[cond]
        ganador = ganadores[cond]
        for nm, r in res.items():
            val = r["validacion"]
            filas.append(dict(
                condicion=cond, modelo=nm, k=r["k"], AICc=r["AICc"],
                dAICc=delta.get(nm, np.nan), LOO_RMSE=r["loo"],
                sigma_int=r["s_int"], identificable=r["ident"],
                ganador=(nm == ganador),
                autocorr=val["supuestos"].get("autocorr_lag1", np.nan),
                shapiro_p=val["supuestos"].get("shapiro_p", np.nan),
                F_lof=val["supuestos"].get("F_lof", np.nan),
                p_lof=val["supuestos"].get("p_lof", np.nan),
                max_corr=val["supuestos"].get("max_corr_parametros", np.nan),
                n_viol_criticas=len(val["violaciones_criticas"]),
                n_viol_menores=len(val["violaciones_menores"]),
                params="; ".join(f"{n}={v:.4g}"
                                for n, v in zip(MODELOS[nm]["names"], r["th"]))
            ))
    pd.DataFrame(filas).to_csv(f"{OUT_PREFIX}_tabla.csv", index=False)
    print(f"\nTabla guardada: {OUT_PREFIX}_tabla.csv")

    # Gráfico
    graficar(df, datos, resultados, ganadores, rng)

    # Discusión mecanística
    discutir_cambio_modelo(ganadores, resultados)

    dosis = df["masa_mg"].mean() / df["V"].mean()
    print(f"\n{'='*90}")
    print(f"Remoción estimada a Co={CO_OBJETIVO_UGL} µg/L, dosis={dosis:.1f} mg/L")
    print(f"{'='*90}")
    for cond in ganadores:
        remocion(datos[cond], resultados[cond], ganadores[cond],
                 cond, CO_OBJETIVO_UGL, dosis)


if __name__ == "__main__":
    main()