#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Isotermas de adsorción As(V) - estructura real del diseño
==========================================================
  condicion
   └── replica  = NIVEL de Co (una misma solución, medida 1-3 veces: co, co1, co2)
        └── 3 flacones (réplicas verdaderas: pesaje distinto, adsorbente heterogéneo)
             └── 1-3 inyecciones FIAAS (ce, ce1, ce2) = réplicas técnicas

Modelo de error (Qe_i = (Co_g - Ce_i)·V_i/m_i):
  Cov(Qe_i,Qe_j) = δij·[σ²·(V/m+f')²·sCe² + términos masa/volumen]
                 + (V_i/m_i)(V_j/m_j)·sCo_g²·[g_i == g_j]
  · σ escala el ruido flacón-a-flacón (heterogeneidad), que supera al error de inyección.
  · el término de Co es COMPARTIDO por los flacones del mismo nivel (misma solución).
"""
import os, sys, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from scipy.linalg import solve_triangular
from scipy.stats import shapiro, f as fdist, norm

warnings.filterwarnings("ignore", category=RuntimeWarning)

CSV_PATH = sys.argv[1] if len(sys.argv) > 1 else "DatosIsotermas.csv"
OUT_PREFIX = os.environ.get("OUT_PREFIX","isotermas_final")
CO_MAX = float(os.environ.get("CO_MAX", "inf"))   # trunca niveles con Co promedio > CO_MAX (µg/L)
MOSTRAR = os.environ.get("MOSTRAR", "1") == "1"
B_BOOT = int(os.environ.get("B_BOOT", 500))
SEED = 2026
UMBRAL_OUTLIER = 3.5
EXCLUIR_OUTLIERS = False     # con 3 flacones por nivel solo se marcan, no se excluyen

U_FIAAS_REL = float(os.environ.get("U_FIAAS_REL", 0.10))   # incertidumbre TOTAL del FIAAS por determinación (desvío estándar)
U_REP_CE = float(os.environ.get("U_REP_CE", 0.025))        # repetibilidad de Ce, independiente por flacón (CV de Ce entre flacones del mismo nivel: NaCl 2.5%, Natural 2.0%)
U_REP_CO = float(os.environ.get("U_REP_CO", 0.035))        # repetibilidad de Co, propia de cada nivel y compartida por sus flacones (CV co/co1 del archivo anterior: 3.1-3.4%)
U_CAL = float(os.environ.get("U_CAL", np.sqrt(max(U_FIAAS_REL**2 - max(U_REP_CE, U_REP_CO)**2, 0.0))))  # calibración: común a TODAS las lecturas (misma curva)
INCLUIR_MARCADOS = os.environ.get("INCLUIR_MARCADOS", "0") == "1"  # 1: ignora el '#' (sensibilidad)
S_CAL_REL = 0.02             # calibración (independiente por muestra)
S_MASA_MG = 0.01
S_VOL_ML = 0.03
LOQ_UGL = float(os.environ.get("LOQ_UGL", 1.0))
NV = 1                       # parámetros de varianza: σ

plt.rcParams.update({"font.family": "serif", "font.size": 10})


# ═════════════ 1. MODELOS ═════════════
def langmuir(x, Qmax, KL):            return Qmax * KL * x / (1 + KL * x)
def freundlich(x, Kf, n):             return Kf * np.power(x, 1.0 / n)
def sips(x, Qmax, KL, n):
    z = KL * np.power(x, n);          return Qmax * z / (1 + z)
def redlich_peterson(x, K, a, b):     return K * x / (1 + a * np.power(x, b))
def khan(x, Qmax, KL, m):             return Qmax * KL * x / np.power(1 + KL * x, m)

def _init_langmuir(d):   return [1.5 * d["Qe"].max(), 1.0 / np.median(d["Ce"])]
def _init_freundlich(d):
    p = np.polyfit(np.log(d["Ce"]), np.log(np.clip(d["Qe"], 1e-9, None)), 1)
    return [np.exp(p[1]), np.clip(1.0 / max(p[0], 0.05), 0.6, 15)]
def _init_sips(d):       return [2.0 * d["Qe"].max(), 1.0 / np.median(d["Ce"]) ** 0.7, 0.7]
def _init_rp(d):         return [d["Qe"].max() / np.median(d["Ce"]), 0.01, 0.8]
def _init_khan(d):       return [1.5 * d["Qe"].max(), 1.0 / np.median(d["Ce"]), 0.7]

MODELOS = {
    "Langmuir":         dict(f=langmuir, names=["Qmax", "KL"], lo=[1e-3, 1e-8], hi=[1e3, 1e1], init=_init_langmuir),
    "Freundlich":       dict(f=freundlich, names=["Kf", "n"], lo=[1e-8, 0.5], hi=[1e3, 20.0], init=_init_freundlich),
    "Sips":             dict(f=sips, names=["Qmax", "KL", "n"], lo=[1e-3, 1e-12, 0.2], hi=[1e3, 1e2, 5.0], init=_init_sips),
    "Redlich_Peterson": dict(f=redlich_peterson, names=["K_RP", "a_RP", "beta"], lo=[1e-8, 1e-10, 0.05], hi=[1e3, 1e4, 1.0], init=_init_rp),
    "Khan":             dict(f=khan, names=["Qmax", "KL", "m"], lo=[1e-3, 1e-12, 0.2], hi=[1e3, 1e2, 5.0], init=_init_khan),
}


# ═════════════ 2. CARGA Y PROCESAMIENTO ═════════════
def rms(x):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    return float(np.sqrt(np.mean(x**2))) if len(x) else np.nan


def promediar_co(df):
    """Co = promedio de co, co1, co2 (misma solución para los 3 flacones del nivel)."""
    co_cols = [c for c in ["co", "co1", "co2"] if c in df.columns]
    df["co_prom"] = df[co_cols].mean(axis=1)
    df["n_co"] = df[co_cols].notna().sum(axis=1)
    df["sd_co"] = df[co_cols].std(axis=1, ddof=1) if len(co_cols) > 1 else np.nan
    df["grp"] = df["condicion"].astype(str) + "_" + df["replica"].astype(str)
    for c in ["co_prom", "n_co", "sd_co"]:
        df[c] = df.groupby("grp")[c].transform("max" if c == "n_co" else "mean")
    dif = (df["co"] - df["co_prom"]).abs() / df["co_prom"] * 100
    g = df.assign(dif=dif).drop_duplicates("grp")
    g = g[g["dif"] > 5]
    if len(g):
        print("\n⚠ Niveles donde usar solo 'co' (sin co1/co2) cambiaría Co en más de 5%:")
        for _, r in g.iterrows():
            print(f"   {r['condicion']} replica={r['replica']}: co={r['co']:.1f} vs promedio={r['co_prom']:.1f} ({r['dif']:.1f}%)")
    return df


def promediar_inyecciones(df):
    ce_cols = [c for c in ["ce", "ce1", "ce2"] if c in df.columns]
    df["ce_prom"] = df[ce_cols].mean(axis=1)
    df["n_inyecciones_ce"] = df[ce_cols].notna().sum(axis=1)
    df["sd_inyecciones_ce"] = df[ce_cols].std(axis=1, ddof=1) if len(ce_cols) > 1 else np.nan
    df["cv_inyecciones_ce"] = df["sd_inyecciones_ce"] / df["ce_prom"] * 100
    return df


def filtrar_loq(df):
    antes = len(df)
    mask = (df["ce_prom"] < LOQ_UGL) | (df["co_prom"] < LOQ_UGL)
    if mask.any():
        print(f"\n⚠ Excluyendo {mask.sum()} flacones < LOQ ({LOQ_UGL} µg/L):")
        for _, r in df[mask].iterrows():
            print(f"   {r['condicion']} replica={r['replica']}: Ce={r['ce_prom']:.2f}, Co={r['co_prom']:.2f}")
    return df[~mask].copy()


def diagnosticar_errores(df):
    """CV de inyecciones (Ce y Co) → incertidumbres relativas agrupadas (RMS)."""
    print(f"\n{'='*90}\nDIAGNÓSTICO DE ERRORES DE MEDICIÓN\n{'='*90}")
    cv_ce = (df["sd_inyecciones_ce"] / df["ce_prom"]).dropna()
    s_ce = rms(cv_ce) if len(cv_ce) else 0.03
    print(f"\nCV inyecciones de Ce: RMS={s_ce*100:.2f}% (n={len(cv_ce)} flacones con ≥2 inyecciones)")

    g1 = df.drop_duplicates("grp")
    cv_co = (g1["sd_co"] / g1["co_prom"]).where(g1["n_co"] >= 2)
    s_co_glob = rms(cv_co) if cv_co.notna().any() else 0.03
    s_co = {}
    print(f"CV mediciones de Co:  RMS global={s_co_glob*100:.2f}%")
    for cond, s in g1.groupby("condicion"):
        v = cv_co.loc[s.index].dropna()
        s_co[cond] = rms(v) if len(v) >= 3 else s_co_glob
        print(f"   {cond:<8}: {s_co[cond]*100:.2f}% ({'propio, n=%d niveles' % len(v) if len(v) >= 3 else 'global (pocos niveles con ≥2 mediciones)'})")
    return s_ce, s_co


def calcular_errores(df, s_ce, s_co):
    df["sCe"] = np.sqrt(s_ce**2 / df["n_inyecciones_ce"] + S_CAL_REL**2) * df["ce_prom"]
    s_co_rel = df["condicion"].map(s_co)
    df["sCo"] = np.sqrt(s_co_rel**2 / df["n_co"] + S_CAL_REL**2) * df["co_prom"]
    df["V"] = df["v_ml"] / 1000.0
    df["Qe"] = (df["co_prom"] - df["ce_prom"]) * df["V"] / df["masa_mg"]
    return df


def diagnosticar_niveles(df):
    """Variabilidad entre los 3 flacones de cada nivel vs lo que aporta el error compartido de Co."""
    print(f"\n{'='*90}\nVARIABILIDAD ENTRE FLACONES DE CADA NIVEL vs ERROR COMPARTIDO DE Co\n{'='*90}")
    for cond, sub in df.groupby("condicion"):
        filas = []
        for _, g in sub.groupby("grp"):
            if len(g) < 2: continue
            qm = g["Qe"].mean()
            cv_fl = g["Qe"].std(ddof=1) / qm * 100
            cv_ce = g["ce_prom"].std(ddof=1) / g["ce_prom"].mean() * 100
            cv_co = (g["V"] / g["masa_mg"]).mean() * g["sCo"].iloc[0] / qm * 100
            filas.append((g["co_prom"].iloc[0], len(g), qm, cv_fl, cv_ce, cv_co))
        t = pd.DataFrame(filas, columns=["Co", "n_fl", "Qe_medio", "CV_Qe_flacones%", "CV_Ce_flacones%", "CV_Qe_por_Co%"])
        print(f"\n  {cond}\n" + t.round(2).to_string(index=False))
        print(f"  → mediana CV_Qe entre flacones = {t['CV_Qe_flacones%'].median():.1f}% ; "
              f"incertidumbre de Qe por error de Co (compartida) = {t['CV_Qe_por_Co%'].median():.1f}%")


def marcar_outliers(df):
    df["es_outlier"] = False
    print(f"\n{'='*90}\nOUTLIERS (MAD de Qe entre flacones del mismo nivel; solo se marcan)\n{'='*90}")
    n = 0
    for gid, g in df.groupby("grp"):
        if len(g) < 5: continue   # con 3 flacones el MAD es inestable (marca falsos outliers)
        med = g["Qe"].median(); mad = np.median(np.abs(g["Qe"] - med))
        if mad == 0: continue
        z = 0.6745 * (g["Qe"] - med) / mad
        for idx in z.index[np.abs(z) > UMBRAL_OUTLIER]:
            df.loc[idx, "es_outlier"] = True; n += 1
            print(f"  {gid}: Qe={df.loc[idx,'Qe']:.3f} (z_rob={z[idx]:.1f}, mediana={med:.3f})")
    print(f"Marcados: {n}" + ("  → excluidos" if EXCLUIR_OUTLIERS and n else ""))
    return df[~df["es_outlier"]].copy() if EXCLUIR_OUTLIERS else df


def cargar_y_procesar(path):
    df = pd.read_csv(path, sep=None, engine="python", comment="#")
    df.columns = [c.strip().lower() for c in df.columns]
    falt = [c for c in ["co", "replica", "ce", "v_ml", "masa_mg"] if c not in df.columns]
    if falt: raise ValueError(f"Faltan columnas: {falt}")
    if "condicion" not in df.columns: df["condicion"] = "unica"
    df = df.dropna(subset=["co", "ce", "v_ml", "masa_mg"]).copy()
    print(f"\n{'='*90}\nDatos crudos: {len(df)} flacones\n{'='*90}")

    df = promediar_co(df)
    df = promediar_inyecciones(df)
    df = filtrar_loq(df)
    s_ce, s_co = diagnosticar_errores(df)
    df = calcular_errores(df, s_ce, s_co)
    df = df[(df["ce_prom"] > 0) & (df["Qe"] > 0)].copy()
    diagnosticar_niveles(df)
    df = marcar_outliers(df)
    if np.isfinite(CO_MAX):
        n0 = len(df); df = df[df["co_prom"] <= CO_MAX].copy()
        print(f"\n⚠ CO_MAX={CO_MAX:g}: se descartan {n0-len(df)} flacones con Co > CO_MAX")
    df = df.sort_values(["condicion", "co_prom"]).reset_index(drop=True)

    print(f"\n{'='*90}\nEstructura final\n{'='*90}")
    for cond, s in df.groupby("condicion"):
        print(f"  {cond:<8}: {s['grp'].nunique()} niveles de Co, {len(s)} flacones | "
              f"Co [{s['co_prom'].min():.1f}, {s['co_prom'].max():.1f}] µg/L | Qe [{s['Qe'].min():.2f}, {s['Qe'].max():.2f}] µg/mg")
    return df


def pack(sub):
    return {
        "Ce": sub["ce_prom"].to_numpy(float), "Co": sub["co_prom"].to_numpy(float), "Qe": sub["Qe"].to_numpy(float),
        "m": sub["masa_mg"].to_numpy(float), "V": sub["V"].to_numpy(float),
        "sCe": sub["sCe"].to_numpy(float), "sCo": sub["sCo"].to_numpy(float),
        "sm": np.full(len(sub), S_MASA_MG), "sV": np.full(len(sub), S_VOL_ML / 1000.0),
        "grp": pd.factorize(sub["grp"])[0].astype(int),
    }



def cargar_y_procesar_nuevo(path):
    """Formato: condicion;co;replica;medicion_fiass;ce;masa_mg;v_ml;qexp;s_muestra
    · una fila = un flacón · replica = nivel de Co (misma solución) · '#' en condicion = excluido
    · s_muestra se ignora (se recalcula desde qexp); qexp se verifica contra (Co-Ce)·V/m."""
    df = pd.read_csv(path, sep=";", dtype=str)
    df.columns = [c.strip().lower() for c in df.columns]
    for c in df.columns: df[c] = df[c].str.strip()
    df["marcado"] = df["condicion"].str.startswith("#")
    df["condicion"] = df["condicion"].str.lstrip("#")
    for c in ["co", "ce", "masa_mg", "v_ml", "qexp", "replica", "medicion_fiass"]:
        df[c] = pd.to_numeric(df[c].str.replace(",", "."), errors="coerce")
    df = df.dropna(subset=["co", "ce", "masa_mg", "v_ml"]).copy()
    print(f"\n{'='*90}\nDatos crudos: {len(df)} flacones ({int(df['marcado'].sum())} marcados con '#')\n{'='*90}")
    if df["marcado"].any():
        if INCLUIR_MARCADOS:
            print("⚠ INCLUIR_MARCADOS=1: los flacones con '#' se USAN (corrida de sensibilidad).")
        else:
            print("Flacones excluidos por '#':")
            for _, r in df[df["marcado"]].iterrows():
                print(f"   {r['condicion']} nivel={int(r['replica'])} medicion={int(r['medicion_fiass'])}: Co={r['co']:.1f} Ce={r['ce']:.1f} qexp={r['qexp']:.3f}")
            df = df[~df["marcado"]].copy()
    df["co_prom"], df["ce_prom"] = df["co"], df["ce"]
    df["grp"] = df["condicion"] + "_" + df["replica"].astype(int).astype(str)
    df["V"] = df["v_ml"] / 1000.0
    df["Qe"] = (df["co"] - df["ce"]) * df["V"] / df["masa_mg"]
    dif = (df["Qe"] - df["qexp"]).abs() / df["Qe"]
    if (dif > 1e-3).any(): print(f"⚠ qexp difiere del cálculo en {int((dif>1e-3).sum())} filas (máx {dif.max()*100:.2f}%)")
    mask = (df["ce_prom"] < LOQ_UGL) | (df["co_prom"] < LOQ_UGL)
    if mask.any():
        print(f"\n⚠ Excluyendo {mask.sum()} flacones < LOQ ({LOQ_UGL} µg/L):")
        for _, r in df[mask].iterrows(): print(f"   {r['condicion']} nivel={int(r['replica'])}: Ce={r['ce_prom']:.2f}, Co={r['co_prom']:.2f}")
    df = df[~mask & (df["Qe"] > 0)].copy()
    df["sCe"] = U_FIAAS_REL * df["ce_prom"]; df["sCo"] = U_FIAAS_REL * df["co_prom"]
    print(f"\nFIAAS total {U_FIAAS_REL*100:.1f}% = calibración común {U_CAL*100:.1f}% + repetibilidad (Co por nivel {U_REP_CO*100:.1f}%, Ce por flacón {U_REP_CE*100:.1f}%)")
    print(f"\n{'='*90}\nNIVELES: dispersión observada vs componentes de incertidumbre de Qe (% de Qe)\n{'='*90}")
    for cond, sub in df.groupby("condicion"):
        t = sub.groupby("grp").agg(Co=("co_prom", "first"), n=("Qe", "size"), Qe=("Qe", "mean"), sd=("Qe", "std"))
        VM = (sub["V"] / sub["masa_mg"]).groupby(sub["grp"]).mean()
        co, ce = sub.groupby("grp")["co_prom"].first(), sub.groupby("grp")["ce_prom"].mean()
        t["CV_obs%"] = 100 * t["sd"] / t["Qe"]
        t["indep_Ce%"] = 100 * VM * U_REP_CE * ce / t["Qe"]
        t["nivel_Co%"] = 100 * VM * U_REP_CO * co / t["Qe"]
        t["comun_cal%"] = 100 * U_CAL * np.ones(len(t))
        print(f"\n  {cond}\n" + t.round(2).to_string())
    df = df.sort_values(["condicion", "co_prom"]).reset_index(drop=True)
    print(f"\n{'='*90}\nEstructura final\n{'='*90}")
    for cond, s_ in df.groupby("condicion"):
        print(f"  {cond:<8}: {s_['grp'].nunique()} niveles, {len(s_)} flacones | Co [{s_['co_prom'].min():.1f}, {s_['co_prom'].max():.1f}] | Qe [{s_['Qe'].min():.3f}, {s_['Qe'].max():.3f}] µg/mg")
    return df


_cargar_antiguo = cargar_y_procesar
def cargar_y_procesar(path):
    with open(path, encoding="utf-8-sig") as fh: cab = fh.readline().lower()
    return cargar_y_procesar_nuevo(path) if "qexp" in cab else _cargar_antiguo(path)

# ═════════════ 3. VEROSIMILITUD ═════════════
def comp_cov(f, th, d, u):
    """Devuelve (diag_indep, C_nivel, C_comun, mu): componentes de la covarianza de los residuos."""
    x, hh = d["Ce"], 1e-4
    fp = (f(x * (1 + hh), *th) - f(x * (1 - hh), *th)) / (2 * x * hh)
    mu = f(x, *th)
    VM = d["V"] / d["m"]; Co = d["Co"]
    het = np.exp(u[-1])
    diag = (U_REP_CE**2 * (VM + fp)**2 * x**2                         # Ce: repetibilidad por flacón
            + (d["Qe"] * d["sm"] / d["m"])**2 + (d["Qe"] * d["sV"] / d["V"])**2
            + (het * mu)**2)                                          # heterogeneidad flacón-a-flacón
    misma = d["grp"][:, None] == d["grp"][None, :]
    C_nivel = U_REP_CO**2 * np.outer(VM * Co, VM * Co) * misma          # Co: error propio del nivel
    a = VM * (Co - x) - fp * x                                          # calibración común a todas las lecturas
    C_comun = U_CAL**2 * np.outer(a, a)
    return diag, C_nivel, C_comun, mu


def cov_residuo(f, th, d, u):
    diag, C_nivel, C_comun, _ = comp_cov(f, th, d, u)
    return np.diag(diag) + C_nivel + C_comun


def nll(u, spec, d):
    th = np.exp(u[:-NV])
    mu = spec["f"](d["Ce"], *th)
    if not np.all(np.isfinite(mu)): return 1e12
    C = cov_residuo(spec["f"], th, d, u)
    if not np.all(np.isfinite(C)): return 1e12
    try: L = np.linalg.cholesky(C)
    except np.linalg.LinAlgError: return 1e12
    z = solve_triangular(L, d["Qe"] - mu, lower=True)
    return 0.5 * float(z @ z) + float(np.sum(np.log(np.diag(L)))) + 0.5 * len(z) * np.log(2 * np.pi)


def bounds_log(spec):
    lo = np.concatenate([np.log(spec["lo"]), np.log([1e-3])])
    hi = np.concatenate([np.log(spec["hi"]), np.log([2.0])])
    return lo, hi


def ajustar(spec, d, x0=None, n_rand=20, rng=None):
    lo, hi = bounds_log(spec)
    starts = []
    if x0 is not None:
        starts += [np.clip(u, lo, hi) for u in x0]
    else:
        try:
            ini = np.log(np.clip(spec["init"](d), spec["lo"], spec["hi"]))
            for s in (0.02, 0.05, 0.1, 0.3):
                starts.append(np.append(ini, np.log(s)))
        except Exception:
            pass
    rng = rng or np.random.default_rng(0)
    for _ in range(n_rand):
        starts.append(rng.uniform(lo, hi))
    best = None
    for u0 in starts:
        try:
            r = minimize(nll, u0, args=(spec, d), method="L-BFGS-B", bounds=list(zip(lo, hi)),
                         options=dict(maxiter=1000, ftol=1e-9))
        except Exception:
            continue
        if np.isfinite(r.fun) and r.fun < 1e11 and (best is None or r.fun < best.fun):
            best = r
    if best is None: return None
    u = best.x
    k, n = len(spec["names"]) + NV, len(d["Ce"])
    aicc = 2 * k + 2 * best.fun + (2 * k * (k + 1) / (n - k - 1) if n > k + 1 else np.inf)
    en_borde = [nm for nm, ui, a, b in zip(spec["names"] + ["σ"], u, lo, hi) if min(ui - a, b - ui) < 0.02]
    th = np.exp(u[:-NV])
    L = np.linalg.cholesky(cov_residuo(spec["f"], th, d, u))
    z = solve_triangular(L, d["Qe"] - spec["f"](d["Ce"], *th), lower=True)
    return dict(u=u, th=th, σ=float(np.exp(u[-1])), nll=float(best.fun), k=k, n=n,
                AICc=float(aicc), en_borde=en_borde, z=z)


def bootstrap_parametrico(spec, d, fit, B, rng):
    """Simula Qe* = f(Ce) + L·ε (incluye error compartido de Co) y reajusta."""
    mu = spec["f"](d["Ce"], *fit["th"])
    L = np.linalg.cholesky(cov_residuo(spec["f"], fit["th"], d, fit["u"]))
    out = []
    for _ in range(B):
        yb = mu + L @ rng.standard_normal(len(mu))
        if np.any(yb <= 0): continue
        db = dict(d); db["Qe"] = yb
        f = ajustar(spec, db, x0=[fit["u"]], n_rand=0, rng=rng)
        if f is not None: out.append(f["u"])
    return np.array(out)


# ═════════════ 4. VALIDACIÓN ═════════════
def test_rachas(z):
    n = len(z)
    if n < 2: return np.nan, np.nan
    s = (z > np.median(z)).astype(int)
    r = 1 + np.sum(np.diff(s) != 0); npos = s.sum(); nneg = n - npos
    if npos == 0 or nneg == 0: return np.nan, np.nan
    mu = 1 + 2 * npos * nneg / n
    sd = np.sqrt((2 * npos * nneg * (2 * npos * nneg - n)) / (n**2 * (n - 1)))
    if sd == 0: return np.nan, np.nan
    zr = (r - mu) / sd
    return zr, 2 * (1 - norm.cdf(abs(zr)))


def test_desvio_por_nivel(spec, d, fit):
    """Falta de ajuste (aprox.): ¿mejora el ajuste GLS al permitir un desplazamiento propio por nivel de Co?"""
    C = cov_residuo(spec["f"], fit["th"], d, fit["u"])
    L = np.linalg.cholesky(C)
    r = d["Qe"] - spec["f"](d["Ce"], *fit["th"])
    rw = solve_triangular(L, r, lower=True)
    ids = np.unique(d["grp"]); G = len(ids)
    A = (d["grp"][:, None] == ids[None, :]).astype(float)
    Aw = solve_triangular(L, A, lower=True)
    coef = np.linalg.lstsq(Aw, rw, rcond=None)[0]
    Qaug = float(np.sum((rw - Aw @ coef)**2)); Qmod = float(rw @ rw)
    df2 = len(r) - G - len(fit["th"])
    if df2 <= 0 or Qaug <= 0: return np.nan, np.nan
    F = ((Qmod - Qaug) / G) / (Qaug / df2)
    return F, 1 - fdist.cdf(F, G, df2)


def validar_supuestos(spec, d, fit, nombre):
    Ce, th, z = d["Ce"], fit["th"], fit["z"]
    R = dict(violaciones_criticas=[], violaciones_menores=[])

    _, pr = test_rachas(z[np.argsort(Ce)])
    if not np.isnan(pr) and pr < 0.01:
        R["violaciones_criticas"].append(f"Dependencia residual en z (rachas p={pr:.4f})")
    elif not np.isnan(pr) and pr < 0.05:
        R["violaciones_menores"].append(f"Tendencia a dependencia (p={pr:.3f})")

    ids = np.unique(d["grp"])
    zg = np.array([z[d["grp"] == i].sum() / np.sqrt((d["grp"] == i).sum()) for i in ids])
    if np.max(np.abs(zg)) > 2.5:
        R["violaciones_menores"].append(f"Nivel(es) mal ajustado(s): max|z̄√n|={np.max(np.abs(zg)):.1f}")

    F, p = test_desvio_por_nivel(spec, d, fit)
    if not np.isnan(p) and p < 0.01:
        R["violaciones_menores"].append(f"Falta de ajuste por nivel de Co (F={F:.1f}, p={p:.4f}; aprox.)")

    if 3 <= len(z) <= 5000 and shapiro(z)[1] < 0.01:
        R["violaciones_menores"].append(f"z no normales (Shapiro p={shapiro(z)[1]:.4f})")

    B = fit.get("boot")
    if B is not None and len(B) >= 30 and len(spec["names"]) >= 2:
        cm = np.corrcoef(np.exp(B[:, :-NV]).T)
        mc, pi, pj = 0.0, "", ""
        for i in range(len(spec["names"])):
            for j in range(i + 1, len(spec["names"])):
                if abs(cm[i, j]) > mc: mc, pi, pj = abs(cm[i, j]), spec["names"][i], spec["names"][j]
        if mc > 0.999:
            R["violaciones_criticas"].append(f"Multicolinealidad extrema corr({pi},{pj})={mc:.3f}")
        elif mc > 0.95:
            R["violaciones_menores"].append(f"Multicolinealidad alta corr({pi},{pj})={mc:.3f}")

    if nombre == "Langmuir" and th[0] / np.max(d["Qe"]) > 10:
        R["violaciones_menores"].append(f"Qmax >> Qe observado ({th[0]/np.max(d['Qe']):.1f}×)")
    elif nombre == "Freundlich" and th[1] < 1:
        R["violaciones_menores"].append("n < 1 → adsorción no favorable")
    elif nombre == "Sips" and th[2] > 0.95:
        R["violaciones_menores"].append("n ≈ 1 → Sips ≈ Langmuir")
    elif nombre == "Redlich_Peterson" and th[2] > 0.95:
        R["violaciones_menores"].append("β ≈ 1 → RP ≈ Langmuir")
    return R


# ═════════════ 5. ANÁLISIS POR CONDICIÓN ═════════════
def ratio_ic(lo, hi): return hi / lo if lo > 0 else np.inf


def analizar_condicion(cond, d, rng):
    print(f"\n{'='*90}\n{cond}: {len(d['Ce'])} flacones en {len(np.unique(d['grp']))} niveles de Co\n{'='*90}")
    res = {}
    for nombre, spec in MODELOS.items():
        k = len(spec["names"]) + NV
        if len(d["Ce"]) < k + 2:
            print(f"  {nombre:<17} omitido (pocos puntos)"); continue
        fit = ajustar(spec, d, rng=rng)
        if fit is None:
            print(f"  {nombre:<17} no convergió"); continue
        boot = bootstrap_parametrico(spec, d, fit, B_BOOT, rng)
        fit["boot"], fit["boot_ok"] = boot, (len(boot) / B_BOOT if B_BOOT else 0.0)
        if len(boot) >= 30:
            lo, hi = np.percentile(np.exp(boot[:, :-NV]), [2.5, 97.5], axis=0)
            fit["ic"] = {nm: (lo[i], hi[i]) for i, nm in enumerate(spec["names"])}
            fit["ic_sig"] = tuple(np.percentile(np.exp(boot[:, -1]), [2.5, 97.5]))
        else:
            fit["ic"], fit["ic_sig"] = {}, (np.nan, np.nan)

        val = validar_supuestos(spec, d, fit, nombre)
        motivos, npb = [], 0
        bordes = [b for b in fit["en_borde"] if not (nombre == "Redlich_Peterson" and b == "beta")]
        if bordes:
            motivos.append(f"parámetro(s) en el límite: {bordes}"); npb += len(bordes)
        for nm in spec["names"]:
            if nm in fit["ic"] and nm in ["Qmax", "KL", "K_RP"] and ratio_ic(*fit["ic"][nm]) > 50: npb += 1
        if "Qmax" in spec["names"] and nombre not in ["Sips", "Redlich_Peterson", "Khan"]:
            q = fit["th"][spec["names"].index("Qmax")]
            if q > 5 * d["Qe"].max():
                motivos.append(f"Qmax={q:.3g} >> Qe máx"); npb += 1
        if 0 < len(boot) < 0.8 * B_BOOT:
            motivos.append(f"bootstrap {fit['boot_ok']:.0%}"); npb += 1
        for v in val["violaciones_criticas"]:
            motivos.append(f"supuesto: {v}"); npb += 1
        fit["ident"], fit["val"] = npb <= 1, val
        res[nombre] = fit

        print(f"  {nombre:<17} AICc={fit['AICc']:8.2f}  h={fit['σ']:.3f}  {'OK' if fit['ident'] else 'NO'}  "
              f"({len(val['violaciones_criticas'])} críticas, {len(val['violaciones_menores'])} menores)")
        for v in val["violaciones_menores"]: print(f"     ⚠ {v}")
        for m in motivos: print(f"     · {m}")
    return res


def seleccionar(res):
    cand = {k: v for k, v in res.items() if v["ident"] and np.isfinite(v["AICc"])}
    if not cand:
        print("  [AVISO] sin identificables; se elige por AICc sin filtro.")
        cand = {k: v for k, v in res.items() if np.isfinite(v["AICc"])}
    amin = min(v["AICc"] for v in cand.values())
    delta = {k: v["AICc"] - amin for k, v in cand.items()}
    eq = [k for k, dl in delta.items() if dl < 2]
    return min(eq, key=lambda k: (len(MODELOS[k]["names"]), delta[k])), delta, eq


# ═════════════ 6. PLOTTING ═════════════
def graficar(datos, resultados, ganadores, rng):
    conds = sorted(ganadores); n = len(conds)
    fig, axes = plt.subplots(2, n, figsize=(6.5 * n, 8.5), squeeze=False, gridspec_kw={"height_ratios": [3, 1]})
    pal = plt.cm.tab10(np.arange(n))
    for j, cond in enumerate(conds):
        d, nm = datos[cond], ganadores[cond]
        spec, r = MODELOS[nm], resultados[cond][nm]
        ax, axr = axes[0, j], axes[1, j]
        dg, Cn, Cc, _mu = comp_cov(spec["f"], r["th"], d, r["u"])
        sq = np.sqrt(dg)                                              # per-flask uncertainty
        for gid in np.unique(d["grp"]):                               # level-shared error (Co + calibration)
            idx = d["grp"] == gid
            w = np.zeros(len(idx)); w[idx] = 1.0 / idx.sum()
            sh = float(np.sqrt(w @ (Cn + Cc) @ w))
            ax.errorbar([d["Ce"][idx].mean()], [d["Qe"][idx].mean()], yerr=[sh], fmt="none", ecolor="0.6", elinewidth=5,
                        alpha=0.35, capsize=0, zorder=2, label="Level-shared error (Co + calibration), ±1σ" if gid == np.unique(d["grp"])[0] else None)
        ax.errorbar(d["Ce"], d["Qe"], xerr=U_REP_CE * d["Ce"], yerr=sq, fmt="o", ms=6, capsize=3,
                    color=pal[j], zorder=5, label="Flasks (±1σ)")
        xg = np.linspace(0.3 * d["Ce"].min(), 1.08 * d["Ce"].max(), 300)
        B = r.get("boot")
        if B is not None and len(B) >= 30:
            curvas = np.array([spec["f"](xg, *np.exp(u[:-NV])) for u in B])
            clo, chi = np.percentile(curvas, [2.5, 97.5], axis=0)
            ax.fill_between(xg, clo, chi, color=pal[j], alpha=0.30, label="95% curve CI")
        ax.plot(xg, spec["f"](xg, *r["th"]), "-", color=pal[j], lw=2.2, label=f"{nm} (selected)")
        ax.set_title(f"{cond}  (n={len(d['Ce'])}, h={r['σ']:.2f})", fontweight="bold")
        ax.set_ylabel(r"$q_e$ (µg/mg)"); ax.grid(ls="--", alpha=.4); ax.legend(fontsize=7.5, loc="lower right")
        axr.axhline(0, color="k", lw=1); axr.axhline(2, color="r", ls=":"); axr.axhline(-2, color="r", ls=":")
        axr.scatter(d["Ce"], r["z"], color=pal[j])
        axr.set_xlabel(r"$C_e$ (µg/L)"); axr.set_ylabel("standardized residuals"); axr.grid(ls="--", alpha=.4)
    plt.tight_layout()
    fn = f"{OUT_PREFIX}_figura.png"; plt.savefig(fn, dpi=300, bbox_inches="tight")
    print(f"\nFigure saved: {fn}")
    if MOSTRAR: plt.show()
    plt.close("all")

def guardar_diagnostico_residuos(cond, nm, spec, d, r, out_path):
    mu = spec["f"](d["Ce"], *r["th"])
    res_raw = d["Qe"] - mu
    z = np.asarray(r["z"], dtype=float)

    fig, axes = plt.subplots(2, 2, figsize=(9, 7))

    axes[0, 0].scatter(mu, res_raw, s=25)
    axes[0, 0].axhline(0, color="k", lw=1)
    axes[0, 0].set(xlabel="Predicted Qe", ylabel="Raw residual", title=f"{cond} ({nm}) - Raw")

    axes[0, 1].scatter(d["Ce"], z, s=25)
    for yv in (-2, 0, 2):
        axes[0, 1].axhline(yv, color="r" if yv else "k", ls=":" if yv else "-")
    axes[0, 1].set(xlabel="Ce", ylabel="z (Cholesky)", title="Whitened residuals")

    if len(z) >= 3 and np.ptp(z) > 0:
        p_sw = shapiro(z).pvalue
        title_sw = f"Shapiro p={p_sw:.3f}"
    else:
        title_sw = "z distribution"
    axes[1, 0].hist(z, bins=min(10, max(5, len(z) // 2)), edgecolor="k", alpha=0.75)
    axes[1, 0].set(xlabel="z", ylabel="Frequency", title=title_sw)

    grp_labels = pd.Series(d["grp"]).astype(str)
    mean_z = pd.Series(z).groupby(grp_labels.values).mean()
    mean_z.plot(kind="bar", ax=axes[1, 1], edgecolor="k", alpha=0.8)
    axes[1, 1].axhline(0, color="k", lw=1)
    axes[1, 1].set(xlabel="Level (grp)", ylabel="Mean z", title="Mean z by level")

    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

def errores_delta_log(spec, d, fit):
    """IC 95% aproximado en escala natural vía Jacobiano + covarianza (respaldo si bootstrap < 30)."""
    u = fit["u"]
    n_p = len(spec["names"])
    eps = 1e-6
    def grad_nll(u_vec):
        g = np.zeros_like(u_vec)
        f0 = nll(u_vec, spec, d)
        for i in range(len(u_vec)):
            up = u_vec.copy(); up[i] += eps
            g[i] = (nll(up, spec, d) - f0) / eps
        return g
    # Hessiano numérico por diferencias finitas del gradiente
    H = np.zeros((len(u), len(u)))
    g0 = grad_nll(u)
    for j in range(len(u)):
        up = u.copy(); up[j] += eps
        H[:, j] = (grad_nll(up) - g0) / eps
    H = 0.5 * (H + H.T) + 1e-6 * np.eye(len(u))
    try:
        cov_u = np.linalg.inv(H)
    except np.linalg.LinAlgError:
        return {}, (np.nan, np.nan)
    se_u = np.sqrt(np.clip(np.diag(cov_u), 0.0, None))
    th = fit["th"]
    ic_th = {
        nm: (float(th[i] * np.exp(-1.96 * se_u[i])), float(th[i] * np.exp(1.96 * se_u[i])))
        for i, nm in enumerate(spec["names"])
    }
    h = fit["σ"]
    ic_h = (float(h * np.exp(-1.96 * se_u[-1])), float(h * np.exp(1.96 * se_u[-1])))
    return ic_th, ic_h


def exportar_tabla_todos_modelos(datos, resultados, out_csv="isotermas_todos_modelos.csv"):
    """Exporta AICc, ΔAICc, h e IC 95% para TODOS los modelos ajustados."""
    filas = []
    for cond, res in resultados.items():
        amin = min(v["AICc"] for v in res.values() if np.isfinite(v["AICc"]))
        for nm, fit in res.items():
            spec = MODELOS[nm]
            ic = fit.get("ic") or {}
            ic_h = fit.get("ic_sig", (np.nan, np.nan))
            if not ic or not np.all(np.isfinite(ic_h)):
                ic_delta, ic_h_delta = errores_delta_log(spec, datos[cond], fit)
                if not ic: ic = ic_delta
                if not np.all(np.isfinite(ic_h)): ic_h = ic_h_delta
            params_str = "; ".join(
                f"{p}={fit['th'][i]:.4g} [{ic.get(p,(np.nan,np.nan))[0]:.4g}, {ic.get(p,(np.nan,np.nan))[1]:.4g}]"
                for i, p in enumerate(spec["names"])
            )
            filas.append({
                "condicion": cond,
                "modelo": nm,
                "n": fit["n"],
                "k": fit["k"],
                "AICc": fit["AICc"],
                "dAICc": fit["AICc"] - amin,
                "h": fit["σ"],
                "h_IC95_lo": ic_h[0],
                "h_IC95_hi": ic_h[1],
                "identificable": fit["ident"],
                "boot_ok": fit.get("boot_ok", np.nan),
                "parametros_IC95": params_str,
            })
    df_out = pd.DataFrame(filas).sort_values(["condicion", "dAICc"])
    df_out.to_csv(out_csv, index=False)
    print(f"\nTabla completa (todos los modelos) guardada en: {out_csv}")
    print(df_out[["condicion", "modelo", "AICc", "dAICc", "h", "identificable"]].to_string(index=False))
    return df_out
# ═════════════ 7. MAIN ═════════════
def main():
    rng = np.random.default_rng(SEED)
    df = cargar_y_procesar(CSV_PATH)
    datos, resultados, ganadores = {}, {}, {}
    for cond in sorted(df["condicion"].unique()):
        d = pack(df[df["condicion"] == cond])
        res = analizar_condicion(cond, d, rng)
        if not res:
            print(f"\n⚠ {cond}: ningún modelo convergió"); continue
        g, delta, eq = seleccionar(res)
        r, spec = res[g], MODELOS[g]
        print(f"\n--- {cond}: selección ---\n  Equivalentes (ΔAICc<2): {eq}\n  Elegido: {g}\n  Parámetros:")
        for i, nm in enumerate(spec["names"]):
            lo, hi = r["ic"].get(nm, (np.nan, np.nan))
            print(f"    {nm:<8} = {r['th'][i]:.4g}   [{lo:.4g}, {hi:.4g}]")
        print(f"  h (CV entre flacones) = {r['σ']:.3f} [{r['ic_sig'][0]:.3f}, {r['ic_sig'][1]:.3f}]")
        datos[cond], resultados[cond], ganadores[cond] = d, res, g
    if not ganadores:
        print("\n❌ Ningún modelo convergió."); return
    graficar(datos, resultados, ganadores, rng)
    exportar_tabla_todos_modelos(datos, resultados, f"{OUT_PREFIX}_todos_modelos.csv")
    objetivos = ["DW-DE-Fe", "NW-DE-Fe", "NaCl-DE-Fe"]  # o ["DW-DE-Fe", "NW-DE-Fe"]

    from pathlib import Path
    out_dir = Path(r"C:/Users/Lucas/Documents/CNEA/Latex/Informe de Avance 2026-2027/python")
    out_dir.mkdir(parents=True, exist_ok=True)

    for cond in objetivos:
        if cond not in ganadores:
            continue
        nm = ganadores[cond]
        spec = MODELOS[nm]
        d = datos[cond]
        r = resultados[cond][nm]
        out_path = out_dir / f"{OUT_PREFIX}_diagnostico_{cond}.png"
        guardar_diagnostico_residuos(cond, nm, spec, d, r, str(out_path))
    print(f"\n{'='*90}\nANÁLISIS COMPLETADO\n{'='*90}")


if __name__ == "__main__":
    main()