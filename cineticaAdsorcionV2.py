#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Análisis completo de cinética de adsorción As(V) - 4 muestras específicas."""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter
from scipy.stats import t as student_t
from scipy.optimize import curve_fit, brentq
import warnings

# ═════════════ 0. CONFIGURACIÓN ═════════════
plt.rcParams.update({"font.family": "serif", "font.size": 10,
                     "axes.labelsize": 11, "axes.titlesize": 12})
warnings.filterwarnings('ignore', category=RuntimeWarning)

# ═════════════ 1. MODELOS CINÉTICOS (Robustos) ═════════════
def pfo(t, qe, k1):
    return qe * (1.0 - np.exp(-k1 * t))

def pso(t, qe, k2):
    return (qe**2 * k2 * t) / (1.0 + qe * k2 * t)

def elovich(t, alpha, beta):
    t_safe = np.maximum(t, 1e-6)
    arg = np.abs(alpha * beta * t_safe)
    return (1.0 / beta) * np.log(arg)

def ipd(t, kid, C):
    return kid * np.sqrt(np.maximum(t, 0)) + C

def avrami(t, qe, kAv, n):
    base = np.maximum(kAv * t, 0.0)
    return qe * (1.0 - np.exp(-(base**n)))

MODELOS_CINETICA = {
    'PFO':     dict(func=pfo,     beta0=[50, 0.01],      params=['qe', 'k1']),
    'PSO':     dict(func=pso,     beta0=[50, 0.001],     params=['qe', 'k2']),
    'Elovich': dict(func=elovich, beta0=[1.0, 0.5],      params=['alpha', 'beta']),
    'IPD':     dict(func=ipd,     beta0=[1.0, 5.0],      params=['kid', 'C']),
    'Avrami':  dict(func=avrami,  beta0=[50, 0.01, 1.0], params=['qe', 'kAv', 'n']),
}

# ═════════════ 2. UTILIDADES ═════════════
def interpretar_cv(cv):
    if np.isnan(cv): return "N/A"
    if cv < 5:    return "Excelente"
    if cv < 10:   return "Bueno"
    if cv < 20:   return "Aceptable"
    if cv < 30:   return "Alto"
    return "Muy alto"

def calcular_estadisticos(y, yp, sy, k):
    n, dof = len(y), len(y) - k
    ss_res = np.sum((y - yp)**2)
    ss_tot = np.sum((y - y.mean())**2)
    chi2 = np.sum(((y - yp)/sy)**2)
    r2 = 1 - ss_res/ss_tot if ss_tot > 0 else np.nan
    r2a = 1 - (ss_res/dof)/(ss_tot/(n-1)) if dof > 0 else np.nan
    rmse = np.sqrt(ss_res/n)
    chi2r = chi2/dof if dof > 0 else np.nan
    aic = 2*k + chi2
    aicc = aic + 2*k*(k+1)/(n-k-1) if n > k+1 else np.nan
    return r2, r2a, rmse, chi2r, aicc

# ═════════════ 3. CARGA Y AGRUPACIÓN ═════════════
def cargar_cinetica_real(csv_path):
    # Leer solo las primeras 14 columnas (ignorar columnas extra de Excel)
    df = pd.read_csv(csv_path, sep=";", usecols=range(10))
    
    # Asignar nombres de columnas explícitos
    df.columns = ['condicion', 'muestras', 't', 'peso1', 'peso2', 'peso3', 
                  'masa', 'vol_l', 'ct1', 'co1']
    
    # Filtrar filas con '#' en condicion
    mask_outlier = df['condicion'].astype(str).str.contains('#', na=False, regex=False)
    n_ignoradas = mask_outlier.sum()
    if n_ignoradas > 0:
        print(f"⚠ Se ignoraron {n_ignoradas} filas marcadas con '#'")
    df = df[~mask_outlier]
    
    # Verificar datos
    print(f"✓ Condiciones: {sorted(df['condicion'].unique())}")
    print(f"✓ Columnas: {list(df.columns)}")
    
    
    # Calcular qt
    df['qt'] = (df['co1'] - df['ct1']) * df['vol_l'] / df['masa']
    
    return df

def agrupar_cinetica(df):
    grupos = []
    # Promedio inter-muestras (agrupando por condición y tiempo)
    for (cond, t), sub in df.groupby(['condicion', 't']):
        n = len(sub)
        qt_mean = sub['qt'].mean()
        qt_std = sub['qt'].std(ddof=1) if n > 1 else np.nan
        
        if n > 1:
            tc = student_t.ppf(0.975, n - 1)
            qt_ci95 = tc * qt_std / np.sqrt(n)
        else:
            qt_ci95 = np.nan
            
        grupos.append({
            'condicion': cond, 't': t, 'n_muestras': n,
            'co_mean': sub['co1'], 'qt_mean': qt_mean,
            'qt_std': qt_std, 'qt_ci95': qt_ci95,
        })
    st = pd.DataFrame(grupos)
    
    # Piso de error basado en 1% del valor absoluto
    st['sy'] = np.maximum(st['qt_std'].fillna(0.0), 0.01 * np.abs(st['qt_mean']) + 1e-6)
    return st

def reportar_estadisticas(st):
    print(f"\n{'='*80}\n📈 ESTADÍSTICAS CINÉTICAS\n{'='*80}")
    for cond in sorted(st['condicion'].unique()):
        s = st[st['condicion'] == cond]
        print(f"\n🔬 {cond}")
        print(f"  {'t(min)':>7} │ {'n':>2} │ {'qt_mean':>10} {'qt_std':>9} {'CV(%)':>14}")
        print("  " + "─"*55)
        for _, r in s.iterrows():
            cv_val = (r['qt_std'] / r['qt_mean'] * 100) if (r['qt_std'] and r['qt_mean'] != 0) else np.nan
            cv_txt = (f"{cv_val:>6.2f}% [{interpretar_cv(cv_val):>9}]" 
                      if np.isfinite(cv_val) else "     n/a (n=1)   ")
            print(f"  {r['t']:>7.0f} │ {r['n_muestras']:>2} │ {r['qt_mean']:>10.4f} {(r['qt_std'] if np.isfinite(r['qt_std']) else np.nan):>9.4f} {cv_txt}")

# ═════════════ 4. AJUSTE DE MODELOS ═════════════
def valido_fisico_cinetica(nombre, p):
    if not np.all(np.isfinite(p)): return False
    if nombre in ('PFO', 'PSO', 'Avrami'): return p[0] > 0 and p[1] > 0
    if nombre == 'Elovich': return p[0] > 0 and p[1] > 0
    if nombre == 'IPD': return p[0] > 0
    return True

def estimar_p0_pso(t, qt):
    mask = qt > 0
    if mask.sum() < 3: return [qt.max(), 0.001]
    m, b = np.polyfit(t[mask], t[mask]/qt[mask], 1)
    if m <= 0: return [qt.max(), 0.001]
    qe_est = max(1.0 / m, qt.max())
    k2_est = 1.0 / (b * qe_est**2) if b > 0 else 0.001
    return [qe_est, k2_est]

def estimar_p0_pfo(t, qt):
    qe_est = qt.max() * 1.1
    mask = (qe_est - qt) > 0
    if mask.sum() < 3: return [qe_est, 0.01]
    m, b = np.polyfit(t[mask], np.log(qe_est - qt[mask]), 1)
    return [qe_est, -m if m < 0 else 0.01]

def ajustar_modelos_cinetica(df_stats):
    resultados = {}
    for cond, sub in df_stats.groupby('condicion'):
        print(f"\n📐 AJUSTE CINÉTICO: {cond}")
        t_vals = sub['t'].values.astype(float)
        qt_vals = sub['qt_mean'].values.astype(float)
        sy = sub['sy'].values.astype(float)
        resultados[cond] = {}
        
        for nombre, cfg in MODELOS_CINETICA.items():
            k = len(cfg['params'])
            if len(t_vals) < k + 2: continue
            
            if nombre == 'Elovich':
                mask = t_vals > 0
                t_fit, qt_fit, sy_fit = t_vals[mask], qt_vals[mask], sy[mask]
            else:
                t_fit, qt_fit, sy_fit = t_vals, qt_vals, sy
            
            if nombre == 'PSO': beta0 = estimar_p0_pso(t_fit, qt_fit)
            elif nombre == 'PFO': beta0 = estimar_p0_pfo(t_fit, qt_fit)
            elif nombre == 'Avrami': beta0 = [qt_fit.max() * 1.1, 0.01, 1.0]
            elif nombre == 'IPD': beta0 = [(qt_fit.max() - qt_fit.min()) / np.sqrt(t_fit.max() + 1e-9), qt_fit.min()]
            else: beta0 = cfg['beta0']
            
            try:
                popt, pcov = curve_fit(cfg['func'], t_fit, qt_fit, p0=beta0, sigma=sy_fit, absolute_sigma=True, maxfev=10000)
                perr = np.sqrt(np.diag(pcov))
                yp = cfg['func'](t_fit, *popt)
                r2, r2a, rmse, chi2r, aicc = calcular_estadisticos(qt_fit, yp, sy_fit, k)
                valido = valido_fisico_cinetica(nombre, popt)
                
                resultados[cond][nombre] = dict(
                    params=dict(zip(cfg['params'], popt)), params_err=dict(zip(cfg['params'], perr)),
                    R2=r2, R2_adj=r2a, RMSE=rmse, chi2_red=chi2r, AICc=aicc,
                    func=cfg['func'], popt=popt, n_points=len(t_fit), valido=valido, success=True,
                    t_fit=t_fit, qt_fit=qt_fit, yp=yp, sy_fit=sy_fit, pcov=pcov
                )
                v = "✓" if (valido and r2 > 0.7) else "⚠"
                print(f"  {v} {nombre:10s}: R²={r2:.4f}, AICc={aicc:.2f}")
            except Exception:
                pass
    return resultados
def calcular_banda_ic95_simple(t_curve, cfg, popt, pcov, alpha=0.05):
    """
    Calcula banda IC 95% usando aproximación lineal (delta method).
    Más simple y directo que Monte Carlo.
    """
    from scipy.stats import t as student_t
    
    # Evaluar curva con parámetros óptimos
    y_pred = cfg['func'](t_curve, *popt)
    
    # Calcular Jacobiano (derivadas parciales de y respecto a cada parámetro)
    # Usamos diferencias finitas
    n_params = len(popt)
    n_points = len(t_curve)
    J = np.zeros((n_points, n_params))
    
    eps = 1e-6
    for i in range(n_params):
        popt_plus = popt.copy()
        popt_plus[i] += eps
        y_plus = cfg['func'](t_curve, *popt_plus)
        J[:, i] = (y_plus - y_pred) / eps
    
    # Varianza de la predicción: sigma²_y = J @ pcov @ J^T
    var_y = np.array([J[i] @ pcov @ J[i] for i in range(n_points)])
    
    # Factor t-Student para IC 95%
    dof = max(len(t_curve) - n_params, 1)  # Aproximado
    t_factor = student_t.ppf(1 - alpha/2, dof)
    
    # Banda IC 95%
    y_upper = y_pred + t_factor * np.sqrt(var_y)
    y_lower = y_pred - t_factor * np.sqrt(var_y)
    
    return y_lower, y_upper, y_pred

def seleccionar_mejor_modelo(res_cin):
    mejores = {}
    for cond, resd in res_cin.items():
        validos = {k: v for k, v in resd.items() if v['success'] and v['valido'] and np.isfinite(v.get('AICc', np.nan)) and v['R2'] > 0.7}
        if not validos: 
            print(f"  ⚠ {cond}: sin modelos válidos (R² < 0.7 o parámetros no físicos)"); continue
        orden = sorted(validos, key=lambda k: validos[k]['AICc'])
        amin = validos[orden[0]]['AICc']
        candidatos = [k for k in orden if validos[k]['AICc'] - amin < 2]
        mejor = min(candidatos, key=lambda k: len(validos[k]['popt']))
        mejores[cond] = mejor
        print(f"  ✓ {cond}: {mejor} (AICc={validos[mejor]['AICc']:.2f}, R²={validos[mejor]['R2']:.4f})")
    return mejores

# ═════════════ 5. GRÁFICOS ═════════════
def graficar_4_muestras_1x4(df_stats, res_cin, mejores, bootstrap_results, sigma_int_dict, rng=None):
    if rng is None: rng = np.random.default_rng(2026)
    
    condiciones_objetivo = ['DW-DE-Fe', 'NaCl-DE', 'NaCl-DE-Fe', 'NW-DE-Fe']
    condiciones = [c for c in condiciones_objetivo if c in df_stats['condicion'].values]
    n_cond = len(condiciones)  # ← Asegúrate de que esta línea esté así
    
    # DEBUG: Ver cuántas condiciones hay realmente
    print(f"DEBUG: condiciones_objetivo = {condiciones_objetivo}")
    print(f"DEBUG: condiciones en df_stats = {list(df_stats['condicion'].unique())}")
    print(f"DEBUG: condiciones a graficar = {condiciones}")
    print(f"DEBUG: n_cond = {n_cond}")
    
    if n_cond == 0:
        print("⚠ No hay condiciones válidas para graficar.")
        return
    
    y_max_global = 0
    for cond in condiciones:
        sub = df_stats[df_stats['condicion'] == cond]
        yerr_data = sub['qt_std'].values if 'qt_std' in sub.columns else np.zeros(len(sub))
        yerr_data = np.nan_to_num(yerr_data, nan=0.1)
        y_max_cond = (sub['qt_mean'] + yerr_data).max()
        y_max_global = max(y_max_global, y_max_cond)
    y_max_global *= 1.15
    
    # Crear figura con n_cond columnas
    fig, axes = plt.subplots(1, n_cond, figsize=(5.5 * n_cond, 5.5), squeeze=False)
    
    colores = {'DW-DE-Fe': '#1f77b4', 'NaCl-DE': '#2ca02c', 'NaCl-DE-Fe': '#d62728', 'NW-DE-Fe': '#9467bd'}
    
    for j, cond in enumerate(condiciones):
        sub = df_stats[df_stats['condicion'] == cond]
        color = colores.get(cond, 'gray')
        ax = axes[0, j]  # ← Aquí fallaba porque axes tenía menos columnas que elementos en condiciones
        
        yerr_data = sub['qt_std'].values if 'qt_std' in sub.columns else np.zeros(len(sub))
        yerr_data = np.nan_to_num(yerr_data, nan=0.1)
        ax.errorbar(sub['t'].values, sub['qt_mean'].values, yerr=yerr_data,
                    fmt='o', ms=6, capsize=3, color=color, zorder=5, label='Data (±1σ)')
        
        if cond in mejores and cond in res_cin:
            mejor = mejores[cond]
            r = res_cin[cond][mejor]
            cfg = MODELOS_CINETICA[mejor]
            popt = r.get('popt')
            
            if popt is not None and np.all(np.isfinite(popt)):
                t_max = sub['t'].max()
                t_min_plot = max(sub['t'].min(), 1.0)
                t_curve = np.linspace(t_min_plot, t_max * 1.05, 300)
                
                try:
                    y_curve = cfg['func'](t_curve, *popt)
                    mask_finite = np.isfinite(y_curve)
                    ax.plot(t_curve[mask_finite], y_curve[mask_finite], '-', 
                           color=color, lw=2.2, label=f'{mejor} (R²={r["R2"]:.3f})')
                except Exception: pass
                
                pcov = r.get('pcov')
                if pcov is not None and np.all(np.isfinite(pcov)):
                    try:
                        n_pts = r['n_points']
                        k_params = len(popt)
                        dof = max(n_pts - k_params, 1)
                        t_factor = student_t.ppf(0.975, dof)
                        
                        y_pred = cfg['func'](t_curve, *popt)
                        n_points = len(t_curve)
                        J = np.zeros((n_points, k_params))
                        eps = 1e-6
                        for i in range(k_params):
                            popt_plus = popt.copy()
                            popt_plus[i] += eps
                            y_plus = cfg['func'](t_curve, *popt_plus)
                            J[:, i] = (y_plus - y_pred) / eps
                        
                        var_modelo = np.array([J[i] @ pcov @ J[i] for i in range(n_points)])
                        
                        s_int = sigma_int_dict.get(cond, {}).get(mejor, 0.05)
                        
                        var_pred = var_modelo + s_int**2
                        sigma_pred = np.sqrt(var_pred)
                        
                        y_upper = y_pred + t_factor * sigma_pred
                        y_lower = y_pred - t_factor * sigma_pred
                        
                        y_lower = np.maximum(y_lower, 0)
                        
                        ax.fill_between(t_curve, y_lower, y_upper, 
                                       color=color, alpha=0.20, 
                                       label=f"Prediction 95% (σ_int={s_int:.3f})")
                        print(f"  {cond}: banda de predicción con σ_int={s_int:.3f}, t={t_factor:.2f}")
                    except Exception as e:
                        print(f"⚠ {cond}: error en bandas: {e}")
        
        ax.set_title(f"{cond}\n(n={len(sub)})", fontweight="bold", fontsize=11)
        ax.set_xlabel(r"$t$ (min)", fontsize=10)
        if j == 0: ax.set_ylabel(r"$q_t$ (µg/mg)", fontsize=10)
        ax.set_ylim(0, y_max_global)
        ax.grid(ls="--", alpha=0.4)
        ax.legend(fontsize=7, loc="lower right")
        
        tiempos_exp = sorted(sub['t'].unique())
        ax.set_xticks(tiempos_exp)
        ax.set_xticklabels([f'{int(t)}' for t in tiempos_exp], rotation=45, ha='right', fontsize=8)
    
    plt.tight_layout()
    fn = "cinetica_1x4.png"
    plt.savefig(fn, dpi=300, bbox_inches="tight")
    print(f"\n📊 Figura 1x4 guardada: {fn}")
    plt.show()
    plt.close("all")

def graficar_4_muestras_2x2(df_stats, res_cin, mejores, bootstrap_results, sigma_int_dict, rng=None):
    if rng is None: rng = np.random.default_rng(2026)
    
    condiciones_objetivo = ['DW-DE-Fe', 'NaCl-DE', 'NaCl-DE-Fe', 'NW-DE-Fe']
    condiciones = [c for c in condiciones_objetivo if c in df_stats['condicion'].values]
    
    # Forzamos layout 2x2 (asumiendo que hay 4 condiciones)
    fig, axes = plt.subplots(2, 2, figsize=(8, 8), squeeze=False)
    
    colores = {'DW-DE-Fe': '#1f77b4', 'NaCl-DE': '#2ca02c', 'NaCl-DE-Fe': '#d62728', 'NW-DE-Fe': '#9467bd'}
    
    # Calcular rango global Y
    y_max_global = 0
    for cond in condiciones:
        sub = df_stats[df_stats['condicion'] == cond]
        yerr_data = sub['qt_std'].values if 'qt_std' in sub.columns else np.zeros(len(sub))
        yerr_data = np.nan_to_num(yerr_data, nan=0.1)
        y_max_cond = (sub['qt_mean'] + yerr_data).max()
        y_max_global = max(y_max_global, y_max_cond)
    y_max_global *= 1.15
    
    for j, cond in enumerate(condiciones):
        # Mapeo de índice lineal (0,1,2,3) a coordenadas 2D (fila, columna)
        row = j // 2
        col = j % 2
        ax = axes[row, col]
        
        sub = df_stats[df_stats['condicion'] == cond]
        color = colores.get(cond, 'gray')
        
        yerr_data = sub['qt_std'].values if 'qt_std' in sub.columns else np.zeros(len(sub))
        yerr_data = np.nan_to_num(yerr_data, nan=0.1)
        ax.errorbar(sub['t'].values, sub['qt_mean'].values, yerr=yerr_data,
                    fmt='o', ms=6, capsize=3, color=color, zorder=5, label='Data (±1σ)')
        
        if cond in mejores and cond in res_cin:
            mejor = mejores[cond]
            r = res_cin[cond][mejor]
            cfg = MODELOS_CINETICA[mejor]
            popt = r.get('popt')
            
            if popt is not None and np.all(np.isfinite(popt)):
                t_max = sub['t'].max()
                t_min_plot = max(sub['t'].min(), 1.0)
                t_curve = np.linspace(t_min_plot, t_max * 1.05, 300)
                
                try:
                    y_curve = cfg['func'](t_curve, *popt)
                    mask_finite = np.isfinite(y_curve)
                    ax.plot(t_curve[mask_finite], y_curve[mask_finite], '-', 
                           color=color, lw=2.2, label=f'{mejor} (R²={r["R2"]:.3f})')
                except Exception: pass
                
                pcov = r.get('pcov')
                if pcov is not None and np.all(np.isfinite(pcov)):
                    try:
                        n_pts = r['n_points']
                        k_params = len(popt)
                        dof = max(n_pts - k_params, 1)
                        t_factor = student_t.ppf(0.975, dof)
                        
                        y_pred = cfg['func'](t_curve, *popt)
                        n_points = len(t_curve)
                        J = np.zeros((n_points, k_params))
                        eps = 1e-6
                        for i in range(k_params):
                            popt_plus = popt.copy()
                            popt_plus[i] += eps
                            y_plus = cfg['func'](t_curve, *popt_plus)
                            J[:, i] = (y_plus - y_pred) / eps
                        
                        var_modelo = np.array([J[i] @ pcov @ J[i] for i in range(n_points)])
                        s_int = sigma_int_dict.get(cond, {}).get(mejor, 0.05)
                        var_pred = var_modelo + s_int**2
                        sigma_pred = np.sqrt(var_pred)
                        
                        y_upper = y_pred + t_factor * sigma_pred
                        y_lower = np.maximum(y_pred - t_factor * sigma_pred, 0)
                        
                        ax.fill_between(t_curve, y_lower, y_upper, 
                                       color=color, alpha=0.20, 
                                       label=f"Prediction 95% (σ_int={s_int:.3f})")
                    except Exception as e:
                        print(f"⚠ {cond}: error en bandas: {e}")
        
        ax.set_title(f"{cond}\n(n={len(sub)})", fontweight="bold", fontsize=11)
        ax.set_xlabel(r"$t$ (min)", fontsize=10)
        # Poner ylabel solo en la columna izquierda (col == 0)
        if col == 0: ax.set_ylabel(r"$q_t$ (µg/mg)", fontsize=10)
        ax.set_ylim(0, y_max_global)
        ax.grid(ls="--", alpha=0.4)
        ax.legend(fontsize=7, loc="lower right")
        
        tiempos_exp = sorted(sub['t'].unique())
        #ax.set_xscale('log')
        ax.set_xticks(tiempos_exp)
        ax.set_xticklabels([f'{int(t)}' for t in tiempos_exp], rotation=90, ha='right', fontsize=8)

    # Si hay menos de 4 condiciones, ocultar los subplots vacíos
    for j in range(len(condiciones), 4):
        row = j // 2
        col = j % 2
        axes[row, col].axis('off')

    plt.tight_layout()
    fn = "cinetica_2x2.png"
    plt.savefig(fn, dpi=300, bbox_inches="tight")
    print(f"\n📊 Figura 2x2 guardada: {fn}")
    plt.show()
    plt.close("all")

def graficar_cinetica_unificada(df_stats, res_cin, mejores, sigma_int_dict, rng=None):
    """
    Unifica las 4 condiciones cinéticas en un solo gráfico sin bandas de confianza.
    Solo puntos experimentales (±1σ) + curvas de modelos.
    """
    if rng is None:
        rng = np.random.default_rng(2026)
    
    condiciones_objetivo = ['DW-DE-Fe', 'NaCl-DE', 'NaCl-DE-Fe', 'NW-DE-Fe']
    condiciones = [c for c in condiciones_objetivo if c in df_stats['condicion'].values]
    
    fig, ax = plt.subplots(1, 1, figsize=(5, 5))
    
    colores = {
        'DW-DE-Fe': '#1f77b4',    # azul
        'NaCl-DE': '#2ca02c',     # verde
        'NaCl-DE-Fe': '#d62728',  # rojo
        'NW-DE-Fe': '#9467bd'     # violeta
    }
    
    # Calcular rango global Y
    y_max_global = 0
    for cond in condiciones:
        sub = df_stats[df_stats['condicion'] == cond]
        yerr_data = sub['qt_std'].values if 'qt_std' in sub.columns else np.zeros(len(sub))
        yerr_data = np.nan_to_num(yerr_data, nan=0.1)
        y_max_cond = (sub['qt_mean'] + yerr_data).max()
        y_max_global = max(y_max_global, y_max_cond)
    y_max_global *= 1.15
    
    # Ticks de tiempo (unificados)
    tiempos_exp = sorted(df_stats['t'].unique())
    
    for cond in condiciones:
        sub = df_stats[df_stats['condicion'] == cond]
        color = colores.get(cond, 'gray')
        
        # Datos experimentales con barras de error
        yerr_data = sub['qt_std'].values if 'qt_std' in sub.columns else np.zeros(len(sub))
        yerr_data = np.nan_to_num(yerr_data, nan=0.1)
        ax.errorbar(sub['t'].values, sub['qt_mean'].values, yerr=yerr_data,
                    fmt='o', ms=6, capsize=3, color=color, zorder=5,
                    label=f'{cond} (data)')
        
        # Curva del modelo (sin bandas)
        if cond in mejores and cond in res_cin:
            mejor = mejores[cond]
            r = res_cin[cond][mejor]
            cfg = MODELOS_CINETICA[mejor]
            popt = r.get('popt')
            
            if popt is not None and np.all(np.isfinite(popt)):
                t_max = sub['t'].max()
                t_min_plot = max(sub['t'].min(), 1.0)
                t_curve = np.linspace(t_min_plot, t_max * 1.05, 300)
                
                try:
                    y_curve = cfg['func'](t_curve, *popt)
                    mask_finite = np.isfinite(y_curve)
                    ax.plot(t_curve[mask_finite], y_curve[mask_finite], '-', 
                           color=color, lw=2.2, zorder=3,
                           label=f'{cond} ({mejor}, R²={r["R2"]:.3f})')
                except Exception:
                    pass
    
    # Ejes y formato
    ax.set_xlabel(r"$t$ (min)", fontsize=11)
    ax.set_ylabel(r"$q_t$ (µg/mg)", fontsize=11)
    ax.set_ylim(0, y_max_global)
    ax.set_xticks(tiempos_exp)
    ax.set_xticklabels([f'{int(t)}' for t in tiempos_exp], rotation=45, ha='right', fontsize=9)
    ax.grid(ls="--", alpha=0.4)
    ax.legend(fontsize=8, loc="lower right", ncol=2)
    
    plt.tight_layout()
    fn = "cinetica_unificada.png"
    plt.savefig(fn, dpi=300, bbox_inches="tight")
    print(f"\n📊 Figura unificada guardada: {fn}")
    plt.show()
    plt.close("all")

def graficar_todas_juntas(df_stats, res_cin, mejores, bootstrap_results, sigma_int_dict, rng=None):
    """
    Gráfico comparativo: solo datos experimentales con barras de error (±1σ).
    Eje Y unificado para comparar cinéticas entre muestras.
    """
    condiciones_objetivo = ['DW-DE-Fe', 'NaCl-DE', 'NaCl-DE-Fe', 'NW-DE-Fe']
    condiciones = [c for c in condiciones_objetivo if c in df_stats['condicion'].values]
    
    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    
    colores = {
        'DW-DE-Fe': '#1f77b4',
        'NaCl-DE': '#2ca02c',
        'NaCl-DE-Fe': '#d62728',
        'NW-DE-Fe': '#9467bd',
    }
    markers = {'DW-DE-Fe': 'o', 'NaCl-DE': 's', 'NaCl-DE-Fe': '^', 'NW-DE-Fe': 'D'}

    y_max_global = 0
    for cond in condiciones:
        sub = df_stats[df_stats['condicion'] == cond]
        yerr_data = sub['qt_std'].values if 'qt_std' in sub.columns else np.zeros(len(sub))
        yerr_data = np.nan_to_num(yerr_data, nan=0.1)
        y_max_cond = (sub['qt_mean'] + yerr_data).max()
        y_max_global = max(y_max_global, y_max_cond)
    y_max_global *= 1.15

    for cond in condiciones:
        sub = df_stats[df_stats['condicion'] == cond]
        color = colores.get(cond, 'gray')
        marker = markers.get(cond, 'o')

        yerr_data = sub['qt_std'].values if 'qt_std' in sub.columns else np.zeros(len(sub))
        yerr_data = np.nan_to_num(yerr_data, nan=0.1)

        ax.errorbar(
            sub['t'].values,
            sub['qt_mean'].values,
            yerr=yerr_data,
            fmt=marker,
            ms=4,
            capsize=2,
            elinewidth=0.8,
            markeredgewidth=0.8,
            color=color,
            zorder=5,
            label=f'{cond} (n={len(sub)})',
            alpha=0.9,
            linestyle='-',
            linewidth=1.1,
        )

    ax.set_xlabel('Time (min)', fontsize=8.5, labelpad=2)
    ax.set_ylabel(r'$q_t$ ($\mu\mathrm{g\ mg}^{-1}$)', fontsize=8.5, labelpad=2)

    ax.set_ylim(0, y_max_global)
    ax.tick_params(axis='y', labelsize=7.5, length=2.5, pad=2)

    todos_tiempos = sorted(df_stats['t'].unique())
    
    #ax.set_xscale('log')
    todos_tiempos = sorted(df_stats['t'].unique())
    ax.set_xticks(todos_tiempos)
    ax.xaxis.set_major_formatter(ScalarFormatter())
    ax.ticklabel_format(axis='x', style='plain')
    ax.set_xticklabels([f'{int(t)}' for t in todos_tiempos], rotation=90, ha='right', fontsize=7)

    ax.legend(
        fontsize=6.5,
        loc='lower right',
        frameon=True,
        facecolor='white',
        edgecolor='none',
        framealpha=0.8,
        ncol=2,
        markerscale=0.75,
        handlelength=1.1,
        handletextpad=0.35,
        columnspacing=0.6,
        labelspacing=0.25,
        borderpad=0.25,
    )
    ax.grid(ls='--', alpha=0.35, linewidth=0.6)

    fn = 'cinetica_todas_juntas_datos.png'
    plt.savefig(fn, dpi=300, bbox_inches='tight', pad_inches=0.02)
    print(f"Figura conjunta (solo datos) guardada: {fn}")
    plt.show()

# ═════════════ 6. BOOTSTRAP Y SIGMA INT ═════════════
def bootstrap_general(df_stats, cond, cfg, popt, B=500, seed=42):
    sub = df_stats[df_stats['condicion'] == cond]
    mask = sub['t'].values > 0
    t, qt, sy = sub['t'].values[mask], sub['qt_mean'].values[mask], sub['sy'].values[mask]
    rng = np.random.default_rng(seed)
    muestras = []
    
    for _ in range(B):
        qt_b = qt + rng.normal(0, sy)
        try:
            popt_b, _ = curve_fit(cfg['func'], t, qt_b, p0=popt, sigma=sy, absolute_sigma=True, maxfev=5000)
            if all(popt_b[i] > 0 for i, p in enumerate(cfg['params']) if p in ['alpha', 'beta', 'qe', 'k1', 'k2', 'kAv', 'n', 'kid']):
                muestras.append(popt_b)
        except: continue
    return np.array(muestras) if len(muestras) >= 50 else None

def estimar_sigma_int(df_stats, cond, cfg, popt, sigma_min=0.05):
    sub = df_stats[df_stats['condicion'] == cond]
    mask = sub['t'].values > 0 if cfg['func'].__name__ == 'elovich' else np.ones(len(sub), dtype=bool)
    t, qt, sy = sub['t'].values[mask], sub['qt_mean'].values[mask], sub['sy'].values[mask]
    yp = cfg['func'](t, *popt)
    residuo = qt - yp
    dof = len(t) - len(popt)
    chi2_red = np.sum((residuo / sy)**2) / dof
    if chi2_red <= 1.0: return sigma_min
    try:
        def chi2_target(s_int): return np.sum((residuo / np.sqrt(sy**2 + s_int**2))**2) / dof - 1.0
        return brentq(chi2_target, 0.0, np.max(np.abs(residuo)), xtol=1e-6)
    except: return np.std(residuo) / 2

import numpy as np
import matplotlib.pyplot as plt

def graficar_especiacion_y_cinetica(df_stats, res_cin, mejores, bootstrap_results, sigma_int_dict, rng=None):
    """
    Gráfico compuesto: Especiación del agua natural (izq) vs Cinéticas de adsorción (der).
    """
    if rng is None: rng = np.random.default_rng(2026)
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6), 
                                   gridspec_kw={'width_ratios': [1, 1.2]},
                                   constrained_layout=True)
    
    # ══════════════════════════════════════════════════════════════════════
    # PANEL IZQUIERDO: ESPECIACIÓN DEL AGUA NATURAL (NW)
    # ══════════════════════════════════════════════════════════════════════
    
    # Datos de especiación (% de la concentración total del componente)
    # Formato: (Nombre del componente, % Forma Libre/Competitiva, % Complejada/Neutra)
    especies_data = [
        ('Carbonatos\n(HCO₃⁻/CO₃²⁻)', 96.1, 3.9),   # 94.9 + 1.2 = 96.1 libre
        ('Sulfatos\n(SO₄²⁻)',         87.0, 13.0),   # 87.0 libre
        ('Fluoruros\n(F⁻)',           96.5, 3.5),    # 96.5 libre
        ('Cloruros\n(Cl⁻)',           99.5, 0.5),    # 99.5 libre
        ('Arsénico(V)\n(HAsO₄²⁻)',    99.9, 0.1),    # 96.5 + 3.4 = 99.9 libre
    ]
    
    componentes = [d[0] for d in especies_data]
    libre = [d[1] for d in especies_data]
    complejado = [d[2] for d in especies_data]
    
    y_pos = np.arange(len(componentes))
    height = 0.6
    
    # Barras apiladas
    bars1 = ax1.barh(y_pos, libre, height, label='Forma libre (competitiva)', color='#2ca02c', alpha=0.85)
    bars2 = ax1.barh(y_pos, complejado, height, left=libre, label='Complejada / Neutra', color='#c7c7c7', alpha=0.85)
    
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(componentes, fontsize=9)
    ax1.invert_yaxis()  # Pone Carbonatos arriba
    ax1.set_xlabel('Distribución de especies en solución (%)', fontsize=10)
    ax1.set_title('Especiación iónica del Agua Natural (NW)', fontweight='bold', fontsize=11)
    ax1.set_xlim(0, 105)
    ax1.legend(loc='lower right', fontsize=8, framealpha=0.9)
    ax1.grid(axis='x', ls='--', alpha=0.4)
    
    # Etiquetas dentro de las barras
    for i, (l, c) in enumerate(zip(libre, complejado)):
        if l > 15:
            ax1.text(l/2, i, f'{l}%', ha='center', va='center', color='white', fontweight='bold', fontsize=8)
        if c > 5:
            ax1.text(l + c/2, i, f'{c}%', ha='center', va='center', color='black', fontsize=8)

    # ══════════════════════════════════════════════════════════════════════
    # PANEL DERECHO: CURVAS CINÉTICAS
    # ══════════════════════════════════════════════════════════════════════
    
    condiciones_objetivo = ['DW-DE-Fe', 'NaCl-DE-Fe', 'NW-DE-Fe'] # Excluimos NaCl-DE para limpiar el gráfico
    condiciones = [c for c in condiciones_objetivo if c in df_stats['condicion'].values]
    
    colores = {'DW-DE-Fe': '#1f77b4', 'NaCl-DE-Fe': '#d62728', 'NW-DE-Fe': '#9467bd'}
    markers = {'DW-DE-Fe': 'o', 'NaCl-DE-Fe': '^', 'NW-DE-Fe': 'D'}
    
    # Calcular rango global Y
    y_max_global = 0
    for cond in condiciones:
        sub = df_stats[df_stats['condicion'] == cond]
        yerr_data = sub['qt_std'].values if 'qt_std' in sub.columns else np.zeros(len(sub))
        y_max_global = max(y_max_global, (sub['qt_mean'] + yerr_data).max())
    y_max_global *= 1.15
    
    for cond in condiciones:
        sub = df_stats[df_stats['condicion'] == cond]
        color = colores.get(cond, 'gray')
        marker = markers.get(cond, 'o')
        
        yerr_data = sub['qt_std'].values if 'qt_std' in sub.columns else np.zeros(len(sub))
        ax2.errorbar(sub['t'].values, sub['qt_mean'].values, yerr=yerr_data,
                     fmt=marker, ms=6, capsize=3, color=color, zorder=5, 
                     label=f'{cond} datos', alpha=0.8)
        
        if cond in mejores and cond in res_cin:
            mejor = mejores[cond]
            r = res_cin[cond][mejor]
            cfg = MODELOS_CINETICA[mejor] # Asumiendo que tenés este dict global
            popt = r.get('popt')
            
            if popt is not None and np.all(np.isfinite(popt)):
                t_max = sub['t'].max()
                t_curve = np.linspace(max(sub['t'].min(), 1.0), t_max * 1.05, 300)
                try:
                    y_curve = cfg['func'](t_curve, *popt)
                    mask_finite = np.isfinite(y_curve)
                    ax2.plot(t_curve[mask_finite], y_curve[mask_finite], '-', 
                             color=color, lw=2.0, 
                             label=f'{cond} – {mejor} (R²={r["R2"]:.3f})', alpha=0.9)
                except: pass
                
                # Bandas de confianza (IC 95%)
                boot_arr = bootstrap_results.get(cond, {}).get(mejor)
                if boot_arr is not None and len(boot_arr) >= 30:
                    curvas = []
                    for b in boot_arr:
                        try:
                            y_b = cfg['func'](t_curve, *b)
                            if np.all(np.isfinite(y_b)): curvas.append(y_b)
                        except: continue
                    if len(curvas) >= 10:
                        curvas = np.array(curvas)
                        clo, chi = np.percentile(curvas, [2.5, 97.5], axis=0)
                        ax2.fill_between(t_curve, clo, chi, color=color, alpha=0.15)
    
    ax2.set_xlabel('Tiempo (min)', fontsize=11)
    ax2.set_ylabel('$q_t$ (µg/mg)', fontsize=11)
    ax2.set_title('Efecto de la matriz en la cinética de adsorción', fontweight='bold', fontsize=11)
    ax2.set_ylim(0, y_max_global)
    ax2.legend(fontsize=8, loc='lower right', framealpha=0.9)
    ax2.grid(ls='--', alpha=0.4)
    
    # Eje X logarítmico o lineal? Para cinética suele ser mejor lineal con ticks específicos
    todos_tiempos = sorted(df_stats['t'].unique())
    ax2.set_xticks(todos_tiempos)
    ax2.set_xticklabels([f'{int(t)}' for t in todos_tiempos], rotation=45, ha='right', fontsize=8)
    
    plt.savefig('figura_especiacion_y_cinetica.png', dpi=300, bbox_inches='tight')
    print("📊 Figura compuesta guardada: figura_especiacion_y_cinetica.png")
    plt.show()

def generar_tabla_latex_cinetica(res_cin, mejores, sigma_int_dict, filename="tabla_cinetica.tex"):
    """
    Genera una tabla en formato LaTeX con los parámetros de los mejores modelos cinéticos.
    """
    # Mapeo de nombres de parámetros a símbolos LaTeX
    latex_symbols = {
        'alpha': r'$\alpha$', 'beta': r'$\beta$',
        'qe': r'$q_e$', 'k1': r'$k_1$', 'k2': r'$k_2$',
        'kAv': r'$k_{Av}$', 'n': r'$n$',
        'kid': r'$k_{id}$', 'C': r'$C$'
    }
    
    condiciones_objetivo = ['DW-DE-Fe', 'NaCl-DE', 'NaCl-DE-Fe', 'NW-DE-Fe']
    
    # Iniciar string de LaTeX
    latex_code = r"""
\begin{table}[htbp]
\centering
\caption{Kinetic parameters for As(V) adsorption on Fe-modified diatomaceous earth.}
\label{tab:kinetic_params}
\begin{tabular}{llccc c}
\toprule
\textbf{Matrix} & \textbf{Model} & \textbf{Param 1} & \textbf{Param 2} & \textbf{Param 3} & \textbf{$R^2$} \\
\midrule
"""
    
    for cond in condiciones_objetivo:
        if cond in mejores and cond in res_cin:
            mejor = mejores[cond]
            r = res_cin[cond][mejor]
            params = r['params']
            r2 = r['R2']
            
            # Formatear parámetros
            p_vals = []
            for pname in r['params']:
                sym = latex_symbols.get(pname, pname)
                val = params[pname]
                # Usar 3 cifras significativas
                p_vals.append(f"${sym} = {val:.3g}$")
            
            # Rellenar con guiones si el modelo tiene menos de 3 parámetros
            while len(p_vals) < 3:
                p_vals.append("--")
            
            latex_code += f"{cond} & {mejor} & {p_vals[0]} & {p_vals[1]} & {p_vals[2]} & {r2:.3f} \\\\\n"
        else:
            # Caso para NaCl-DE (sin modelo válido)
            latex_code += f"{cond} & -- & -- & -- & -- & -- \\\\\n"
            
    latex_code += r"""
\bottomrule
\end{tabular}
\end{table}
"""
    
    # Guardar en archivo .tex
    with open(filename, 'w') as f:
        f.write(latex_code)
    print(f"📊 Tabla LaTeX guardada en: {filename}")
    print("\n--- Vista previa de la tabla ---")
    print(latex_code)

# ═════════════ 7. MAIN ═════════════
if __name__ == "__main__":
    CSV_PATH = "DatosCineticasTodas1.csv"
    rng = np.random.default_rng(2026)
    
    print("="*80)
    print("ANÁLISIS DE CINÉTICA DE ADSORCIÓN As(V)")
    print("="*80)
    
    df_raw = cargar_cinetica_real(CSV_PATH)
    df_stats = agrupar_cinetica(df_raw)
    reportar_estadisticas(df_stats)
    
    res_cin = ajustar_modelos_cinetica(df_stats)
    if not res_cin: raise SystemExit("❌ Sin ajustes convergidos")
    
    print("\n" + "="*80)
    print("SELECCIÓN DE MEJORES MODELOS")
    print("="*80)
    mejores = seleccionar_mejor_modelo(res_cin)
    
    bootstrap_results = {}
    sigma_int_dict = {}
    
    print("\n" + "="*80)
    print("BOOTSTRAP + σ_int")
    print("="*80)
    for cond, mejor in mejores.items():
        cfg = MODELOS_CINETICA[mejor]
        popt = res_cin[cond][mejor]['popt']
        
        boot_arr = bootstrap_general(df_stats, cond, cfg, popt, B=500)
        bootstrap_results[cond] = {mejor: boot_arr}
        s_int = estimar_sigma_int(df_stats, cond, cfg, popt)
        sigma_int_dict[cond] = {mejor: s_int}
        
        print(f"  {cond} - {mejor}: σ_int = {s_int:.4f}, bootstrap = {len(boot_arr) if boot_arr is not None else 0} muestras")
    
    print("\n" + "="*80)
    print("GENERACIÓN DE GRÁFICOS")
    print("="*80)
    #graficar_4_muestras_1x4(df_stats, res_cin, mejores, bootstrap_results, sigma_int_dict, rng)
    #graficar_4_muestras_2x2(df_stats, res_cin, mejores, bootstrap_results, sigma_int_dict, rng)
    graficar_todas_juntas(df_stats, res_cin, mejores, bootstrap_results, sigma_int_dict, rng)
    graficar_cinetica_unificada(df_stats, res_cin, mejores, sigma_int_dict, rng)
    #graficar_especiacion_y_cinetica(df_stats, res_cin, mejores, bootstrap_results, sigma_int_dict, rng)
    print("\n✅ ANÁLISIS COMPLETADO")

    print("\n" + "="*80)
    print("GENERACIÓN DE TABLA LATEX")
    print("="*80)
    generar_tabla_latex_cinetica(res_cin, mejores, sigma_int_dict)
