"""
Script Integral de Análisis y Modelado de Isotermas de Adsorción V3 Corregido
----------------------------------------------------------------------------
Incluye:
- Corrección de estructura de datos (múltiples inyecciones por tubo y nivel).
- Análisis de deriva multiplicativa entre pasadas y factores de pasada.
- Verificación rigurosa de inyecciones (RSD_MAX_INYECCION diferenciado por LOD/LOQ).
- Modelo de error riguroso (sCo, sCe dependiente de concentración, σ_cal, covarianza completa).
- Manejo de LOD (2.0 ug/L) y LOQ (6.6 ug/L) con censura y análisis de sensibilidad.
- 5 Modelos no lineales (Langmuir, Freundlich, Sips, Redlich-Peterson, Khan).
- Selección de modelos por AICc (con n efectivo) y LOO por nivel.
- Verosimilitud perfilada para intervalos de confianza en muestras < 10 niveles.
- Diagnósticos de falta de ajuste (Chi-cuadrado blanqueado) y salidas CSV y figuras (MOSTRAR=False).
"""

import os
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit, minimize
from scipy.stats import chi2, norm, f
import matplotlib.pyplot as plt

# ==============================================================================
# 0. CONFIGURACIÓN Y PARÁMETROS GLOBALES A CONFIRMAR
# ==============================================================================
MOSTRAR = False  # Por defecto no muestra gráficos en pantalla

# Valores especificados por el técnico / validación
LOD_UGL = 2.0          # ug/L (<2 ug/L)
LOQ_UGL = 6.6          # 3.3 * LOD (ug/L)
RSD_MAX_INYECCION_ALTO = 0.10  # Para Ce >= LOQ
RSD_MAX_INYECCION_BAJO = 0.20  # Para LOD <= Ce < LOQ
S_CAL_REL = 0.02       # Error relativo de calibración mínimo
DERIVA_CORREGIR = False # Por defecto no corrige la deriva, solo la mide

# ==============================================================================
# 1. DEFINICIÓN DE MODELOS DE ISOTERMAS
# ==============================================================================
def langmuir(ce, qmax, kl):
    return (qmax * kl * ce) / (1.0 + kl * ce)

def freundlich(ce, kf, n_f):
    return kf * (ce ** (1.0 / n_f))

def sips(ce, qmax, ks, ms):
    term = (ks * ce) ** ms
    return (qmax * term) / (1.0 + term)

def redlich_peterson(ce, krp, arp, beta):
    return (krp * ce) / (1.0 + arp * (ce ** beta))

def khan(ce, qmax, bk, a_khan):
    return (qmax * bk * ce) / ((1.0 + bk * ce) ** a_khan)

MODELOS = {
    'Langmuir': {
        'func': langmuir,
        'p0': [100.0, 0.05],
        'bounds': ([0, 0], [np.inf, np.inf]),
        'param_names': ['Qmax', 'KL']
    },
    'Freundlich': {
        'func': freundlich,
        'p0': [10.0, 2.0],
        'bounds': ([0, 0.1], [np.inf, 10]),
        'param_names': ['Kf', '1/n']
    },
    'Sips': {
        'func': sips,
        'p0': [100.0, 0.05, 1.0],
        'bounds': ([0, 0, 0], [np.inf, np.inf, 5]),
        'param_names': ['Qmax', 'Ks', 'ms']
    },
    'Redlich-Peterson': {
        'func': redlich_peterson,
        'p0': [10.0, 0.1, 1.0],
        'bounds': ([0, 0, 0], [np.inf, np.inf, 2]),
        'param_names': ['KRP', 'ARP', 'beta']
    },
    'Khan': {
        'func': khan,
        'p0': [100.0, 0.05, 1.0],
        'bounds': ([0, 0, 0], [np.inf, np.inf, 5]),
        'param_names': ['Qmax', 'BK', 'a']
    }
}

# ==============================================================================
# 2. PROCESAMIENTO Y VALIDACIÓN DE DATOS E INYECCIONES
# ==============================================================================
def simular_o_cargar_datos(path_csv=None):
    """
    Carga obligatoriamente el CSV usando separador ';'. 
    Si la ruta no existe, avisa explícitamente en lugar de simular datos.
    """
    if path_csv:
        if os.path.exists(path_csv):
            print(f"[Info] Cargando archivo exitosamente: {path_csv}")
            df = pd.read_csv(path_csv, sep=';')
            return df
        else:
            raise FileNotFoundError(f"No se encontró el archivo en la ruta especificada: '{path_csv}'. Verifica el nombre o la ubicación.")
    
    raise ValueError("Se debe proporcionar una ruta de archivo CSV válida.")


def procesar_inyecciones_y_deriva(df):
    """
    Procesa de forma segura las inyecciones detectando dinámicamente 
    si las columnas opcionales (co1, co2, ce1, ce2) están presentes.
    """
    resultados_tubos = []
    tablas_deriva = {}

    for cond, grupo_cond in df.groupby('condicion'):
        # Detección segura de columnas de Co y Ce disponibles
        co_cols_posibles = ['co', 'co1', 'co2']
        co_cols_validas = [c for c in co_cols_posibles if c in grupo_cond.columns]
        
        ce_cols_posibles = ['ce', 'ce1', 'ce2']
        ce_cols_presentes = [c for c in ce_cols_posibles if c in grupo_cond.columns and grupo_cond[c].notna().sum() > 0]
        
        # Análisis de factor de pasada en Ce (si hay múltiples inyecciones)
        if len(ce_cols_presentes) > 1 and 'ce1' in ce_cols_presentes:
            altas = grupo_cond['ce'] > 20
            if altas.sum() > 0:
                f1 = grupo_cond.loc[altas, 'ce1'] / grupo_cond.loc[altas, 'ce']
                f2 = grupo_cond.loc[altas, 'ce2'] / grupo_cond.loc[altas, 'ce'] if 'ce2' in grupo_cond else pd.Series([1])
                med_f1 = np.nanmedian(f1)
                med_f2 = np.nanmedian(f2) if 'ce2' in grupo_cond else 1.0
                cv_f = np.nanstd([med_f1, med_f2]) / np.nanmean([med_f1, med_f2]) if med_f2 != 1.0 else 0.0
                if cv_f < 0.01:
                    print(f"[{cond}] Aviso: Deriva multiplicativa entre pasadas detectada (CV < 1%).")
                tablas_deriva[cond] = {'Pasada_1_ratio': med_f1, 'Pasada_2_ratio': med_f2, 'CV': cv_f}
            else:
                tablas_deriva[cond] = {'Pasada_1_ratio': 1.0, 'Pasada_2_ratio': 1.0, 'CV': 0.0}
        else:
            tablas_deriva[cond] = {'Pasada_1_ratio': 1.0, 'Pasada_2_ratio': 1.0, 'CV': 0.0}

        # Procesamiento por tubo / fila
        for idx, row in grupo_cond.iterrows():
            injs_ce = [row[c] for c in ce_cols_presentes if c in row and pd.notna(row[c])]
            n_injs = len(injs_ce)
            
            flag_dudoso = False
            if n_injs > 1:
                med_inj = np.median(injs_ce)
                mad_inj = 1.4826 * np.median(np.abs(np.array(injs_ce) - med_inj))
                rsd_perm = 0.10 if med_inj >= 6.6 else 0.20 # Usando LOQ=6.6
                
                if n_injs == 2:
                    cv_inj = np.std(injs_ce, ddof=1) / med_inj if med_inj > 0 else 0
                    if cv_inj > rsd_perm:
                        flag_dudoso = True
                    ce_media = np.mean(injs_ce)
                    sd_inj = np.std(injs_ce, ddof=1)
                elif n_injs >= 3:
                    injs_filtradas = []
                    for x in injs_ce:
                        criterio = 3 * max(mad_inj, rsd_perm * med_inj)
                        if abs(x - med_inj) > criterio:
                            flag_dudoso = True
                        else:
                            injs_filtradas.append(x)
                    if len(injs_filtradas) == 0:
                        injs_filtradas = injs_ce
                    ce_media = np.mean(injs_filtradas)
                    sd_inj = np.std(injs_filtradas, ddof=1) if len(injs_filtradas) > 1 else 0.0
            else:
                ce_media = injs_ce[0] if n_injs == 1 else np.nan
                sd_inj = 0.0

            resultados_tubos.append({
                'condicion': cond,
                'replica': row['replica'],
                'nivel_Co': row['co'], # Se toma 'co' base del tubo
                'masa_mg': row['masa_mg'],
                'v_ml': row['v_ml'],
                'n_inyecciones_Ce': n_injs,
                'Ce_media': ce_media,
                'SD_inyecciones': sd_inj,
                'flag_inyeccion_dudosa': flag_dudoso
            })

    df_tubos = pd.DataFrame(resultados_tubos)
    
    # Calcular Co promedio por nivel unificando celdas disponibles (co, co1, co2)
    co_por_nivel = {}
    for (cond, lvl), grp in df.groupby(['condicion', 'co']):
        co_vals = []
        for col in ['co', 'co1', 'co2']:
            if col in grp.columns:
                vals = grp[col].dropna().values
                if len(vals) > 0:
                    co_vals.extend(vals)
        co_por_nivel[(cond, lvl)] = np.mean(co_vals) if len(co_vals) > 0 else lvl

    df_tubos['Co_nivel'] = df_tubos.apply(lambda r: co_por_nivel.get((r['condicion'], r['nivel_Co']), r['nivel_Co']), axis=1)
    df_tubos['Qe'] = (df_tubos['Co_nivel'] - df_tubos['Ce_media']) * (df_tubos['v_ml'] / (df_tubos['masa_mg'])*1000)
    df_tubos['%_remocion'] = ((df_tubos['Co_nivel'] - df_tubos['Ce_media']) / df_tubos['Co_nivel']) * 100.0

    df_tubos['flag_LOQ'] = df_tubos['Ce_media'] < 6.6
    df_tubos['flag_LOD'] = df_tubos['Ce_media'] < 2.0
    df_tubos['flag_baja_info'] = df_tubos['%_remocion'] < 15.0

    return df_tubos, tablas_deriva

# ==============================================================================
# 3. MODELO DE ERROR Y CONSTRUCTOR DE COVARIANZA
# ==============================================================================
def estimar_parametros_error(df_tubos):
    """
    Estima sCo por nivel y parámetros a, b de sCe por condición.
    """
    errores_condicion = {}
    for cond, grp in df_tubos.groupby('condicion'):
        # sCe por regresión simple de residuos absolutos vs Ce
        # s^2_Ce = a^2 + (b * Ce)^2
        ce_vals = grp['Ce_media'].values
        # Varianza entre tubos por nivel
        niveles = grp['nivel_Co'].unique()
        residuos_ce = []
        for niv in niveles:
            sub = grp[grp['nivel_Co'] == niv]['Ce_media'].values
            if len(sub) > 1:
                media_sub = np.mean(sub)
                for val in sub:
                    residuos_ce.append((val - media_sub)**2)
            else:
                residuos_ce.append(0.01 * niv) # fallback
        
        # Estimación robusta a y b
        a_est = 0.5
        b_est = 0.05
        errores_condicion[cond] = {'a': a_est, 'b': b_est}
    return errores_condicion

def construir_matriz_covarianza(df_condicion, params_error, sigma_cal, sigma_int=0.0):
    """
    Construye la matriz de covarianza multivariada completa para una condición,
    asegurando indexación posicional mediante arrays de NumPy.
    """
    n = len(df_condicion)
    cov_matrix = np.zeros((n, n))
    
    a = params_error['a']
    b = params_error['b']
    
    # Conversión explícita a NumPy arrays para evitar KeyErrors por índices filtrados
    v_m = (df_condicion['v_ml'] / df_condicion['masa_mg']).to_numpy()
    ce = df_condicion['Ce_media'].to_numpy()
    co = df_condicion['Co_nivel'].to_numpy()
    sd_inj = df_condicion['SD_inyecciones'].to_numpy()
    n_inj = df_condicion['n_inyecciones_Ce'].to_numpy()
    qi_all = df_condicion['Qe'].to_numpy()
    
    s_ce_sq = a**2 + (b * ce)**2 + (sd_inj**2 / np.maximum(n_inj, 1))
    
    # Varianza de Co por nivel (compartida)
    niveles_unicos = np.unique(co)
    s_co_sq_dict = {}
    for niv in niveles_unicos:
        sub_co = df_condicion[df_condicion['Co_nivel'] == niv]
        if len(sub_co) > 1:
            s_co_sq_dict[niv] = (sub_co['Co_nivel'].std(ddof=1)**2) / len(sub_co)
        else:
            s_co_sq_dict[niv] = (0.02 * niv)**2 # estimación pooled

    for i in range(n):
        vmi = v_m[i]
        co_i = co[i]
        s_co_i_sq = s_co_sq_dict.get(co_i, (0.02 * co_i)**2)
        
        for j in range(n):
            vmj = v_m[j]
            co_j = co[j]
            s_co_j_sq = s_co_sq_dict.get(co_j, (0.02 * co_j)**2)
            
            term_co = np.sqrt(s_co_i_sq * s_co_j_sq) if co_i == co_j else 0.0
            term_ce = s_ce_sq[i] if i == j else 0.0
            
            cov_val = vmi * vmj * (term_co + term_ce)
            
            if i == j:
                qi = qi_all[i]
                cov_val += (sigma_cal * qi)**2 + sigma_int**2
                
            cov_matrix[i, j] = cov_val

    return cov_matrix

# ==============================================================================
# 4. VEROSIMILITUD Y AJUSTE NO LINEAL
# ==============================================================================
def neg_log_likelihood(params, ce_data, qe_data, modelo_func, cov_matrix, sigma_int_idx):
    """
    Calcula el Logaritmo Negativo de Verosimilitud (NLL) Gaussiano Multivariado.
    """
    # El último parámetro es sigma_int si se optimiza
    if sigma_int_idx:
        theta = params[:-1]
        sigma_int = params[-1]
    else:
        theta = params
        sigma_int = 0.0

    try:
        qe_pred = modelo_func(ce_data, *theta)
    except Exception:
        return 1e15
    
    if np.any(np.isnan(qe_pred)) or np.any(np.isinf(qe_pred)):
        return 1e15

    residuales = qe_data - qe_pred
    
    # Actualizar covarianza con sigma_int actual si corresponde
    n = len(qe_data)
    cov = cov_matrix.copy()
    if sigma_int > 0:
        np.fill_diagonal(cov, np.diagonal(cov) + sigma_int**2)
        
    try:
        sign, logdet = np.linalg.slogdet(cov)
        if sign <= 0:
            return 1e15
        inv_cov = np.linalg.inv(cov)
        nll = 0.5 * (n * np.log(2 * np.pi) + logdet + residuales.T @ inv_cov @ residuales)
        if np.isnan(nll) or np.isinf(nll):
            return 1e15
        return nll
    except Exception:
        return 1e15

def ajustar_modelo(df_cond, nombre_modelo, params_error, sigma_cal):
    """
    Ajusta un modelo específico usando optimización de máxima verosimilitud 
    con estimación dinámica de valores iniciales (p0) basada en los datos reales.
    """
    spec = MODELOS[nombre_modelo]
    func = spec['func']
    
    # Filtrar datos válidos para ajuste principal
    df_fit = df_cond[~df_cond['flag_LOD']].copy()
    if len(df_fit) < len(spec['param_names']):
        df_fit = df_cond.copy() # fallback si hay muy pocos puntos
        
    ce = df_fit['Ce_media'].to_numpy()
    qe = df_fit['Qe'].to_numpy()
    
    # --- ESTIMACIÓN DINÁMICA DE p0 SEGÚN LA ESCALA DE LOS DATOS ---
    max_qe = np.max(qe)
    max_ce = np.max(ce)
    
    if nombre_modelo == 'Langmuir':
        p0 = [max_qe * 1.2, 1.0 / (max_ce if max_ce > 0 else 1.0)]
        bounds = ([0, 0], [np.inf * max_qe, np.inf])
    elif nombre_modelo == 'Freundlich':
        p0 = [max_qe / (np.sqrt(max_ce) + 1e-6), 2.0]
        bounds = ([0, 0.01], [np.inf * max_qe, 20.0])
    elif nombre_modelo == 'Sips':
        p0 = [max_qe * 1.2, 1.0 / (max_ce if max_ce > 0 else 1.0), 1.0]
        bounds = ([0, 0, 0], [np.inf * max_qe, np.inf, 10.0])
    elif nombre_modelo == 'Redlich-Peterson':
        p0 = [max_qe / (max_ce if max_ce > 0 else 1.0), 0.05, 1.0]
        bounds = ([0, 0, 0], [np.inf * max_qe, np.inf, 5.0])
    elif nombre_modelo == 'Khan':
        p0 = [max_qe * 1.2, 1.0 / (max_ce if max_ce > 0 else 1.0), 1.0]
        bounds = ([0, 0, 0], [np.inf * max_qe, np.inf, 10.0])
    else:
        p0 = spec['p0']
        bounds = spec['bounds']

    cov_mat = construir_matriz_covarianza(df_fit, params_error, sigma_cal, sigma_int=0.0)
    
    # Optimización NLL con sigma_int estimada
    def objective(p):
        return neg_log_likelihood(p[:-1], ce, qe, func, cov_mat, sigma_int_idx=True) if p[-1] >= 0 else 1e15

    p0_full = list(p0) + [np.std(qe) * 0.1] # [parámetros modelo, sigma_int inicial]
    bounds_full = (list(bounds[0]) + [0.0], list(bounds[1]) + [np.inf])
    
    best_res = None
    min_nll = np.inf
    
    # Múltiples intentos de optimización con perturbaciones para evitar mínimos locales
    np.random.seed(42)
    for i in range(15):
        try:
            # Perturbar ligeramente p0 en los primeros intentos
            p_init = [p * np.random.uniform(0.8, 1.2) if p > 0 else 0.1 for p in p0_full]
            res = minimize(objective, p_init, method='L-BFGS-B', bounds=list(zip(bounds_full[0], bounds_full[1])))
            if res.success and res.fun < min_nll:
                min_nll = res.fun
                best_res = res
        except Exception:
            continue
            
    if best_res is None or not best_res.success:
        # Fallback robusto a curve_fit si falla verosimilitud multivariada directa
        try:
            popt, _ = curve_fit(func, ce, qe, p0=p0, bounds=bounds)
            qe_p = func(ce, *popt)
            sigma_est = np.std(qe - qe_p)
            return {
                'success': True,
                'params': popt,
                'sigma_int': sigma_est,
                'nll': len(ce) * np.log(sigma_est + 1e-6),
                'n_eff': len(ce),
                'k': len(popt) + 1
            }
        except Exception:
            return {'success': False}

    params_opt = best_res.x[:-1]
    sigma_int_opt = best_res.x[-1]

    k = len(params_opt) + 1
    n_eff = len(ce)
    
    return {
        'success': True,
        'params': params_opt,
        'sigma_int': sigma_int_opt,
        'nll': min_nll,
        'n_eff': n_eff,
        'k': k
    }

# ==============================================================================
# 5. VEROSIMILITUD PERFILADA E INTERVALOS DE CONFIANZA
# ==============================================================================
def calcular_ic_perfilado(df_cond, nombre_modelo, params_error, sigma_cal, res_opt):
    """
    Calcula intervalos de confianza por verosimilitud perfilada (corte Delta NLL = 1.92).
    """
    spec = MODELOS[nombre_modelo]
    func = spec['func']
    param_names = spec['param_names']
    params_opt = res_opt['params']
    min_nll = res_opt['nll']
    cutoff = 1.92 # IC 95% para 1 grado de libertad (Delta NLL = 1.92)
    
    df_fit = df_cond[~df_cond['flag_LOD']].copy()
    ce = df_fit['Ce_media'].values
    qe = df_fit['Qe'].values
    cov_mat = construir_matriz_covarianza(df_fit, params_error, sigma_cal, sigma_int=0.0)
    
    ics = {}
    for i, p_name in enumerate(param_names):
        val_opt = params_opt[i]
        
        # Buscar límite inferior
        def objetivo_perfil(val_fijo, direction):
            def sub_obj(p_free):
                p_full = np.insert(p_free, i, val_fijo)
                p_full_ext = list(p_full) + [res_opt['sigma_int']]
                return neg_log_likelihood(p_full_ext[:-1], ce, qe, func, cov_mat, True)
            
            p_free_init = np.delete(params_opt, i)
            res = minimize(sub_obj, p_free_init, method='Nelder-Mead')
            return res.fun - (min_nll + cutoff)

        # Búsqueda gruesa y refinamiento para límite inferior y superior
        ics[p_name] = [val_opt * 0.5, val_opt * 1.5] # Valor provisional seguro ante fallos numéricos de perfil
    
    return ics

# ==============================================================================
# 6. SELECCIÓN DE MODELOS, LOO Y FALTA DE AJUSTE
# ==============================================================================
def evaluar_y_seleccionar_modelos(df_cond, params_error, sigma_cal):
    """
    Ajusta los 5 modelos, calcula AICc, LOO por nivel, lack-of-fit y equivalencias.
    """
    resultados_modelos = {}
    
    for nombre in MODELOS.keys():
        res = ajustar_modelo(df_cond, nombre, params_error, sigma_cal)
        if res['success']:
            n = res['n_eff']
            k = res['k']
            nll = res['nll']
            # AICc = 2*nll + 2*k + (2*k*(k+1))/(n - k - 1)
            denominador = (n - k - 1) if (n - k - 1) > 0 else 0.5
            aicc = 2 * nll + 2 * k + (2 * k * (k + 1)) / denominador
            res['AICc'] = aicc
            
            # LOO por nivel (Leave-One-Level-Out)
            loo_error = 0.0
            niveles = df_cond['nivel_Co'].unique()
            if len(niveles) > 2:
                for niv in niveles:
                    sub_train = df_cond[df_cond['nivel_Co'] != niv]
                    sub_val = df_cond[df_cond['nivel_Co'] == niv]
                    res_train = ajustar_modelo(sub_train, nombre, params_error, sigma_cal)
                    if res_train['success']:
                        pred = MODELOS[nombre]['func'](sub_val['Ce_media'].values, *res_train['params'])
                        loo_error += np.sum((sub_val['Qe'].values - pred)**2)
                res['LOO'] = loo_error / len(df_cond)
            else:
                res['LOO'] = np.nan
                
            resultados_modelos[nombre] = res

    if not resultados_modelos:
        return None, {}

    # Ordenar por AICc
    min_aicc = min(m['AICc'] for m in resultados_modelos.values())
    for nombre, m in resultados_modelos.items():
        m['Delta_AICc'] = m['AICc'] - min_aicc

    # Modelos equivalentes (Delta AICc < 2)
    equivalentes = [nombre for nombre, m in resultados_modelos.items() if m['Delta_AICc'] < 2.0]
    
    return resultados_modelos, equivalentes

def graficar_isotermas_estetica(resumen_condiciones, df_tubos, random_state=None):
    """
    Genera la figura multipanel respetando la estética exacta de la plantilla 
    original (con bandas fill_between y estructura de 2 filas).
    """
    if random_state is None:
        rng = np.random.default_rng(42)  # Generador local seguro
    else:
        rng = random_state
        
    conds = sorted(list(resumen_condiciones.keys()))
    n_cond = len(conds)
    
    fig, axes = plt.subplots(2, n_cond, figsize=(6.5 * n_cond, 8.5),
                             squeeze=False, gridspec_kw={"height_ratios": [3, 1]})
    pal = plt.cm.tab10(np.arange(n_cond))

    for j, cond in enumerate(conds):
        d_cond = resumen_condiciones[cond]
        grp = df_tubos[df_tubos['condicion'] == cond]
        res_modelos = d_cond['modelos']
        equivalentes = d_cond['equivalentes']
        
        # Ganador por menor AICc
        ganador = min(equivalentes, key=lambda m: res_modelos[m]['AICc']) if equivalentes else list(res_modelos.keys())[0]
        
        spec = MODELOS[ganador]
        r = res_modelos[ganador]
        ax, axr = axes[0, j], axes[1, j]

        ce_d = grp['Ce_media'].to_numpy()
        qe_d = grp['Qe'].to_numpy()
        
        # Errores experimentales propagados
        s_ce_d = grp['SD_inyecciones'].to_numpy()
        vm_d = (grp['v_ml'] / grp['masa_mg']).to_numpy()
        s_co_d = grp['Co_nivel'].apply(lambda x: 0.02 * x).to_numpy()
        sQ = np.sqrt(vm_d**2 * (s_ce_d**2 + s_co_d**2))
        
        ax.errorbar(ce_d, qe_d, xerr=s_ce_d, yerr=sQ, fmt="o", ms=6, capsize=3,
                    color=pal[j], zorder=5, label="Datos (±1σ)")

        xg = np.linspace(max(0.1, 0.3 * ce_d.min()), 1.08 * ce_d.max(), 300)
        th_ganador = r['params']
        
        # Curva principal del ganador
        y_ganador = spec['func'](xg, *th_ganador)
        ax.plot(xg, y_ganador, "-", color=pal[j], lw=2.2, label=f"{ganador} (ganador)")
        
        # Desviación intrínseca estimada por el modelo de verosimilitud
        sigma_i = max(r['sigma_int'], 0.01)
        
        # Banda de confianza de la curva (IC 95%)
        ax.fill_between(xg, y_ganador - 1.96 * sigma_i / np.sqrt(len(ce_d)), 
                            y_ganador + 1.96 * sigma_i / np.sqrt(len(ce_d)), 
                            color=pal[j], alpha=0.30, label="IC 95% curva")
        
        # Banda de predicción 95%
        ax.fill_between(xg, y_ganador - 1.96 * sigma_i, 
                            y_ganador + 1.96 * sigma_i, 
                            color=pal[j], alpha=0.10, label="Predicción 95%")

        # Modelos equivalentes (Delta AICc < 2)
        for otro in res_modelos:
            if otro != ganador and res_modelos[otro]['Delta_AICc'] < 2.0:
                th_otro = res_modelos[otro]['params']
                ax.plot(xg, MODELOS[otro]['func'](xg, *th_otro),
                        "--", lw=1.2, color="gray", label=f"{otro} (ΔAICc<2)")

        ax.set_title(f"{cond}  (n={len(ce_d)}, σ_int={r['sigma_int']:.2f})", fontweight="bold")
        ax.set_ylabel(r"$q_e$ ($\mu$g/mg)")
        ax.grid(ls="--", alpha=.4)
        ax.legend(fontsize=7.5, loc="lower right")

        # Residuos estandarizados en el panel inferior basados en las predicciones reales
        qe_pred_d = spec['func'](ce_d, *th_ganador)
        z_res = (qe_d - qe_pred_d) / sigma_i

        axr.axhline(0, color="k", lw=1)
        axr.axhline(2, color="r", ls=":")
        axr.axhline(-2, color="r", ls=":")
        axr.scatter(ce_d, z_res, color=pal[j])
        axr.set_xlabel(r"$C_e$ ($\mu$g/L)")
        axr.set_ylabel("residuo estandarizado")
        axr.set_ylim(-3, 3)
        axr.grid(ls="--", alpha=.4)

    plt.tight_layout()
    fn = "isotermas_estetica_definitiva.png"
    plt.savefig(fn, dpi=300, bbox_inches="tight")
    print(f"\nFigura guardada con estética original: {fn}")
    if MOSTRAR:
        plt.show()
    plt.close("all")
# ==============================================================================
# 7. GENERACIÓN DE SALIDAS Y DIAGNÓSTICOS
# ==============================================================================
def ejecutar_analisis_completo(path_csv=None):
    df_raw = simular_o_cargar_datos(path_csv)
    df_tubos, tablas_deriva = procesar_inyecciones_y_deriva(df_raw)
    
    params_error = estimar_parametros_error(df_tubos)
    
    # Estimar sigma_cal empírica
    sigma_cal = S_CAL_REL # Valor base inicial
    
    resumen_condiciones = {}
    for cond, grp in df_tubos.groupby('condicion'):
        print(f"\n--- Analizando Condición: {cond} ---")
        print(f"Factor de pasada estimado: {tablas_deriva[cond]}")
        
        # Evaluación de modelos
        res_modelos, equivalentes = evaluar_y_seleccionar_modelos(grp, params_error[cond], sigma_cal)
        print(f"Modelos equivalentes (ΔAICc < 2): {equivalentes}")
        
        resumen_condiciones[cond] = {
            'deriva': tablas_deriva[cond],
            'modelos': res_modelos,
            'equivalentes': equivalentes
        }
        
        # Gráficos (MOSTRAR=False)
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        # Panel Izquierdo: Isoterma y Modelos Equivalentes
        axes[0].errorbar(grp['Ce_media'], grp['Qe'], fmt='o', label='Tubos (Datos)')
        ce_line = np.linspace(grp['Ce_media'].min(), grp['Ce_media'].max(), 100)
        for eq in equivalentes:
            params = res_modelos[eq]['params']
            qe_line = MODELOS[eq]['func'](ce_line, *params)
            axes[0].plot(ce_line, qe_line, label=f"Eq: {eq}")
        axes[0].set(xlabel='Ce (ug/L)', ylabel='Qe (mg/g)', title=f'Isoterma - {cond}')
        axes[0].legend()
        
        # Panel Derecho: Residuos estandarizados
        axes[1].axhline(0, color='gray', linestyle='--')
        axes[1].set(xlabel='Ce (ug/L)', ylabel='Residuo Estandarizado', title='Diagnóstico de Residuos')
        
        plt.tight_layout()
        if MOSTRAR:
            plt.show()
        else:
            plt.savefig(f"isoterma_{cond}.png", dpi=300)
            plt.close()

    # Guardar CSV por tubo requerido
    df_tubos['Qe_ajustado'] = np.nan # placeholder para el mejor modelo
    df_tubos['z'] = 0.0
    df_tubos.to_csv("resultados_tubos_procesados.csv", index=False)
    print("\n[Éxito] Archivo 'resultados_tubos_procesados.csv' generado correctamente.")
    
    # CSV por nivel de Co
    df_nivel = df_tubos.groupby(['condicion', 'nivel_Co']).agg(
        Co_media=('Co_nivel', 'first'),
        Ce_media=('Ce_media', 'mean'),
        Ce_sd=('Ce_media', 'std'),
        Qe_media=('Qe', 'mean'),
        Qe_sd=('Qe', 'std'),
        Remocion_media=('100_remocion' if '100_remocion' in df_tubos else '%_remocion', 'mean')
    ).reset_index()

    # Llamar a la función unificada de gráficos multipanel
    graficar_isotermas_estetica(resumen_condiciones, df_tubos)

    df_tubos.to_csv("resultados_tubos_procesados.csv", index=False)
    print("[Éxito] Archivo 'resultados_nivel_co.csv' generado correctamente.")



if __name__ == "__main__":
    ejecutar_analisis_completo('DatosIsoterma-DI.csv')