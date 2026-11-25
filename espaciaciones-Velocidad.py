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