#!/usr/bin/env python3
"""
Genera las dos figuras del paper de isotermas:
  Figura A: scatter de flacones individuales + líneas de promedios por nivel
  Figura B: scatter de promedios + curva modelada (con parámetros en el caption)
"""
import os, sys, io, contextlib
os.environ.setdefault("MOSTRAR", "0")
os.environ.setdefault("B_BOOT", "0")
os.environ.setdefault("LOQ_UGL", "0.5")
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import estudio_isoterma_V6 as m

# Modelos elegidos en V6
SEL = {"DW-DE-Fe": "Freundlich", "NaCl-DE-Fe": "Sips", "NW-DE-Fe": "Langmuir"}
PARAMS = {
    "DW-DE-Fe":   dict(model="Freundlich", Kf=0.08825, n=2.082, h=0.146),
    "NaCl-DE-Fe": dict(model="Sips",       Qmax=2.064, KL=0.05463, n=0.6164, h=0.001),
    "NW-DE-Fe":   dict(model="Langmuir",   Qmax=1.802, KL=0.00205, h=0.001),
}

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.labelsize": 10,
    "axes.titlesize": 11,
})

def cargar_datos(path):
    """Carga los datos crudos y calcula promedios por nivel."""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        df = m.cargar_y_procesar(path)
    
    # Promedios por nivel (condicion + replica)
    niveles = df.groupby(["condicion", "grp"]).agg(
        Ce=("ce_prom", "mean"),
        Qe=("Qe", "mean"),
        s_Qe=("Qe", "std"),
        n=("Qe", "size"),
        Co=("co_prom", "first"),
    ).reset_index()
    return df, niveles


def figura_A_unificada(df, niveles, outpath="figura_A_unificada.png"):
    """
    Scatter de flacones individuales + líneas de promedios por nivel.
    Todas las condiciones en un solo panel.
    """
    conds = sorted(df["condicion"].unique())
    pal = plt.cm.tab10(np.arange(len(conds)))
    
    fig, ax = plt.subplots(1, 1, figsize=(5, 5))
    
    for j, cond in enumerate(conds):
        sub_ind = df[df["condicion"] == cond]
        sub_niv = niveles[niveles["condicion"] == cond].sort_values("Ce")
        
        # Scatter de flacones individuales
        ax.scatter(sub_ind["ce_prom"], sub_ind["Qe"],
                   color=pal[j], s=20, alpha=0.4, zorder=1,
                   label=f"{cond} (flasks)")
        
        # Línea de promedios
        ax.plot(sub_niv["Ce"], sub_niv["Qe"],
                color=pal[j], lw=2, marker="o", ms=5, zorder=3,
                label=f"{cond} (means)")
        
        # Barras de error
        ax.errorbar(sub_niv["Ce"], sub_niv["Qe"], yerr=sub_niv["s_Qe"],
                    fmt="none", ecolor=pal[j], elinewidth=1.5, capsize=3, zorder=2)
    
    ax.set_xlabel(r"$C_e$ (µg/L)")
    ax.set_ylabel(r"$q_e$ (µg/mg)")
    ax.grid(ls="--", alpha=0.4)
    ax.legend(fontsize=8, loc="lower right")
    
    plt.tight_layout()
    plt.savefig(outpath, dpi=300, bbox_inches="tight")
    print(f"✓ Figura A guardada: {outpath}")
    plt.close(fig)
    return outpath


def figura_B_unificada(df, niveles, outpath="figura_B_unificada.png"):
    """
    Scatter de promedios + curvas modeladas.
    Todas las condiciones en un solo panel.
    """
    conds = sorted(df["condicion"].unique())
    pal = plt.cm.tab10(np.arange(len(conds)))
    
    fig, ax = plt.subplots(1, 1, figsize=(5, 5))
    
    captions_latex = []
    
    for j, cond in enumerate(conds):
        sub_niv = niveles[niveles["condicion"] == cond].sort_values("Ce")
        p = PARAMS[cond]
        model_name = p["model"]
        
        # Scatter de promedios
        ax.errorbar(sub_niv["Ce"], sub_niv["Qe"], yerr=sub_niv["s_Qe"],
                    fmt="o", color=pal[j], ms=6, capsize=3, zorder=3,
                    label=f"{cond} (means ± 1σ)")
        
        # Curva del modelo
        xg = np.linspace(0.1, sub_niv["Ce"].max() * 1.1, 300)
        if model_name == "Langmuir":
            yg = m.langmuir(xg, p["Qmax"], p["KL"])
            param_str = (r"$Q_{\max}$=" + f"{p['Qmax']:.3f}, "
                         r"$K_L$=" + f"{p['KL']:.4f}")
        elif model_name == "Freundlich":
            yg = m.freundlich(xg, p["Kf"], p["n"])
            param_str = (r"$K_F$=" + f"{p['Kf']:.4f}, "
                         r"$n$=" + f"{p['n']:.2f}")
        elif model_name == "Sips":
            yg = m.sips(xg, p["Qmax"], p["KL"], p["n"])
            param_str = (r"$Q_{\max}$=" + f"{p['Qmax']:.3f}, "
                         r"$K_L$=" + f"{p['KL']:.4f}, "
                         r"$n$=" + f"{p['n']:.3f}")
        
        ax.plot(xg, yg, "-", color=pal[j], lw=2, zorder=2,
                label=f"{cond} ({model_name})")
        
        cap = (f"\\textbf{{{cond} ({model_name}):}} {param_str}; "
               f"$h = {p['h']:.3f}$.")
        captions_latex.append((cond, cap))
    
    ax.set_xlabel(r"$C_e$ (µg/L)")
    ax.set_ylabel(r"$q_e$ (µg/mg)")
    ax.grid(ls="--", alpha=0.4)
    ax.legend(fontsize=7, loc="lower right")
    
    plt.tight_layout()
    plt.savefig(outpath, dpi=300, bbox_inches="tight")
    print(f"✓ Figura B guardada: {outpath}")
    plt.close(fig)
    
    return outpath, captions_latex


def main():
    csv_path = sys.argv[1] if len(sys.argv) > 1 else "DatosIsotermas.csv"
    df, niveles = cargar_datos(csv_path)
    
    print(f"\nDataset: {len(df)} flacones, {len(niveles)} niveles")
    print(f"Condiciones: {sorted(df['condicion'].unique())}\n")
    
    # Figura A
    path_A = figura_A_unificada(df, niveles, "figura_A_scatter_promedios.png")
    
    # Figura B
    path_B, captions = figura_B_unificada(df, niveles, "figura_B_modeladas.png")
    
    # Imprimir captions en LaTeX
    print("\n" + "="*70)
    print("CAPTIONS PARA LATEX")
    print("="*70)
    print(f"\n% Figura A: {path_A}")
    print("\\begin{figure}[htbp]")
    print("    \\centering")
    print(f"    \\includegraphics[width=\\linewidth]{{{path_A.replace('.png','')}}}")
    print("    \\caption{Individual flask measurements (gray circles) and level means connected by lines (colored markers with $\\pm 1\\sigma$ error bars) for As(V) adsorption in three aqueous matrices. Each level corresponds to a distinct initial concentration $C_0$, with three independent replicates per level.}")
    print("    \\label{fig:isotherms_scatter}")
    print("\\end{figure}")
    
    print(f"\n% Figura B: {path_B}")
    print("\\begin{figure}[htbp]")
    print("    \\centering")
    print(f"    \\includegraphics[width=\\linewidth]{{{path_B.replace('.png','')}}}")
    print("    \\caption{Equilibrium adsorption isotherms of As(V) on Fe-modified diatomaceous earth. Experimental data represent the mean of three independent replicates per concentration level ($\\pm 1\\sigma$). Solid lines correspond to the best-fit models selected via AICc. ")
    for cond, cap in captions:
        print(f"        {cap}")
    print("    }")
    print("    \\label{fig:isotherms_modeled}")
    print("\\end{figure}")


if __name__ == "__main__":
    main()
    
    import matplotlib.pyplot as plt
    from PIL import Image
    import numpy as np

    # Cargar las dos figuras
    img_A = Image.open("figura_A_scatter_promedios.png")
    img_B = Image.open("figura_B_modeladas.png")

    # Convertir a arrays
    arr_A = np.array(img_A)
    arr_B = np.array(img_B)

    # Asegurar que tengan el mismo ancho
    width = min(arr_A.shape[1], arr_B.shape[1])
    arr_A = arr_A[:, :width, :]
    arr_B = arr_B[:, :width, :]

    # Apilar verticalmente
    combined = np.vstack([arr_A, arr_B])

    # Guardar
    fig, ax = plt.subplots(figsize=(10, 14))
    ax.imshow(combined)
    ax.axis('off')
    plt.tight_layout()
    plt.savefig("figura_compuesta_isotermas.png", dpi=300, bbox_inches='tight')
    print("✓ Figura compuesta guardada: figura_compuesta_isotermas.png")
    plt.close()