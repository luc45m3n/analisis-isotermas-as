import pandas as pd
import matplotlib.pyplot as plt
from scipy.interpolate import make_interp_spline
import numpy as np

# ── Paleta de colores ──────────────────────────────────────────────────────────
try:
    import glasbey
    COLORS = glasbey.create_palette(palette_size=6, colorblind_safe=True)
except ImportError:
    COLORS = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b']
    print("⚠️  glasbey no instalado — usando paleta por defecto (pip install glasbey)")

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman"],
    "font.size": 10,
    "axes.labelsize": 10,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "legend.fontsize": 8,
})

# Datos
Qe = [19.8, 24.7, 22.93, 21.68, 26.21, 17.41, 55.26] # 7.55, 
cob = [10, 10, 10, 10, 10, 25, 5] #  1,

# Crear DataFrame y agrupar por cob
df = pd.DataFrame({'cob': cob, 'Qe': Qe})
df_prom = df.groupby('cob', sort=True)['Qe'].mean().reset_index()

# Extraer valores
x = df_prom['cob'].values  # [1, 5, 13, 25]
y = df_prom['Qe'].values  # [7.55, 7.17, 23.064, 17.41]


# Graficar
plt.figure(figsize=(8.5/2.54, 8.5/2.54))

plt.bar(x, y, color='k', width= 2.5)  # puntos originales
plt.xlabel('Iron Loading [wt%]')
plt.ylabel(r'$q_{e}$ [mg As/g Fe]')
#plt.title('Capacidad de adsorción (Qe) vs Cobertura [%]')
#plt.grid(True, alpha=0.3)
#plt.legend()
plt.tight_layout()
plt.show()

# Graficar
plt.figure(figsize=(8.5/2.54, 8.5/2.54))

plt.bar(x, y*(0.05*0.7), color='k', width= 2.5)  # puntos originales
plt.xlabel('Iron Loading [wt%]')
plt.ylabel(r'$q_{e}$ [$\mu$g As/mg]')
#plt.title('Capacidad de adsorción (Qe) vs Cobertura [%]')
#plt.grid(True, alpha=0.3)
#plt.legend()
plt.tight_layout()
plt.show()
