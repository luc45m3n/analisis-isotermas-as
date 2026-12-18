import matplotlib.pyplot as plt
import pandas as pd

df = pd.read_csv("indices_saturacion_C2_por_geoforma.csv", sep=";")
# Selección automática de columnas SI_ y agrupación por geoforma (media)
si_cols = [c for c in df.columns if c.startswith("SI_")]
df_geo = (
    df.groupby("geoforma", as_index=False)[si_cols]
    .mean(numeric_only=True)
)

# Ordenar geoformas según un índice de referencia si existe
order_col = "SI_Calcite" if "SI_Calcite" in si_cols else si_cols[0]
df_geo = df_geo.sort_values(order_col).reset_index(drop=True)

phases = {col.removeprefix("SI_"): col for col in si_cols}

fig, ax = plt.subplots(figsize=(14, 8))

cmap = plt.colormaps["tab20"].resampled(len(phases))
markers = [
    "o", "s", "^", "D", "v", "<", ">", "p",
    "*", "h", "H", "+", "x", "d", "|",
]

x = df_geo["geoforma"]

for i, (phase_name, col) in enumerate(phases.items()):
    y = df_geo[col]
    mask_le_0 = y <= 0
    mask_gt_0 = y > 0

    ax.scatter(
        x[mask_le_0],
        y[mask_le_0],
        color="lightgray",
        marker="o",
        s=30,
        alpha=0.6,
        label="_nolegend_",
    )
    ax.scatter(
        x[mask_gt_0],
        y[mask_gt_0],
        color=cmap(i),
        marker=markers[i % len(markers)],
        s=50,
        label=phase_name,
    )
    ax.plot(x, y, color="lightgray", linestyle="-", alpha=0.3, zorder=0)

ax.axhline(0, color="gray", linestyle="--", linewidth=1, label="SI = 0")
ax.set_xlabel("Geoforma", fontsize=12)
ax.set_ylabel("Saturation Index (SI) — mean", fontsize=12)
ax.set_title("Mean saturation indices (SI) by geoforma", fontsize=14, fontweight="bold")
ax.tick_params(axis="x", rotation=45)
for label in ax.get_xticklabels():
    label.set_ha("right")

ax.legend(bbox_to_anchor=(1.05, 1), loc="upper left", title="Phase")
ax.grid(True, linestyle="--", alpha=0.5)

fig.tight_layout()
plt.show()