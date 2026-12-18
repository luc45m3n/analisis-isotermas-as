import matplotlib.pyplot as plt
import pandas as pd

df = pd.read_csv("indices_saturacion.csv", sep=",")
print(df.head())

phases = {
    "Calcite": "SI_Calcite",
    "Aragonite": "SI_Aragonite",
    "Dolomite": "SI_Dolomite",
    "Magnesite": "SI_Magnesite",
    "Gypsum": "SI_Gypsum",
    "Anhydrite": "SI_Anhydrite",
    "Epsomite": "SI_Epsomite",
    "Glauberite": "SI_Glauberite",
    "Halite": "SI_Halite",
    "Sylvite": "SI_Sylvite",
    "Fluorite": "SI_Fluorite",
    "Nahcolite": "SI_Nahcolite",
    "Natron": "SI_Natron",
    "Thenardite": "SI_Thenardite",
    "Mirabilite": "SI_Mirabilite",
}

fig, ax = plt.subplots(figsize=(14, 8))

cmap = plt.colormaps["tab20"].resampled(len(phases))
markers = [
    "o", "s", "^", "D", "v", "<", ">", "p",
    "*", "h", "H", "+", "x", "d", "|",
]

x = df["Sample"]

for i, (phase_name, col) in enumerate(phases.items()):
    if col not in df.columns:
        print(f"Advertencia: La columna {col} no se encuentra en el archivo.")
        continue

    y = df[col]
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
ax.set_xlabel("Sample", fontsize=12)
ax.set_ylabel("Saturation Index (SI)", fontsize=12)
ax.set_title("Saturation indices (SI) by sample", fontsize=14, fontweight="bold")
ax.tick_params(axis="x", rotation=45)
for label in ax.get_xticklabels():
    label.set_ha("right")

ax.legend(bbox_to_anchor=(1.05, 1), loc="upper left", title="Phase")
ax.grid(True, linestyle="--", alpha=0.5)

fig.tight_layout()
plt.show()