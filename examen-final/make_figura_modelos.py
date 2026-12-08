"""Figura simplificada de la comparación de modelos (slide 9): baseline, Random Forest y boosting principales.
La tabla completa de los 8 modelos está en el Anexo A."""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, pandas as pd
from common import ROOT
BLUE, ORANGE, GREY, INK, INK2, GRID = "#257de0", "#f47230", "#c8c8c8", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 12, "axes.edgecolor": GREY, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": .8,
    "axes.axisbelow": True, "figure.dpi": 100, "savefig.dpi": 200, "savefig.bbox": "tight", "text.color": INK})
r = pd.read_csv(ROOT / "resultados_seleccion.csv")
keep = {"Baseline: mediana USD/m2 por comuna x tipologia": "Baseline (regla simple)", "RandomForest": "Random Forest",
        "CatBoost (Barrio/Comuna cat.)": "CatBoost", "LightGBM": "LightGBM", "XGBoost": "XGBoost"}
r = r[r["modelo"].isin(keep)].copy(); r["lab"] = r["modelo"].map(keep); r = r.sort_values("MAPE", ascending=False)
fig, ax = plt.subplots(figsize=(6.6, 3.6))
ax.barh(r["lab"], r["MAPE"] * 100, color=[ORANGE if m in ("XGBoost", "LightGBM") else BLUE for m in r["lab"]], height=.65)
for i, v in enumerate(r["MAPE"] * 100): ax.text(v + .3, i, f"{v:.1f}%", va="center", fontsize=11, color=INK2)
ax.set_xlabel("MAPE en CV agrupada, 5 folds (menor = mejor)"); ax.grid(axis="y", visible=False); ax.set_xlim(0, r["MAPE"].max() * 100 * 1.15)
fig.savefig(ROOT / "figuras" / "f4b_modelos_principales.png"); plt.close(fig)
