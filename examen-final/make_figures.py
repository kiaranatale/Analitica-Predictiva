"""Genera las figuras de la presentación (figuras/*.png) y figuras/metricas.json.
Requiere data/train.csv, data/test.csv y models/final_model.joblib (correr antes make_split.py y train_model.py)."""
import json, warnings
warnings.filterwarnings("ignore")
import joblib, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import xgboost as xgb
from common import *

OUT = ROOT / "figuras"; OUT.mkdir(exist_ok=True)
BLUE, ORANGE, GREY, INK, INK2, GRID = "#257de0", "#f47230", "#c8c8c8", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 12, "axes.edgecolor": GREY, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": .8,
    "axes.axisbelow": True, "figure.dpi": 100, "savefig.dpi": 200, "savefig.bbox": "tight", "text.color": INK})
fmt_k = lambda v, _=None: f"{v/1000:,.0f} k".replace(",", ".")

tr, te = pd.read_csv(DATA / "train.csv"), pd.read_csv(DATA / "test.csv")
bundle = joblib.load(MODELS / "final_model.joblib")
Xte = features(te, columns=bundle["columns"]); yte = te[TARGET].values
pred = np.exp(np.mean([m.predict(Xte) for m in bundle["models"].values()], axis=0))
ape = np.abs(pred - yte) / yte

# f1 · distribución del precio (train)
fig, ax = plt.subplots(1, 2, figsize=(9, 3.9))
ax[0].hist(tr[TARGET] / 1000, bins=40, color=BLUE); ax[0].set_xlabel("Precio publicado (miles de USD)"); ax[0].set_ylabel("Propiedades"); ax[0].set_title("Escala original: cola larga a la derecha", loc="left", fontsize=12)
ax[1].hist(np.log10(tr[TARGET]), bins=40, color=BLUE); ax[1].set_xlabel("log10(Precio USD)"); ax[1].set_title("Escala log: casi simétrica", loc="left", fontsize=12)
fig.savefig(OUT / "f1_distribucion_precio.png"); plt.close(fig)

# f2 · USD/m2 mediano por comuna (train)
t = tr.assign(pm2=tr[TARGET] / tr["Sup_Cubierta_m2"]).dropna(subset=["Comuna"])
g = t.groupby("Comuna")["pm2"].agg(["median", "count"]).sort_values("median")
fig, ax = plt.subplots(figsize=(7.5, 4.8))
ax.barh([f"Comuna {int(c)}" for c in g.index], g["median"], color=BLUE, height=.7)
for i, (m, n) in enumerate(zip(g["median"], g["count"])): ax.text(m + 25, i, f"{m:,.0f}".replace(",", ".") + f"  (n={n})", va="center", fontsize=9.5, color=INK2)
ax.set_xlabel("USD por m² cubierto (mediana)"); ax.grid(axis="y", visible=False); ax.set_xlim(0, g["median"].max() * 1.22)
fig.savefig(OUT / "f2_precio_m2_comuna.png"); plt.close(fig)
cm = g["median"]

# f3 · superficie vs precio (train, log-log)
fig, ax = plt.subplots(figsize=(6.5, 4.6))
ax.scatter(tr["Sup_Cubierta_m2"], tr[TARGET] / 1000, s=9, alpha=.35, color=BLUE, linewidths=0)
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("Superficie cubierta (m², escala log)"); ax.set_ylabel("Precio (miles de USD, escala log)")
for a in (ax.xaxis, ax.yaxis): a.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
fig.savefig(OUT / "f3_superficie_vs_precio.png"); plt.close(fig)
corr_sup = float(np.corrcoef(np.log(tr["Sup_Cubierta_m2"]), np.log(tr[TARGET]))[0, 1])

# f4 · comparación de modelos (CV agrupada sobre train)
r = pd.read_csv(ROOT / "resultados_seleccion.csv").sort_values("MAPE", ascending=False)
lab = r["modelo"].str.replace("Baseline: mediana USD/m2 por comuna x tipologia", "Baseline (mediana USD/m² comuna×tipología)").str.replace(r"Ensamble promedio .*", "Ensamble CatBoost+XGB+LGBM", regex=True).str.replace(r" \(Barrio/Comuna cat\.\)", "", regex=True)
fig, ax = plt.subplots(figsize=(6.6, 4.3))
cols = [ORANGE if ("XGBoost" == m or "LightGBM" == m) else BLUE for m in lab]
ax.barh(lab, r["MAPE"] * 100, color=cols, height=.7)
for i, v in enumerate(r["MAPE"] * 100): ax.text(v + .3, i, f"{v:.1f}%", va="center", fontsize=10.5, color=INK2)
ax.set_xlabel("MAPE en CV agrupada, 5 folds (menor = mejor)"); ax.grid(axis="y", visible=False); ax.set_xlim(0, r["MAPE"].max() * 100 * 1.15)
fig.savefig(OUT / "f4_comparacion_modelos.png"); plt.close(fig)

# f5 · predicho vs real (test)
fig, ax = plt.subplots(figsize=(6, 5.2))
ax.scatter(yte / 1000, pred / 1000, s=11, alpha=.45, color=BLUE, linewidths=0)
lim = [yte.min() / 1000 * .85, yte.max() / 1000 * 1.15]; ax.plot(lim, lim, color=INK, lw=1.2)
ax.fill_between(lim, [l * .8 for l in lim], [l * 1.2 for l in lim], color=BLUE, alpha=.08, lw=0)
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lim); ax.set_ylim(lim)
ax.set_xlabel("Precio real (miles de USD)"); ax.set_ylabel("Precio predicho (miles de USD)")
for a in (ax.xaxis, ax.yaxis): a.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
ax.text(.04, .94, "Banda sombreada: ±20 %", transform=ax.transAxes, fontsize=10.5, color=INK2, va="top")
fig.savefig(OUT / "f5_predicho_vs_real.png"); plt.close(fig)
within20 = float((ape <= .2).mean())

# f6 · importancia por grupo y por variable (|contribución| media, XGB + LGBM, test)
contrib = []
for k, m in bundle["models"].items():
    c = m.get_booster().predict(xgb.DMatrix(Xte), pred_contribs=True)[:, :-1] if k == "xgb" else m.predict(Xte, pred_contrib=True)[:, :-1]
    contrib.append(np.abs(c).mean(0))
imp = pd.Series(np.mean(contrib, axis=0), index=Xte.columns)
def grupo(c):
    if c in ("Sup_Cubierta_m2", "Sup_Total_m2", "log_sup", "ratio_desc", "Ambientes", "Dormitorios", "Baños"): return "Tamaño y ambientes"
    if c in ("lat", "lon", "Comuna", "Distancia_subte_km", "Distancia_parque_km", "Tasa_delitos_comuna", "Liquidez_oferta_comuna"): return "Ubicación y entorno"
    if c in AMEN or c == "Indice_amenities": return "Amenities"
    if c.startswith("fuente"): return "Fuente de publicación"
    return "Tipo y estado de la unidad"
gi = imp.groupby(imp.index.map(grupo)).sum().sort_values(); gi = gi / gi.sum() * 100
nombres = {"Sup_Cubierta_m2": "Superficie cubierta", "Sup_Total_m2": "Superficie total", "log_sup": "log superficie", "lat": "Latitud", "lon": "Longitud", "Comuna": "Comuna", "Baños": "Baños", "Ambientes": "Ambientes", "Dormitorios": "Dormitorios", "Distancia_subte_km": "Distancia a subte", "Distancia_parque_km": "Distancia a parque", "Tasa_delitos_comuna": "Tasa de delitos (comuna)", "Liquidez_oferta_comuna": "Liquidez de oferta (comuna)", "Indice_amenities": "Índice de amenities", "Cochera": "Cochera", "A_estrenar": "A estrenar", "ratio_desc": "% superficie descubierta"}
top = imp.sort_values().tail(10)
fig, ax = plt.subplots(1, 2, figsize=(11, 4.4), gridspec_kw={"width_ratios": [1, 1.1]})
ax[0].barh(gi.index, gi.values, color=[ORANGE if i == len(gi) - 1 else BLUE for i in range(len(gi))], height=.65)
for i, v in enumerate(gi.values): ax[0].text(v + 1, i, f"{v:.0f}%", va="center", fontsize=11, color=INK2)
ax[0].set_title("Aporte por grupo de variables", loc="left", fontsize=12); ax[0].set_xlim(0, gi.max() * 1.2); ax[0].grid(axis="y", visible=False); ax[0].set_xlabel("% de la contribución total (|SHAP| medio)")
ax[1].barh([nombres.get(c, c.replace("_", " ")) for c in top.index], top.values, color=BLUE, height=.65)
ax[1].set_title("Top 10 variables individuales", loc="left", fontsize=12); ax[1].grid(axis="y", visible=False); ax[1].set_xlabel("|contribución| media en log(precio)")
fig.tight_layout(); fig.savefig(OUT / "f6_importancia.png"); plt.close(fig)

# f7 · error por segmento (test)
te["ape"] = ape; te["cuartil"] = pd.qcut(te[TARGET], 4, labels=["Q1 (más baratas)", "Q2", "Q3", "Q4 (más caras)"])
sc = te.groupby("cuartil")["ape"].median() * 100; st = te.groupby("Tipologia")["ape"].median().reindex(["monoamb", "2A", "3A", "4+A"]) * 100
fig, ax = plt.subplots(1, 2, figsize=(7.4, 3.9), sharey=True)
ax[0].bar(sc.index.astype(str), sc.values, color=BLUE, width=.65); ax[0].set_title("Por cuartil de precio", loc="left", fontsize=12)
ax[1].bar(["Monoamb.", "2 amb.", "3 amb.", "4+ amb."], st.values, color=BLUE, width=.65); ax[1].set_title("Por tipología", loc="left", fontsize=12)
for a, s in zip(ax, (sc, st)):
    a.grid(axis="x", visible=False)
    for i, v in enumerate(s.values): a.text(i, v + .3, f"{v:.1f}%", ha="center", fontsize=11, color=INK2)
    a.tick_params(axis="x", labelsize=9)
ax[0].set_ylabel("Error porcentual mediano"); ax[0].set_ylim(0, 21)
fig.savefig(OUT / "f7_error_segmento.png"); plt.close(fig)

# CV agrupada del modelo final (promedio XGB + LGBM con best_params.json) sobre train
import lightgbm as lgb
from sklearn.model_selection import GroupKFold
from sklearn.metrics import mean_absolute_percentage_error as _mape, mean_absolute_error as _mae, r2_score as _r2
P = json.load(open(ROOT / "best_params.json")); Xtr, ytr = features(tr), np.log(tr[TARGET]); oof = np.zeros(len(ytr))
for a, b in GroupKFold(5).split(Xtr, ytr, groups(tr)):
    ms = [xgb.XGBRegressor(random_state=SEED, n_jobs=1, **P["XGBoost"]), lgb.LGBMRegressor(random_state=SEED, verbose=-1, subsample_freq=1, n_jobs=1, **P["LightGBM"])]
    oof[b] = np.mean([m.fit(Xtr.iloc[a], ytr.iloc[a]).predict(Xtr.iloc[b]) for m in ms], axis=0)
cv_final = {"R2_log": round(float(_r2(ytr, oof)), 3), "MAPE_pct": round(float(_mape(np.exp(ytr), np.exp(oof))) * 100, 1), "MAE_USD": round(float(_mae(np.exp(ytr), np.exp(oof))))}

# f8 · metricas: sin variables de ubicación vs con (CV agrupada, train) -> valores medidos aparte
json.dump({"cv_final": cv_final, "n_train": len(tr), "n_test": len(te), "corr_log_sup_log_precio": round(corr_sup, 3), "pm2_comuna_min": [int(cm.idxmin()), round(float(cm.min()))],
           "pm2_comuna_max": [int(cm.idxmax()), round(float(cm.max()))], "pct_pred_dentro_20": round(within20 * 100, 1),
           "mediana_precio_train": round(float(tr[TARGET].median())), "media_precio_train": round(float(tr[TARGET].mean())),
           "grupos_shap_pct": {k: round(float(v), 1) for k, v in gi.items()},
           "top_vars": {nombres.get(c, c): round(float(v), 4) for c, v in top.items()},
           "ape_mediano_cuartil": {str(k): round(float(v), 1) for k, v in sc.items()}, "ape_mediano_tipologia": {k: round(float(v), 1) for k, v in st.items()}},
          open(OUT / "metricas.json", "w"), indent=2, ensure_ascii=False)
print("ok", sorted(p.name for p in OUT.iterdir()))
