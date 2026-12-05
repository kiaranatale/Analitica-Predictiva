"""Ablación: ¿cuánto aporta la ubicación? CV agrupada (5 folds) sobre train, XGBoost con best_params.json."""
import json, numpy as np, pandas as pd, xgboost as xgb
from sklearn.model_selection import GroupKFold
from sklearn.metrics import mean_absolute_percentage_error as mape, r2_score
from common import *
tr = pd.read_csv(DATA / "train.csv"); X, y = features(tr), np.log(tr[TARGET]); P = json.load(open(ROOT / "best_params.json"))["XGBoost"]
LOC = ["lat", "lon", "Comuna", "Distancia_subte_km", "Distancia_parque_km", "Tasa_delitos_comuna", "Liquidez_oferta_comuna"]
for nombre, cols in [("Con todas las variables", X.columns), ("Sin ubicación y entorno", [c for c in X.columns if c not in LOC])]:
    oof = np.zeros(len(y))
    for a, b in GroupKFold(5).split(X, y, groups(tr)):
        oof[b] = xgb.XGBRegressor(random_state=SEED, n_jobs=1, **P).fit(X.iloc[a][cols], y.iloc[a]).predict(X.iloc[b][cols])
    print(f"{nombre:28s} R2(log)={r2_score(y, oof):.3f}  MAPE={mape(np.exp(y), np.exp(oof)):.1%}")

# Robustez: generalizar a una comuna nunca vista (CV agrupada por comuna, todas las variables)
com = pd.to_numeric(tr["Comuna"], errors="coerce").fillna(-1).astype(int)
oof = np.zeros(len(y))
for a, b in GroupKFold(5).split(X, y, com):
    oof[b] = xgb.XGBRegressor(random_state=SEED, n_jobs=1, **P).fit(X.iloc[a], y.iloc[a]).predict(X.iloc[b])
print(f"{'CV agrupada por comuna':28s} R2(log)={r2_score(y, oof):.3f}  MAPE={mape(np.exp(y), np.exp(oof)):.1%}")
