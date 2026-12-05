"""Entrena el modelo final y lo guarda en models/final_model.joblib.

Uso:  python train_model.py
Requiere haber corrido make_split.py (genera data/train.csv y data/test.csv).
Modelo final: promedio de XGBoost + LightGBM sobre log(Precio_USD), con hiperparámetros de best_params.json.
"""
import json
import joblib, numpy as np, pandas as pd
import lightgbm as lgb, xgboost as xgb
from common import *

tr = pd.read_csv(DATA / "train.csv")
X, y = features(tr), np.log(tr[TARGET])
P = json.load(open(ROOT / "best_params.json"))

models = {
    "xgb": xgb.XGBRegressor(random_state=SEED, n_jobs=1, **P["XGBoost"]),
    "lgbm": lgb.LGBMRegressor(random_state=SEED, verbose=-1, subsample_freq=1, n_jobs=1, **P["LightGBM"]),
}
for m in models.values():
    m.fit(X, y)

MODELS.mkdir(exist_ok=True)
joblib.dump({"models": models, "columns": list(X.columns), "target": TARGET}, MODELS / "final_model.joblib")
print(f"Modelo guardado en {MODELS / 'final_model.joblib'}  (n_train={len(tr)}, n_features={X.shape[1]})")
