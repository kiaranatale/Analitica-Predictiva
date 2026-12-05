"""Búsqueda aleatoria de hiperparámetros (CV agrupada sobre TRAIN)."""
import warnings, json
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from scipy.stats import randint, uniform, loguniform
from sklearn.model_selection import GroupKFold, RandomizedSearchCV, cross_val_predict
from sklearn.metrics import mean_absolute_percentage_error as mape
import lightgbm as lgb, xgboost as xgb
from common import *

tr = pd.read_csv(DATA / "train.csv")
X, y, g = features(tr), np.log(tr[TARGET]), groups(tr)
cv = list(GroupKFold(5).split(X, y, g))
spaces = {
 "LightGBM": (lgb.LGBMRegressor(random_state=SEED, verbose=-1, subsample_freq=1, n_jobs=1), dict(
    n_estimators=randint(300, 900), learning_rate=loguniform(0.01, 0.1), num_leaves=randint(7, 48),
    min_child_samples=randint(5, 40), subsample=uniform(0.6, 0.4), colsample_bytree=uniform(0.5, 0.5),
    reg_lambda=loguniform(0.1, 20), reg_alpha=loguniform(1e-3, 5))),
 "XGBoost": (xgb.XGBRegressor(random_state=SEED, n_jobs=1), dict(
    n_estimators=randint(300, 900), learning_rate=loguniform(0.01, 0.1), max_depth=randint(3, 8),
    min_child_weight=randint(1, 10), subsample=uniform(0.6, 0.4), colsample_bytree=uniform(0.5, 0.5),
    reg_lambda=loguniform(0.1, 20), reg_alpha=loguniform(1e-3, 5))),
}
best = {}
for name, (est, sp) in spaces.items():
    s = RandomizedSearchCV(est, sp, n_iter=30, cv=cv, scoring="neg_root_mean_squared_error", random_state=SEED, n_jobs=2)
    s.fit(X, y)
    oof = cross_val_predict(s.best_estimator_, X, y, cv=cv)
    m = mape(np.exp(y), np.exp(oof))
    print(f"{name}: RMSE(log)={-s.best_score_:.4f}  MAPE={m:.3%}  params={ {k: (round(v,4) if isinstance(v,float) else v) for k,v in s.best_params_.items()} }")
    best[name] = {k: (float(v) if isinstance(v, (np.floating,)) else int(v) if isinstance(v, (np.integer,)) else v) for k, v in s.best_params_.items()}
json.dump(best, open(ROOT / "best_params.json", "w"), indent=2)
