"""Selección de modelos: CV agrupada (5 folds) sobre TRAIN. No toca el test."""
import warnings, time, json
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import RidgeCV
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_absolute_percentage_error
import lightgbm as lgb, xgboost as xgb
from catboost import CatBoostRegressor
from common import *

tr = pd.read_csv(DATA / "train.csv")
X, y, g = features(tr), np.log(tr[TARGET]), groups(tr)
cv = list(GroupKFold(5).split(X, y, g))

def metrics(y_log, p_log):
    yt, pt = np.exp(y_log), np.exp(p_log)
    return dict(R2_log=r2_score(y_log, p_log), MAPE=mean_absolute_percentage_error(yt, pt),
                MAE_USD=mean_absolute_error(yt, pt), MdAPE=float(np.median(np.abs(pt - yt) / yt)))

def cv_eval(name, make_model, Xm=X):
    t = time.time(); oof = np.zeros(len(y))
    for a, b in cv:
        m = make_model(); m.fit(Xm.iloc[a], y.iloc[a]); oof[b] = m.predict(Xm.iloc[b])
    r = dict(modelo=name, **metrics(y, oof), seg=round(time.time() - t, 1)); print(r); return r, oof

# Baseline 0: mediana de USD/m2 por Comuna x Tipologia, por superficie
oof = np.zeros(len(y))
for a, b in cv:
    ref = (tr.iloc[a].assign(pm2=lambda d: d[TARGET] / d["Sup_Cubierta_m2"])
           .groupby(["Comuna", "Tipologia"])["pm2"].median())
    glob = (tr.iloc[a][TARGET] / tr.iloc[a]["Sup_Cubierta_m2"]).median()
    k = list(zip(tr.iloc[b]["Comuna"], tr.iloc[b]["Tipologia"]))
    pm2 = np.array([ref.get(i, glob) for i in k])
    oof[b] = np.log(pm2 * tr.iloc[b]["Sup_Cubierta_m2"].values)
rows = [dict(modelo="Baseline: mediana USD/m2 por comuna x tipologia", **metrics(y, oof), seg=0)]; print(rows[0])

imp = lambda: SimpleImputer(strategy="median")
cands = {
 "Ridge": lambda: make_pipeline(imp(), StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 20))),
 "RandomForest": lambda: make_pipeline(imp(), RandomForestRegressor(400, min_samples_leaf=2, n_jobs=-1, random_state=SEED)),
 "ExtraTrees": lambda: make_pipeline(imp(), ExtraTreesRegressor(500, min_samples_leaf=2, n_jobs=-1, random_state=SEED)),
 "HistGB": lambda: HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, max_leaf_nodes=15, l2_regularization=1.0, random_state=SEED),
 "LightGBM": lambda: lgb.LGBMRegressor(n_estimators=600, learning_rate=0.03, num_leaves=15, min_child_samples=15, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0, random_state=SEED, verbose=-1),
 "XGBoost": lambda: xgb.XGBRegressor(n_estimators=600, learning_rate=0.03, max_depth=5, subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0, random_state=SEED, n_jobs=-1),
}
oofs = {}
for n, mk in cands.items():
    r, o = cv_eval(n, mk); rows.append(r); oofs[n] = o

# CatBoost con Barrio/Comuna como categóricas nativas
Xc = tr[NUM + CATS + ["Barrio"]].copy()
Xc["Barrio"] = Xc["Barrio"].fillna("NA").astype(str)
for c in CATS: Xc[c] = Xc[c].astype(str)
Xc["Comuna"] = Xc["Comuna"].fillna(-1).astype(int).astype(str)
cat_idx = [Xc.columns.get_loc(c) for c in CATS + ["Barrio", "Comuna"]]
r, o = cv_eval("CatBoost (Barrio/Comuna cat.)", lambda: CatBoostRegressor(iterations=800, learning_rate=0.05, depth=6, random_seed=SEED, verbose=0, cat_features=cat_idx), Xc)
rows.append(r); oofs["CatBoost"] = o

# Ensamble simple de los mejores boosting
top = sorted([r for r in rows if r["modelo"] in ("HistGB", "LightGBM", "XGBoost", "CatBoost (Barrio/Comuna cat.)")], key=lambda r: r["MAPE"])[:3]
names = [("CatBoost" if t["modelo"].startswith("CatBoost") else t["modelo"]) for t in top]
ens = np.mean([oofs[n] for n in names], axis=0)
rows.append(dict(modelo="Ensamble promedio " + "+".join(names), **metrics(y, ens), seg=0)); print(rows[-1])

res = pd.DataFrame(rows).sort_values("MAPE"); res.to_csv(ROOT / "resultados_seleccion.csv", index=False)
print("\n", res.round(3).to_string(index=False))
