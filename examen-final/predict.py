"""Aplica el modelo final a datos de test.

Uso:  python predict.py [ruta_test.csv]        (por defecto data/test.csv)
Salida: data/predicciones_test.csv. Si el CSV trae Precio_USD, imprime las métricas.
"""
import sys
import joblib, numpy as np, pandas as pd
from sklearn.metrics import r2_score, mean_absolute_error, mean_absolute_percentage_error
from common import *

path = sys.argv[1] if len(sys.argv) > 1 else DATA / "test.csv"
bundle = joblib.load(MODELS / "final_model.joblib")
te = pd.read_csv(path)
X = features(te, columns=bundle["columns"])
pred = np.exp(np.mean([m.predict(X) for m in bundle["models"].values()], axis=0))

out = te[["Link"]].copy() if "Link" in te.columns else pd.DataFrame(index=te.index)
out["Precio_USD_predicho"] = pred.round(0)
if bundle["target"] in te.columns:
    out["Precio_USD_real"] = te[bundle["target"]].values
    out["error_pct"] = ((pred - out["Precio_USD_real"]) / out["Precio_USD_real"]).round(4)
    yt = out["Precio_USD_real"]
    print(f"n={len(te)}  R2(log)={r2_score(np.log(yt), np.log(pred)):.3f}  MAPE={mean_absolute_percentage_error(yt, pred):.1%}  "
          f"MAE={mean_absolute_error(yt, pred):,.0f} USD  MdAPE={np.median(np.abs(pred - yt) / yt):.1%}")
out.to_csv(DATA / "predicciones_test.csv", index=False)
print(f"Predicciones guardadas en {DATA / 'predicciones_test.csv'}")
