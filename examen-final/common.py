"""Preparación de datos compartida por todos los scripts del examen final.

Target: log(Precio_USD) del precio publicado de venta de un departamento en CABA.
Solo se usan variables disponibles al momento de publicar la propiedad.
"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
RAW = DATA / "dataset_ventas_features.csv"
MODELS = ROOT / "models"
SEED = 42
TARGET = "Precio_USD"

AMEN = ["Aire_acondicionado_individual", "Balcón", "Terraza", "Jardín", "Patio", "Baulera",
        "Cochera", "Lavarropas", "Permite_Mascotas", "Ascensor", "Pileta", "Parrilla", "SUM",
        "Gimnasio", "Sauna", "Laundry", "Seguridad_24hs"]
NUM = ["Sup_Cubierta_m2", "Sup_Total_m2", "Ambientes", "Dormitorios", "Baños", "lat", "lon",
       "Distancia_subte_km", "Distancia_parque_km", "Tasa_delitos_comuna", "Indice_amenities",
       "Liquidez_oferta_comuna", "A_estrenar", "Comuna"] + AMEN
CATS = ["Tipologia", "Disposicion", "Tipo_Unidad", "fuente"]


def load_clean(path=RAW):
    """Carga el dataset de ventas y aplica la limpieza de ENTRENAMIENTO (filtros sobre filas)."""
    d = pd.read_csv(path)
    d = d[~d["_dup_interfuente"].astype(bool)]                      # duplicados entre fuentes
    d = d[(d[TARGET] > 0) & (d["Sup_Cubierta_m2"] > 10)]
    d = d[d[TARGET] <= d[TARGET].quantile(0.99)]                    # excluye super-premium (p99)
    return d.reset_index(drop=True)


def groups(d):
    """Clave de propiedad (dirección + superficie) para que una misma propiedad no caiga en train y test."""
    key = (d["Calle"].fillna("na").astype(str) + "_" + d["Altura"].fillna(-1).astype(str) + "_" +
           d["Sup_Cubierta_m2"].round(0).astype(str))
    return pd.Series(key.factorize()[0], index=d.index)


def features(d, columns=None):
    """Matriz de features. Si se pasa `columns` (las del entrenamiento) se alinea a ellas."""
    X = d[NUM].apply(pd.to_numeric, errors="coerce").copy()
    X["log_sup"] = np.log1p(X["Sup_Cubierta_m2"])
    X["ratio_desc"] = (X["Sup_Total_m2"] - X["Sup_Cubierta_m2"]).clip(lower=0) / X["Sup_Total_m2"].replace(0, np.nan)
    X = pd.concat([X, pd.get_dummies(d[CATS].astype(str), dtype=float)], axis=1)
    if columns is not None:
        X = X.reindex(columns=columns, fill_value=0.0)
    return X
