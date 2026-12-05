# Examen final – Análisis Predictivo: modelo de valuación de departamentos en CABA

**Caso de negocio:** un fondo de inversión inmobiliaria necesita estimar el precio justo de una publicación de venta
para detectar propiedades publicadas por debajo de su valor esperado (candidatas a compra).

- **Target:** `log(Precio_USD)` (precio publicado). **Unidad:** una publicación de departamento en venta (Argenprop + Remax).
- **Datos:** `data/dataset_ventas_features.csv` (salida del pipeline del TP de Analítica Descriptiva:
  <https://github.com/kiaranatale/Trabajo-Practico-Real-State-Analytics>).
- **Limpieza:** se descartan duplicados entre fuentes, superficie ≤ 10 m² y el 1 % de precios más altos (p99).
- **Partición:** hold-out de test del 20 % agrupado por propiedad (dirección + superficie); CV agrupada de 5 folds sobre train para elegir modelos.
- **Métrica:** MAPE (principal), MAE en USD y R² sobre el log.
- **Modelo final:** promedio de XGBoost + LightGBM (hiperparámetros en `best_params.json`).

| Test (705 propiedades) | R² (log) | MAPE | MAE (USD) |
|---|---|---|---|
| Baseline: mediana USD/m² por comuna × tipología | 0,755 | 25,2 % | 41.915 |
| **Modelo final** | **0,874** | **17,5 %** | **31.095** |

## Cómo reproducir
```bash
pip install -r requirements.txt
python make_split.py     # genera data/train.csv y data/test.csv (una vez)
python train_model.py    # entrena y guarda models/final_model.joblib
python predict.py        # aplica el modelo a data/test.csv -> data/predicciones_test.csv
```
## Entregables
- **Presentación:** `presentacion/Presentacion_Examen_Final.pptx` (y `.pdf`), 13 slides + 4 de anexo, con notas del orador. Se regenera con `node presentacion/build_deck.js`.
- **Entrenamiento:** `train_model.py` · **Aplicación al test:** `predict.py` · utilidades comunes en `common.py`.
- **Respaldo:** `select_models.py` (comparación de modelos con CV agrupada → `resultados_seleccion.csv`), `tune.py` (búsqueda aleatoria),
`ablacion_ubicacion.py` (aporte de la ubicación) y `make_figures.py` (figuras en `figuras/`).
No hacen falta para reproducir el modelo final.
`models/` está en el `.gitignore` del repo: el modelo se regenera con `train_model.py`.
