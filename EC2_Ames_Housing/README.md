# Proyecto Integrador — Tasación de viviendas (Ames Housing)

SIS-351 Machine Learning · Metodología CRISP-DM

- **Parte I (EC2) — completada:** regresión con baseline, modelos clásicos, aprendizaje no supervisado
  (PCA, K-Means, comparables) y AutoML (FLAML) como benchmark, más 14 pruebas de verificación.
- **Parte II — completada:** Deep Learning (MLP / autoencoder tabular), embeddings, recuperación de
  propiedades similares, MLOps y demo. Ver `CLAUDE.md` para el contexto completo y el plan.

## Estructura
| Carpeta | Contenido |
|---|---|
| `data/` | `AmesHousing.csv` (versión completa, 2 930 ventas) |
| `notebooks/` | `EC2_Ames_Housing_CRISP-DM.ipynb` — Parte I ejecutada |
| `src/` | `features.py` (feature engineering), `build_notebook_ec2.py` (genera el notebook) |
| `models/` | Lasso elegido y artefactos no supervisados (`.joblib`) |
| `reports/` | Tablas (`.csv`) y figuras (`figures/`) |
| `config/` | `experiment_config.json`, `automl_config.json` |
| `docs/` | Informe y guion de la Parte I, fotos de la guía del docente |

## Cómo ejecutar
```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook notebooks/EC2_Ames_Housing_CRISP-DM.ipynb   # Run All (~12 min en CPU)
```

## Resultados Parte I (test)
| Modelo | RMSE log | MAPE | R² |
|---|---|---|---|
| Baseline (calidad + tamaño) | 0.182 | 14.4 % | 0.837 |
| **Lasso (elegido)** | **0.108** | **7.8 %** | **0.947** |
| AutoML FLAML (LightGBM) | 0.110 | 7.4 % | 0.945 |

## Parte II — Deep Learning, embeddings y MLOps
```bash
pip install -r requirements.txt -r requirements-api.txt mlflow nbconvert pytest
jupyter notebook notebooks/PII_Ames_Housing_CRISP-DM.ipynb   # Run All: entrena MLP/autoencoder, registra en MLflow, guarda models/pii/
python -m pytest -q tests                                      # 16 pruebas del sistema servido
uvicorn src.api:app --port 8000                                # demo: http://127.0.0.1:8000 · Swagger: /docs
mlflow ui --backend-store-uri sqlite:///mlflow.db             # experimentos: http://127.0.0.1:5000
docker build -t tasador-ames . && docker run -p 8000:8000 tasador-ames   # opcional
```
Código: `src/dl_models.py` (MLP y autoencoder en PyTorch), `src/sistema.py` (tasación + comparables),
`src/api.py` + `src/demo.html` (FastAPI), `src/monitoring.py` (PSI). Documentos: `docs/INFORME_TECNICO_PII.pdf`,
`docs/PRESENTACION_PII.pdf`, `docs/GUION_Y_PREGUNTAS_PII.md`.

| Modelo (test) | RMSE log | MAPE | R² |
|---|---|---|---|
| **Ensamble Lasso + MLP (w = 0.5) — producción v2.0.0** | **0.108** | **7.56 %** | **0.949** |
| MLP (5 semillas) | 0.112 | 7.55 % | — |
| 5 comparables en el embedding del autoencoder supervisado | 0.134 | 9.47 % | — |

## Fuente
De Cock, D. (2011). *Ames, Iowa: Alternative to the Boston Housing Data as an End of Semester Regression
Project.* Journal of Statistics Education, 19(3).
