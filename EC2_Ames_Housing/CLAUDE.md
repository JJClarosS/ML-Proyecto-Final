# CLAUDE.md — Contexto del proyecto (leer primero)

Proyecto integrador de **SIS-351 Machine Learning** (universidad, Bolivia, 2026-I). Trabajo grupal.
Dominio: **Inmobiliario — tasación de viviendas** con el dataset **Ames Housing**.
Idioma de todo el trabajo (código comentado, notebooks, informes, slides): **español**.

- **Parte I (EC2, 20 % de la nota): TERMINADA y defendida.** ML clásico con CRISP-DM.
- **Parte II (evaluación final integrada): LO QUE HAY QUE HACER AHORA.** Deep Learning, embeddings,
  MLOps, recuperación semántica de propiedades similares y demo del sistema integrado.

Las diapositivas del docente (fotos) están en `docs/diapositivas_docente/`. Son la fuente de verdad sobre
requisitos; revisarlas antes de decidir alcance. La **rúbrica específica de la Parte II aún no se recibió**:
si el usuario la comparte, adaptarse a ella por encima de este plan.

---

## 1. Estructura de la carpeta

```
EC2_Ames_Housing/
├── CLAUDE.md                  ← este archivo
├── README.md                  ← instrucciones de ejecución de la Parte I
├── requirements.txt
├── data/AmesHousing.csv       ← dataset completo (2 930 × 82)
├── notebooks/EC2_Ames_Housing_CRISP-DM.ipynb   ← notebook Parte I, ejecutado con salidas
├── src/features.py            ← AmesFeatures (feature engineering reutilizable)
├── src/build_notebook_ec2.py  ← script que genera el notebook (python src/build_notebook_ec2.py <ruta.ipynb>)
├── models/                    ← modelo_elegido.joblib (Lasso) + no_supervisado.joblib (PCA, KMeans, NN)
├── reports/                   ← tablas CSV + reports/figures/*.png (13 figuras)
├── config/                    ← experiment_config.json, automl_config.json
└── docs/
    ├── INFORME_TECNICO_EC2.md        ← informe completo Parte I
    ├── GUION_Y_PREGUNTAS_EC2.md      ← guion de defensa + 20 preguntas
    └── diapositivas_docente/         ← 24 fotos de la guía del docente (requisitos)
```

## 2. Requisitos del curso (de las diapositivas)

**Matriz de asignación técnica (Grupo 4 – Inmobiliario – Ames Housing):**
| Foco ML | Foco DL | Foco MLOps |
|---|---|---|
| Regresión lineal/no lineal, AutoML | **Autoencoder tabular / MLP** | **Tasación + propiedades similares** |

(En la diapositiva de requisitos Ames aparece como "Grupo 1 – Predicción de precios inmobiliarios";
es el mismo proyecto.)

**Continuidad hacia la Parte II (diapositiva 24) — se incorpora:**
1. Deep Learning apropiado al problema
2. Embeddings y representaciones avanzadas
3. MLOps: tracking, versionado e inferencia
4. RAG o recuperación semántica/visual
5. Demo del sistema integrado
6. Monitoreo y política de actualización
7. Integración y defensa final

**Reglas metodológicas que siguen vigentes (diapositiva 22):**
- No usar el test para seleccionar modelos o hiperparámetros.
- No ajustar imputadores/escaladores/selección de variables con test.
- Registrar todo muestreo, descarte o transformación relevante.
- Comparación justa entre modelos (misma partición, mismas variables, misma métrica).
- No presentar clustering/reducción de dimensionalidad sin interpretación.
- Una mejora de métrica no basta: analizar costo, errores y limitaciones.
- "Código que ejecuta no equivale automáticamente a experimento válido."
- Integridad académica: declarar librerías, tutoriales y uso de IA. Cada integrante debe poder defenderlo todo.

**Entregables tipo (Parte I, probablemente similares en Parte II):** informe técnico (PDF/DOCX, 8–12 págs.),
repositorio reproducible (data, notebooks, src, models, reports, config, README, requirements),
presentación de defensa (10–12 min + 5–8 min preguntas), evidencia (antes AutoML; ahora probablemente MLOps/demo).

## 3. Lo que se hizo en la Parte I (no rehacer; reutilizar)

**Problema:** regresión de `SalePrice`, modelado como `log1p(SalePrice)` (error relativo).
Criterios de éxito: RMSE log < 0.13, MAPE < 10 %, ≥ 30 % mejor que baseline, entrenable en laptop.

**Preparación (todo dentro de `Pipeline`, fit solo en train):**
- Limpieza fija: excluir 5 casas con `Gr Liv Area > 4000` (recomendación De Cock); eliminar
  `Order`, `PID`, `Sale Type`, `Sale Condition` (leakage: post-venta); `MS SubClass` → str.
- `AmesFeatures` (sin estado): calidades Po–Ex → 1–5 (0 = no tiene), `TotalSF`, `TotalBath`, `HouseAge`,
  `YearsSinceRemod`, `PorchSF`, `QualxArea`, `HasGarage`, `HasBsmt`.
- Numéricas: mediana + StandardScaler. Categóricas: `None` + OneHot(`min_frequency=10`,
  `handle_unknown="infrequent_if_exist"`) → 242 columnas.
- Target: `TransformedTargetRegressor(func=np.log1p, inverse_func=np.expm1)`.

**Partición (REUTILIZAR EXACTAMENTE en Parte II para comparación justa):**
```python
df = df_raw[df_raw["Gr Liv Area"] <= 4000].drop(columns=["Order","PID","Sale Type","Sale Condition"])
df["MS SubClass"] = df["MS SubClass"].astype(str)
X, y = df.drop(columns="SalePrice"), df["SalePrice"]
X_tmp, X_test, y_tmp, y_test = train_test_split(X, y, test_size=0.20, stratify=pd.qcut(y,5,labels=False), random_state=42)
X_train, X_val, y_train, y_val = train_test_split(X_tmp, y_tmp, test_size=0.25,
                                                  stratify=pd.qcut(y_tmp,5,labels=False), random_state=42)
# 1 755 train / 585 val / 585 test. CV: KFold(5, shuffle=True, random_state=42)
```
(Las copias del CSV pueden traer una columna `Unnamed: 0`; eliminar columnas que empiecen con "Unnamed".)

**Resultados (benchmarks que la Parte II debe superar o igualar):**
| Modelo | RMSE log val | RMSE log test | MAPE test | R² test |
|---|---|---|---|---|
| B0 Mediana | 0.403 | — | — | — |
| B1 Lineal (Overall Qual + Gr Liv Area) | 0.198 | 0.182 | 14.4 % | 0.837 |
| Ridge (alpha 146.8) | 0.117 | — | — | — |
| **Lasso (alpha 0.00089) — elegido** | **0.115** | **0.108** | **7.8 %** | **0.947** |
| Random Forest | 0.123 | — | — | — |
| HistGradientBoosting | 0.117 | — | — | — |
| AutoML FLAML (LightGBM) | 0.114 | 0.110 | 7.4 % | 0.945 |
| 5 comparables k-NN (no supervisado) | — | 0.141 | 10.2 % | 0.899 |

Hallazgos clave: los árboles sobreajustan (RMSE train ≈ 0.05); casas baratas (Q1) tienen 12 % de error y se
sobreestiman; barrios con más error: Edwards, IDOTRR, Timber, OldTown; la curva de aprendizaje sigue bajando.

**No supervisado:** 14 variables estructurales (`UNSUP_COLS` en `src/features.py`, `Lot Area` en log),
sin precio ni barrio. PCA: PC1 = tamaño-calidad-modernidad (corr 0.92 con log-precio). K-Means k=4 (silhouette
0.19): antiguas económicas 124k, antiguas amplias 165k, nuevas medianas 198k, premium nuevas 295k.
k-NN de comparables = prototipo de "propiedades similares".

**Verificación:** 14/14 pruebas (reproducibilidad, robustez a nulos/categorías nuevas, monotonía en área/calidad/
antigüedad). Intervalo 80 % por cuantiles de residuos de validación: [−9.6 %, +13.0 %], cobertura test 79.5 %.

**Cargar el modelo de la Parte I en un script** (fue serializado con `AmesFeatures` definida en el notebook):
```python
import __main__, joblib
from src.features import AmesFeatures
__main__.AmesFeatures = AmesFeatures
lasso = joblib.load("models/modelo_elegido.joblib")
```

## 4. Plan propuesto para la Parte II

Mantener CRISP-DM como hilo conductor y ahora sí cubrir la fase 6 (Despliegue). Crear
`notebooks/PII_*.ipynb` y código en `src/` (no tocar los artefactos de la Parte I; son la línea base).

### 4.1 Deep Learning (PyTorch, CPU)
- **MLP tabular** para regresión de `log1p(SalePrice)` sobre la MISMA salida del pipeline de preparación
  (242 columnas) y la MISMA partición. Early stopping con validación, dropout, weight decay, BatchNorm.
  Tuning básico (capas, ancho, lr) con validación, nunca con test. Reportar curva de pérdida train/val.
- Comparar contra Lasso y AutoML en la misma tabla (RMSE log, MAPE, MAE, R², tiempo). Esperable que el
  MLP empate o quede cerca: con ~2 300 filas el DL no siempre gana → discutirlo honestamente (regla 6).
- Opcional (el docente mencionó Transformers): **FT-Transformer** / TabTransformer sobre las variables
  (embeddings por columna categórica + atención). Solo como experimento comparado, no como núcleo.
- Opcional: embeddings aprendidos para variables categóricas (entity embeddings, p. ej. `Neighborhood`).

### 4.2 Embeddings y representaciones
- **Autoencoder tabular** (encoder → espacio latente de 8–16 dims → decoder) entrenado solo con train sobre
  las variables estructurales (sin precio). Comparar contra PCA (error de reconstrucción, varianza explicada,
  correlación del espacio latente con el precio, visualización UMAP/t-SNE coloreada por precio y por cluster).
- Opcional: autoencoder supervisado/multitarea (reconstrucción + precio) para un espacio donde la cercanía
  refleje valor.
- Evaluar el embedding como base de comparables: k-NN en el espacio latente vs k-NN en el espacio estandarizado
  de la Parte I (MAPE 10.2 %) y vs PCA.

### 4.3 Recuperación semántica: "propiedades similares"
- Índice vectorial (FAISS `IndexFlatL2`/`IndexFlatIP`, o `sklearn.NearestNeighbors` si FAISS falla en Windows)
  sobre los embeddings del autoencoder de todas las casas de train(+val).
- Consulta: casa nueva → embedding → top-k comparables con su precio, barrio y distancia; explicar por qué son
  similares (variables más cercanas).
- Opcional "semántico" con texto: generar una descripción textual por casa a partir de sus variables
  (p. ej. "casa de 2 pisos, 3 dormitorios, calidad buena, en CollgCr, construida en 2003") y usar un
  sentence-transformer multilingüe para búsqueda en lenguaje natural ("casa nueva con garaje doble cerca de
  NridgHt"). Opcional RAG: un LLM redacta el informe de tasación usando como contexto la predicción, el
  intervalo y los comparables recuperados.

### 4.4 MLOps
- **Tracking y registro:** MLflow (experimentos de MLP/AE/FT-Transformer con parámetros, métricas, artefactos;
  model registry con versiones). Alternativa ligera: DVC para datos.
- **Pipeline reproducible:** scripts `src/train_*.py`, `src/evaluate.py`, configuración en `config/*.yaml`,
  semilla fija; idealmente `Makefile` o `dvc.yaml` con etapas prepare → train → evaluate → index.
- **Inferencia:** API **FastAPI** con endpoints `POST /tasar` (precio + intervalo 80 %) y
  `POST /similares` (top-k comparables), validación de entrada con Pydantic, `GET /health`.
- **Empaquetado:** `Dockerfile` (+ `docker-compose` con MLflow opcional).
- **Tests:** `pytest` reutilizando las 14 pruebas de la Parte I (reproducibilidad, robustez, monotonía,
  cobertura del intervalo) aplicadas al modelo servido.
- **Monitoreo y política de actualización:** detección de drift (p. ej. Evidently o PSI/KS propios) sobre
  variables clave y sobre el error cuando hay precios reales; simular "datos nuevos" usando `Yr Sold`
  (entrenar con 2006–2008, monitorear 2009–2010). Definir umbrales y regla de reentrenamiento.

### 4.5 Demo del sistema integrado
- App **Streamlit** o **Gradio**: formulario de la casa → precio estimado + intervalo + segmento de mercado +
  tabla/mapa de propiedades similares + (opcional) explicación generada. Consume la API de FastAPI.

### 4.6 Entregables a preparar
- Notebooks Parte II con CRISP-DM (fase 6 incluida), informe técnico actualizado, repositorio con README de
  ejecución (`docker compose up`), presentación de defensa, evidencia de MLflow (capturas/export), demo.
- Tabla final comparando: Baseline, Lasso, AutoML, MLP, (FT-Transformer), k-NN sobre PCA vs sobre AE.

## 5. Convenciones de trabajo
- Python 3.10+; CPU (laptop sin GPU). Semilla 42 en todo.
- Métrica principal: RMSE sobre log1p(SalePrice); secundarias MAPE, MAE (USD), R².
- Nunca usar test para decisiones; test una sola vez al final por experimento.
- Toda decisión justificada con evidencia en markdown dentro del notebook.
- Código y textos en español; nombres de variables pueden quedar en inglés.
- Guardar figuras en `reports/figures/`, configuraciones en `config/`, modelos en `models/`.
- Declarar el uso de IA en el informe (integridad académica).

## 6. Material de apoyo ya existente fuera de esta carpeta
- Informe EC2 y guion publicados como documentos en Claude (copias en `docs/`).
- Diapositivas de defensa EC2 en Canva: https://canva.link/rexowo21bf3z73k
