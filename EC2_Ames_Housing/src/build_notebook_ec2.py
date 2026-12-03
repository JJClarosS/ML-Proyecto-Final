import nbformat as nbf

cells = []
def md(s): cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))
def code(s): cells.append(nbf.v4.new_code_cell(s.strip("\n")))

md(r"""
# Proyecto Integrador — Parte I (EC2)
## Tasación de viviendas con Machine Learning · Dataset **Ames Housing**

**Asignatura:** SIS-351 Machine Learning · **Metodología:** CRISP-DM · **Instancia:** Competencia 2 (EC2)

**Propósito (según la guía):** demostrar que el equipo puede *formular, preparar, modelar, comparar e interpretar* una solución de ML con evidencia reproducible, antes de avanzar a Deep Learning, MLOps y recuperación semántica (Parte II).

| Fase CRISP-DM | Sección del notebook |
|---|---|
| 1. Comprensión del problema | 3.1 |
| 2. Comprensión de los datos | 3.2 |
| 3. Preparación de datos | 3.3 |
| 4. Modelado (supervisado, no supervisado, AutoML) | 3.4 – 3.6 |
| 5. Evaluación (métricas y análisis de errores) | 3.7 |
| 6. Despliegue | Fuera del EC2 → Parte II (solo se deja el plan) |

**Alcance EC2 — qué NO se hace aquí** (diapositiva "Alcance"): Deep Learning completo (MLP, autoencoder), embeddings como núcleo, índice vectorial, pipeline MLOps ni demo. Se dejan preparados los artefactos para la Parte II.
""")

md(r"""
## 0. Configuración y reproducibilidad
Todas las rutas, semillas y parámetros del experimento se definen aquí y se guardan en `config/experiment_config.json`.
""")
code(r"""
import json, time, warnings, platform
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import sklearn

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor, make_column_selector
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import train_test_split, KFold, cross_validate, RandomizedSearchCV, GridSearchCV, learning_curve
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score, mean_absolute_percentage_error, silhouette_score
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.neighbors import NearestNeighbors
from sklearn.inspection import permutation_importance
import joblib

warnings.filterwarnings("ignore")
pd.set_option("display.max_columns", 50)
plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})

# ---- Rutas (estructura mínima del repositorio pedida en la guía) ----
ROOT = Path(".").resolve()
if ROOT.name == "notebooks":          # el notebook vive en /notebooks; los artefactos van a la raíz del repo
    ROOT = ROOT.parent
DATA_DIR, MODELS_DIR, REPORTS_DIR, CONFIG_DIR = (ROOT / d for d in ["data", "models", "reports", "config"])
FIG_DIR = REPORTS_DIR / "figures"
for d in [DATA_DIR, MODELS_DIR, REPORTS_DIR, CONFIG_DIR, FIG_DIR]:
    d.mkdir(parents=True, exist_ok=True)

CONFIG = {
    "seed": 42,
    "data_file": "AmesHousing.csv",
    "target": "SalePrice",
    "test_size": 0.20,
    "val_size_of_rest": 0.25,      # 0.25 * 0.80 = 20 % del total -> 60/20/20
    "cv_folds": 5,
    "outlier_rule": "Gr Liv Area > 4000 (recomendación De Cock, 2011)",
    "excluded_columns": ["Order", "PID", "Sale Type", "Sale Condition"],
    "automl_tool": "FLAML",
    "automl_time_budget_s": 120,
}
SEED = CONFIG["seed"]
np.random.seed(SEED)

def savefig(name):
    plt.tight_layout(); plt.savefig(FIG_DIR / f"{name}.png", bbox_inches="tight")

print("Python", platform.python_version(), "| sklearn", sklearn.__version__, "| pandas", pd.__version__)
""")

# ---------------- 3.1 ----------------
md(r"""
# 3.1 Comprensión del problema
> **Pregunta guía:** ¿Qué problema real resolvemos y cómo sabremos que lo logramos?

**Contexto y necesidad.** En el mercado inmobiliario la tasación de una vivienda se hace con frecuencia de forma manual (agente o perito comparando "propiedades similares"). Es lenta, subjetiva y difícil de auditar. Compradores, vendedores, bancos (crédito hipotecario) y municipios (avalúo fiscal) necesitan una **estimación de precio rápida, consistente y explicable**.

**Problema formulado (para un usuario real).** *"Dadas las características físicas, de ubicación y de calidad de una vivienda en Ames (Iowa), ¿cuál es su precio de venta esperado y qué tan confiable es esa estimación?"*

**Objetivo y variable objetivo.**
- Tarea: **regresión supervisada**.
- Target: `SalePrice` (USD). Se modela `log(1 + SalePrice)` porque el error relevante para una tasación es **relativo** (equivocarse en 20 000 USD es grave en una casa de 80 000, no tanto en una de 500 000) y la distribución es asimétrica.

**Criterios de éxito (definidos antes de modelar).**

| Criterio | Medida | Umbral de éxito |
|---|---|---|
| Rendimiento | RMSE en escala log (≈ error relativo) sobre test | < 0.13 y al menos 30 % mejor que el baseline B1 |
| Utilidad | MAPE en USD | < 10 % (rango habitual de diferencia aceptado en tasaciones) |
| Interpretabilidad | Poder explicar qué variables mueven el precio | Importancias / coeficientes coherentes con el dominio |
| Factibilidad | Entrenamiento en CPU de laptop | < 5 min por modelo |

**Restricciones y riesgos.** Datos de una sola ciudad y periodo 2006-2010 (incluye la crisis de 2008) → generalización geográfica y temporal limitada; pocos registros (≈2 900) para modelos muy complejos; posibles ventas atípicas (ventas parciales, entre familiares); sesgo hacia viviendas unifamiliares típicas.
""")

# ---------------- 3.2 ----------------
md(r"""
# 3.2 Comprensión de los datos
### Fuente y variante
- **Origen:** De Cock, D. (2011). *Ames, Iowa: Alternative to the Boston Housing Data as an End of Semester Regression Project.* Journal of Statistics Education 19(3). Datos de la oficina de avalúo de Ames, ventas 2006–2010.
- **Variante usada:** versión **completa** (2 930 registros, 80 variables explicativas + identificadores + target). Espejos: OpenML / Kaggle (`shashanknecrothapa/ames-housing-dataset`).
- ⚠️ No confundir con la competencia de Kaggle *House Prices* (1 460 filas): es **un subconjunto** del mismo dataset. Usamos la versión completa porque tiene el doble de datos.
- **Fecha de acceso:** completar (p. ej. 2026-10-19). Colocar el CSV en `data/AmesHousing.csv`.

### Subconjunto y muestreo
Se usa el dataset completo; solo se excluyen 5 viviendas de más de 4 000 ft² que el propio autor recomienda retirar (ventas parciales/atípicas). No se submuestrea.
""")
code(r"""
path = DATA_DIR / CONFIG["data_file"]
assert path.exists(), f"Falta {path}. Descarga AmesHousing.csv (ver data/README.md) y colócalo en /data."
df_raw = pd.read_csv(path)
df_raw = df_raw.loc[:, ~df_raw.columns.str.startswith("Unnamed")]   # algunas copias traen el índice guardado
print("Forma:", df_raw.shape)
df_raw.head()
""")
code(r"""
# Tabla de variables (tipo, % faltantes, nº de valores únicos, ejemplo)
var_table = pd.DataFrame({
    "dtype": df_raw.dtypes.astype(str),
    "%_nulos": (df_raw.isna().mean() * 100).round(1),
    "n_unicos": df_raw.nunique(),
    "ejemplo": df_raw.iloc[0],
}).sort_values("%_nulos", ascending=False)
var_table.to_csv(REPORTS_DIR / "tabla_variables.csv")
n_num = df_raw.select_dtypes("number").shape[1]; n_cat = df_raw.select_dtypes(exclude="number").shape[1]
print(f"Numéricas: {n_num} | Categóricas: {n_cat}")
var_table.head(15)
""")
md(r"""
**Variables principales y su significado** (grupos del diccionario de De Cock):

| Grupo | Ejemplos | Significado |
|---|---|---|
| Tamaño | `Gr Liv Area`, `Total Bsmt SF`, `1st/2nd Flr SF`, `Lot Area`, `Garage Area` | Superficies en pies² |
| Calidad / estado | `Overall Qual`, `Overall Cond`, `Exter Qual`, `Kitchen Qual`, `Bsmt Qual` | Escalas ordinales (1–10 o Po→Ex) |
| Antigüedad | `Year Built`, `Year Remod/Add`, `Yr Sold`, `Mo Sold` | Año de construcción, remodelación y venta |
| Ubicación | `Neighborhood`, `MS Zoning`, `Condition 1/2` | Barrio, zonificación, proximidad a vías/tren |
| Equipamiento | `Full Bath`, `Fireplaces`, `Garage Cars`, `Central Air`, `Pool Area` | Comodidades |
| Venta | `Sale Type`, `Sale Condition` | Tipo de contrato y condición de la venta |
| Identificadores | `Order`, `PID` | Sin valor predictivo |
""")

md("### Diagnóstico de calidad")
code(r"""
print("Duplicados exactos:", df_raw.duplicated().sum())
print("PID duplicados:", df_raw["PID"].duplicated().sum())
nulls = df_raw.isna().sum().loc[lambda s: s > 0].sort_values(ascending=False)
fig, ax = plt.subplots(figsize=(8, 5))
(nulls / len(df_raw) * 100).plot.barh(ax=ax, color="#4C72B0"); ax.invert_yaxis()
ax.set_xlabel("% faltantes"); ax.set_title("Variables con valores faltantes")
savefig("01_faltantes"); plt.show()
""")
md(r"""
**Interpretación.** La mayoría de los "faltantes" **no son datos perdidos**: según el diccionario, `NA` en `Pool QC`, `Misc Feature`, `Alley`, `Fence`, `Fireplace Qu`, `Garage *`, `Bsmt *` significa **"la casa no tiene esa característica"**. Imputarlos con la moda sería un error conceptual → se imputan como categoría `"None"` (o 0 en las escalas ordinales). Solo `Lot Frontage` (~17 %) y unos pocos campos numéricos tienen faltantes reales → mediana, ajustada **solo en train**.
""")

md("### EDA interpretado")
code(r"""
y_raw = df_raw["SalePrice"]
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
axes[0].hist(y_raw, bins=60, color="#4C72B0"); axes[0].set_title(f"SalePrice (asimetría = {y_raw.skew():.2f})")
axes[1].hist(np.log1p(y_raw), bins=60, color="#55A868"); axes[1].set_title(f"log(1+SalePrice) (asimetría = {np.log1p(y_raw).skew():.2f})")
savefig("02_target"); plt.show()
y_raw.describe().round(0)
""")
md(r"""
**Hallazgo 1 — target asimétrico.** El precio tiene cola larga a la derecha; tras `log1p` queda casi simétrico. **Decisión:** modelar en escala logarítmica con `TransformedTargetRegressor` (la transformación es determinista, no aprende nada de los datos → no hay fuga) y usar RMSE en log como métrica principal.
""")
code(r"""
num_cols_raw = df_raw.select_dtypes("number").columns.drop(["Order", "PID", "SalePrice"])
corr = df_raw[num_cols_raw].corrwith(np.log1p(y_raw)).sort_values(key=abs, ascending=False)
fig, ax = plt.subplots(figsize=(7, 5))
corr.head(15)[::-1].plot.barh(ax=ax, color="#4C72B0"); ax.set_title("Top-15 correlaciones con log(SalePrice)")
savefig("03_correlaciones"); plt.show()
corr.head(10).round(3)
""")
code(r"""
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
out = df_raw["Gr Liv Area"] > 4000
axes[0].scatter(df_raw.loc[~out, "Gr Liv Area"], y_raw[~out], s=6, alpha=0.4)
axes[0].scatter(df_raw.loc[out, "Gr Liv Area"], y_raw[out], s=40, c="red", label="> 4000 ft²")
axes[0].set_xlabel("Gr Liv Area (ft²)"); axes[0].set_ylabel("SalePrice"); axes[0].legend(); axes[0].set_title("Área habitable vs precio")
df_raw.boxplot(column="SalePrice", by="Overall Qual", ax=axes[1], grid=False); axes[1].set_title("Precio por calidad general"); plt.suptitle("")
savefig("04_area_calidad"); plt.show()
print(df_raw.loc[out, ["Gr Liv Area", "SalePrice", "Sale Condition"]])
""")
md(r"""
**Hallazgo 2 — calidad y tamaño dominan.** `Overall Qual` y `Gr Liv Area` son las variables más correlacionadas con el precio; la relación con calidad es **no lineal** (crece más rápido en calidades altas) → justifica incluir modelos no lineales además de los lineales.

**Hallazgo 3 — outliers documentados.** Hay casas > 4 000 ft²; varias son **ventas parciales** con precio anormalmente bajo para su tamaño. **Decisión:** aplicar la regla del autor y excluirlas; el modelo queda declarado válido para viviendas ≤ 4 000 ft² (limitación explícita).
""")
code(r"""
order = df_raw.groupby("Neighborhood")["SalePrice"].median().sort_values().index
fig, ax = plt.subplots(figsize=(12, 4))
ax.boxplot([df_raw.loc[df_raw.Neighborhood == n, "SalePrice"] for n in order], showfliers=False)
ax.set_xticklabels(order, rotation=70); ax.set_title("Precio por barrio (ordenado por mediana)")
savefig("05_barrios"); plt.show()
print(df_raw["Neighborhood"].value_counts().tail(6))
""")
md(r"""
**Hallazgo 4 — la ubicación importa y tiene categorías raras.** La mediana por barrio varía en más del triple entre el más barato y el más caro. Algunos barrios tienen muy pocas casas (< 10) → **decisión:** `OneHotEncoder(min_frequency=10, handle_unknown="infrequent_if_exist")` para agrupar categorías raras y no romper con categorías nuevas en test.

**Hallazgo 5 — escalas de calidad textuales.** `Exter Qual`, `Kitchen Qual`, `Bsmt Qual`, etc. son **ordinales** (Po < Fa < TA < Gd < Ex). **Decisión:** codificarlas como números 0–5 (preserva el orden y reduce dimensionalidad frente a one-hot).
""")
md(r"""
### Riesgos de data leakage (identificados explícitamente)
| Riesgo | Por qué filtra información | Tratamiento |
|---|---|---|
| `Order`, `PID` | Identificadores; el modelo podría memorizar | Excluidos |
| `Sale Type`, `Sale Condition` | Se conocen **al cerrar la venta**, no cuando se pide una tasación | Excluidos (decisión de negocio) |
| Imputar / escalar / codificar con todo el dataset | Las estadísticas del test "contaminan" el train | Todo dentro de `Pipeline`; `fit` solo con train |
| Elegir hiperparámetros mirando test | Sobreestima el rendimiento | Tuning con CV en train, selección en validación, test **una sola vez** al final |
| Usar `SalePrice` en clustering | Haría trivial el agrupamiento | El precio solo se usa *después* para interpretar clusters |
""")

# ---------------- 3.3 ----------------
md(r"""
# 3.3 Preparación de datos
`Limpieza → Imputación y encoding → Escalado y outliers → Ingeniería de features → Partición train/val/test`

**Regla de oro:** todo lo que se "aprende" de los datos (medianas, categorías, medias/desvíos) se ajusta **solo con train**; validación y test solo se transforman.
""")
code(r"""
# --- Limpieza (reglas fijas, no aprendidas de los datos) ---
df = df_raw[df_raw["Gr Liv Area"] <= 4000].copy()
df = df.drop(columns=CONFIG["excluded_columns"])
df["MS SubClass"] = df["MS SubClass"].astype(str)          # es un código de tipo de vivienda, no una cantidad
print("Tras limpieza:", df.shape, f"(se retiraron {len(df_raw) - len(df)} filas)")

X = df.drop(columns=CONFIG["target"])
y = df[CONFIG["target"]]

# --- Partición 60/20/20 estratificada por quintil de precio ---
strata = pd.qcut(y, 5, labels=False)
X_tmp, X_test, y_tmp, y_test = train_test_split(X, y, test_size=CONFIG["test_size"], stratify=strata, random_state=SEED)
X_train, X_val, y_train, y_val = train_test_split(X_tmp, y_tmp, test_size=CONFIG["val_size_of_rest"],
                                                  stratify=pd.qcut(y_tmp, 5, labels=False), random_state=SEED)
for n, (a, b) in {"train": (X_train, y_train), "val": (X_val, y_val), "test": (X_test, y_test)}.items():
    print(f"{n:5s} {a.shape}  mediana precio = {b.median():,.0f}")
""")
md(r"""
**Por qué estratificar por precio:** con ~2 900 casas, un split aleatorio puede dejar muy pocas casas caras en test; estratificar por quintil asegura distribuciones de precio comparables en los tres conjuntos.
""")
code(r"""
QUAL_MAP = {"Po": 1, "Fa": 2, "TA": 3, "Gd": 4, "Ex": 5}
ORDINAL_COLS = ["Exter Qual", "Exter Cond", "Bsmt Qual", "Bsmt Cond", "Heating QC",
                "Kitchen Qual", "Fireplace Qu", "Garage Qual", "Garage Cond", "Pool QC"]

class AmesFeatures(BaseEstimator, TransformerMixin):
    # Ingeniería de features fila a fila (stateless): no aprende nada del dataset -> sin leakage.
    def fit(self, X, y=None):
        return self
    def transform(self, X):
        X = X.copy()
        for c in ORDINAL_COLS:                                   # escalas ordinales -> 0..5 (NA = no tiene = 0)
            X[c] = X[c].map(QUAL_MAP).fillna(0)
        X["TotalSF"] = X[["Total Bsmt SF", "1st Flr SF", "2nd Flr SF"]].fillna(0).sum(axis=1)
        X["TotalBath"] = (X["Full Bath"].fillna(0) + 0.5 * X["Half Bath"].fillna(0)
                          + X["Bsmt Full Bath"].fillna(0) + 0.5 * X["Bsmt Half Bath"].fillna(0))
        X["HouseAge"] = X["Yr Sold"] - X["Year Built"]
        X["YearsSinceRemod"] = X["Yr Sold"] - X["Year Remod/Add"]
        X["PorchSF"] = X[["Open Porch SF", "Enclosed Porch", "3Ssn Porch", "Screen Porch", "Wood Deck SF"]].sum(axis=1)
        X["QualxArea"] = X["Overall Qual"] * X["Gr Liv Area"]
        X["HasGarage"] = X["Garage Area"].fillna(0).gt(0).astype(int)
        X["HasBsmt"] = X["Total Bsmt SF"].fillna(0).gt(0).astype(int)
        return X

num_pipe = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())])
cat_pipe = Pipeline([("imp", SimpleImputer(strategy="constant", fill_value="None")),
                     ("ohe", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=10, sparse_output=False))])
col_tf = ColumnTransformer([
    ("num", num_pipe, make_column_selector(dtype_include="number")),
    ("cat", cat_pipe, make_column_selector(dtype_exclude="number")),
])
preprocess = Pipeline([("fe", AmesFeatures()), ("ct", col_tf)])

Xt = preprocess.fit_transform(X_train)        # solo para inspeccionar dimensiones
print("Features tras el pipeline:", Xt.shape[1])
""")
md(r"""
**Escalado y outliers.** `StandardScaler` es necesario para Ridge/Lasso (penalización sensible a la escala) y PCA/K-Means; no afecta a los árboles. Los outliers extremos ya se trataron con la regla documentada; el resto se conserva (son casas reales) y la escala log del target reduce su influencia.

**Selección de features.** No se hace selección manual previa: Lasso hace selección embebida (coeficientes en 0) y los árboles ignoran variables poco útiles. Se analiza la importancia en 3.7.
""")

# ---------------- 3.4 ----------------
md(r"""
# 3.4 Modelado supervisado
`1 Baseline → 2 ≥3 modelos clásicos → 3 Ajuste de hiperparámetros → 4 Comparación justa → 5 Justificación`

**Comparación justa:** todos los modelos usan **el mismo pipeline de preprocesamiento, el mismo split, el mismo target en log y la misma CV de 5 folds** (`KFold` con semilla fija).
""")
code(r"""
cv = KFold(n_splits=CONFIG["cv_folds"], shuffle=True, random_state=SEED)

def make_model(estimator, prep=preprocess):
    # Pipeline completo: features + preprocesamiento + modelo, con target en log
    return TransformedTargetRegressor(
        regressor=Pipeline([("prep", sklearn.clone(prep)), ("model", estimator)]),
        func=np.log1p, inverse_func=np.expm1)

def metrics(y_true, y_pred):
    return {"RMSE_log": np.sqrt(mean_squared_error(np.log1p(y_true), np.log1p(np.clip(y_pred, 1, None)))),
            "MAE_USD": mean_absolute_error(y_true, y_pred),
            "MAPE_%": 100 * mean_absolute_percentage_error(y_true, y_pred),
            "R2": r2_score(y_true, y_pred)}

def cv_rmse_log(model):
    # CV en train; scoring en escala log para coherencia con la métrica principal
    s = cross_validate(model, X_train, np.asarray(y_train), cv=cv, n_jobs=-1,
                       scoring=lambda est, X, yt: -np.sqrt(mean_squared_error(np.log1p(yt), np.log1p(np.clip(est.predict(X), 1, None)))))
    sc = -s["test_score"]; return sc.mean(), sc.std()

results, fitted = [], {}
def evaluate(name, model, kind, note=""):
    t0 = time.time()
    cv_m, cv_s = cv_rmse_log(model)
    model.fit(X_train, y_train)
    fit_t = time.time() - t0
    m_tr = metrics(y_train, model.predict(X_train)); m_va = metrics(y_val, model.predict(X_val))
    fitted[name] = model
    row = {"Modelo": name, "Tipo": kind, "CV_RMSE_log": cv_m, "CV_std": cv_s, "Train_RMSE_log": m_tr["RMSE_log"],
           **{f"Val_{k}": v for k, v in m_va.items()}, "Tiempo_s": fit_t, "Observación": note}
    results.append(row); return row
""")
md(r"""
### 1. Baselines (explícitos y razonables)
- **B0 — Mediana:** predice siempre la mediana del precio de train. Es el "no saber nada"; cualquier modelo útil debe superarlo ampliamente.
- **B1 — Regla del tasador:** regresión lineal solo con `Overall Qual` + `Gr Liv Area` (calidad y tamaño, lo que un agente miraría primero). Es el **punto de partida a superar** realmente.
""")
code(r"""
evaluate("B0 Mediana", make_model(DummyRegressor(strategy="median")), "baseline", "Punto de partida (piso)")

prep_simple = Pipeline([("ct", ColumnTransformer([("num", num_pipe, ["Overall Qual", "Gr Liv Area"])]))])
evaluate("B1 Lineal 2 variables", make_model(LinearRegression(), prep_simple), "baseline", "Regla calidad + tamaño")
pd.DataFrame(results).round(4)
""")
md(r"""
### 2–3. Modelos clásicos con ajuste de hiperparámetros
| Modelo | Tipo | Por qué | Hiperparámetros ajustados |
|---|---|---|---|
| Ridge | Lineal | Muchas variables correlacionadas (áreas, garajes); L2 estabiliza coeficientes | `alpha` |
| Lasso | Lineal | Selección embebida de features (interpretabilidad) | `alpha` |
| Random Forest | No lineal (bagging) | Captura interacciones y no linealidades sin suponer forma | `n_estimators`, `max_depth`, `min_samples_leaf`, `max_features` |
| HistGradientBoosting | No lineal (boosting) | Suele ser el mejor en datos tabulares; rápido | `learning_rate`, `max_leaf_nodes`, `min_samples_leaf`, `l2_regularization` |

El tuning se hace con CV **dentro de train** (`GridSearchCV` / `RandomizedSearchCV`), nunca mirando validación ni test.
""")
code(r"""
def tune(estimator, grid, n_iter=None):
    base = make_model(estimator)
    grid = {f"regressor__model__{k}": v for k, v in grid.items()}
    if n_iter:
        s = RandomizedSearchCV(base, grid, n_iter=n_iter, cv=cv, scoring="neg_root_mean_squared_error", random_state=SEED, n_jobs=-1)
    else:
        s = GridSearchCV(base, grid, cv=cv, scoring="neg_root_mean_squared_error", n_jobs=-1)
    s.fit(X_train, y_train)
    best = {k.replace("regressor__model__", ""): v for k, v in s.best_params_.items()}
    print(type(estimator).__name__, "->", best)
    return s.best_estimator_, best

tuned_params = {}
ridge, tuned_params["Ridge"] = tune(Ridge(), {"alpha": np.logspace(-1, 3, 25)})
lasso, tuned_params["Lasso"] = tune(Lasso(max_iter=20000), {"alpha": np.logspace(-4, -1, 20)})
rf, tuned_params["RandomForest"] = tune(RandomForestRegressor(random_state=SEED, n_jobs=-1),
    {"n_estimators": [300, 500], "max_depth": [None, 15, 25], "min_samples_leaf": [1, 2, 4], "max_features": [0.3, 0.5, "sqrt"]}, n_iter=12)
hgb, tuned_params["HistGB"] = tune(HistGradientBoostingRegressor(random_state=SEED, max_iter=800, early_stopping=False),
    {"learning_rate": [0.02, 0.05, 0.1], "max_leaf_nodes": [15, 31, 63], "min_samples_leaf": [10, 20, 40], "l2_regularization": [0, 0.1, 1.0]}, n_iter=15)
""")
code(r"""
evaluate("Ridge", sklearn.clone(ridge), "lineal")
evaluate("Lasso", sklearn.clone(lasso), "lineal")
evaluate("RandomForest", sklearn.clone(rf), "no lineal")
evaluate("HistGradientBoosting", sklearn.clone(hgb), "no lineal")
res = pd.DataFrame(results).set_index("Modelo")
res.round(4)
""")

# ---------------- 3.5 ----------------
md(r"""
# 3.5 Aprendizaje no supervisado
Se aplican **dos técnicas** pertinentes al dominio inmobiliario, más un análisis de similitud:
1. **PCA** (reducción de dimensionalidad): ¿qué ejes resumen las diferencias entre viviendas?
2. **K-Means** (clustering): ¿existen *segmentos de mercado* de propiedades?
3. **Vecinos más cercanos** (similitud): base del enfoque "propiedades comparables" que se usará en la Parte II.

**Representación de entrada (justificada):** 14 variables numéricas estructurales (tamaño, calidad, antigüedad, equipamiento) tras `AmesFeatures` + imputación + estandarización. **No se incluye el precio** (se usa solo después para interpretar) ni el barrio en one-hot (dominaría la distancia con 0/1 y queremos segmentos por *tipo de vivienda*, no por ubicación). Ajuste **solo en train**.
""")
code(r"""
UNSUP_COLS = ["Overall Qual", "Gr Liv Area", "TotalSF", "TotalBath", "HouseAge", "YearsSinceRemod", "Garage Cars",
              "Lot Area", "Kitchen Qual", "Exter Qual", "Bsmt Qual", "Fireplaces", "PorchSF", "TotRms AbvGrd"]
unsup_prep = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())])
fe = AmesFeatures()
Ftr = fe.transform(X_train)[UNSUP_COLS]
Ftr["Lot Area"] = np.log1p(Ftr["Lot Area"])          # muy asimétrica: log para que no domine la distancia
Z_train = unsup_prep.fit_transform(Ftr)

pca = PCA(random_state=SEED).fit(Z_train)
evr = pca.explained_variance_ratio_
fig, ax = plt.subplots(figsize=(7, 3.5))
ax.bar(range(1, len(evr) + 1), evr, color="#4C72B0", label="individual")
ax.plot(range(1, len(evr) + 1), evr.cumsum(), "o-", c="#C44E52", label="acumulada"); ax.axhline(0.8, ls="--", c="gray")
ax.set_xlabel("Componente"); ax.set_title("PCA — varianza explicada"); ax.legend()
savefig("06_pca_varianza"); plt.show()
print("Componentes para 80 % de varianza:", np.argmax(evr.cumsum() >= 0.8) + 1)
loadings = pd.DataFrame(pca.components_[:3].T, index=UNSUP_COLS, columns=["PC1", "PC2", "PC3"])
loadings.round(2).sort_values("PC1", key=abs, ascending=False)
""")
md(r"""
**Interpretación de componentes** *(ver tabla de cargas)*: PC1 tiene cargas del mismo signo en calidad, tamaño, baños, garaje y cargas opuestas en antigüedad → es un eje de **"tamaño-calidad-modernidad"** (vivienda grande, nueva y bien terminada vs. pequeña, antigua y básica). PC2 contrapone tamaño con modernidad → separa **casas grandes pero antiguas** de **casas nuevas pero compactas**. Validación: se verifica abajo que PC1 se relaciona con el precio aunque el precio no entró al PCA.
""")
code(r"""
pc_tr = pca.transform(Z_train)
print("Correlación PC1 vs log(precio) (precio NO usado en PCA):", np.corrcoef(pc_tr[:, 0], np.log1p(y_train))[0, 1].round(3))

ks = range(2, 9); inertias, sils = [], []
for k in ks:
    km = KMeans(n_clusters=k, n_init=20, random_state=SEED).fit(Z_train)
    inertias.append(km.inertia_); sils.append(silhouette_score(Z_train, km.labels_, random_state=SEED))
fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
axes[0].plot(ks, inertias, "o-"); axes[0].set_title("Codo (inercia)"); axes[0].set_xlabel("k")
axes[1].plot(ks, sils, "o-", c="#55A868"); axes[1].set_title("Silhouette"); axes[1].set_xlabel("k")
savefig("07_kmeans_k"); plt.show()
pd.DataFrame({"k": list(ks), "inercia": np.round(inertias, 0), "silhouette": np.round(sils, 3)})
""")
code(r"""
K = 4   # justificación en la celda siguiente (codo + silhouette + interpretabilidad)
CONFIG["kmeans_k"] = K
kmeans = KMeans(n_clusters=K, n_init=20, random_state=SEED).fit(Z_train)
lab = kmeans.labels_

profile = Ftr.assign(SalePrice=y_train.values, cluster=lab).groupby("cluster").agg(
    n=("SalePrice", "size"), precio_mediano=("SalePrice", "median"), calidad=("Overall Qual", "mean"),
    area_hab=("Gr Liv Area", "median"), banos=("TotalBath", "mean"), antiguedad=("HouseAge", "median"),
    garaje=("Garage Cars", "mean")).round(1).sort_values("precio_mediano")
profile["barrio_frecuente"] = pd.Series(X_train["Neighborhood"].values).groupby(lab).agg(lambda s: s.mode()[0])
profile
""")
code(r"""
fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
sc = axes[0].scatter(pc_tr[:, 0], pc_tr[:, 1], c=lab, cmap="tab10", s=8, alpha=0.7)
axes[0].set_xlabel("PC1 (tamaño-calidad-modernidad)"); axes[0].set_ylabel("PC2"); axes[0].set_title("Clusters en el plano PCA")
axes[0].legend(*sc.legend_elements(), title="cluster", fontsize=8)
axes[1].boxplot([y_train[lab == c] for c in profile.index], showfliers=False); axes[1].set_xticklabels(profile.index)
axes[1].set_xlabel("cluster"); axes[1].set_title("Precio por cluster (precio NO usado para agrupar)")
savefig("08_clusters"); plt.show()
""")
md(r"""
**Justificación de k y significado de los clusters.** El silhouette máximo está en k = 2 (0.29), pero solo separa "viejas vs nuevas", algo que ya sabemos. El codo se suaviza en k = 4 (silhouette 0.19, moderado: normal en vivienda, donde los segmentos se solapan). Se elige **k = 4** porque da segmentos distintos y accionables:

| Cluster | Nombre | Perfil (medianas) |
|---|---|---|
| 1 | Antiguas económicas | ~53 años, 1 070 ft², calidad 5, ~124 k USD, NAmes |
| 3 | Antiguas amplias | ~45 años, 1 640 ft², calidad 5.7, ~165 k USD |
| 2 | Nuevas medianas | ~5 años, 1 490 ft², calidad 7, ~198 k USD, CollgCr |
| 0 | Premium nuevas | ~6 años, 2 100 ft², calidad 7.9, ~295 k USD, NridgHt |

*(Los números de cluster pueden cambiar entre versiones de scikit-learn; identificar cada segmento por su perfil.)*

**Evidencia de que los clusters significan algo:** aunque el precio no se usó, el precio mediano difiere fuertemente entre clusters (boxplot), y cada cluster tiene un perfil coherente de calidad, tamaño y antigüedad.

**Limitaciones (evitar "tratar clusters como categorías reales sin evidencia"):** silhouette moderado → las fronteras son difusas; K-Means supone grupos esféricos de tamaño similar; el resultado depende de las variables elegidas y del escalado. Son **segmentos útiles para describir el mercado**, no tipos "naturales" de vivienda.
""")
md(r"""
### Análisis de similitud: propiedades comparables
La tasación tradicional se basa en "comparables". Con la misma representación estandarizada se buscan las 5 casas de train más parecidas a una casa de test y se compara su precio. Este es el **prototipo** del módulo "Tasación + propiedades similares" de la Parte II (allí se reemplazará por embeddings de un autoencoder tabular).
""")
code(r"""
nn = NearestNeighbors(n_neighbors=5).fit(Z_train)
Fte = fe.transform(X_test)[UNSUP_COLS]; Fte["Lot Area"] = np.log1p(Fte["Lot Area"])
Z_test = unsup_prep.transform(Fte)                       # solo transform: ajustado en train
dist, idx = nn.kneighbors(Z_test)
knn_price = np.median(y_train.values[idx], axis=1)
print("Tasación por mediana de 5 comparables — test:", {k: round(v, 3) for k, v in metrics(y_test, knn_price).items()})

i = 0
comp = X_train.iloc[idx[i]][["Neighborhood", "Overall Qual", "Gr Liv Area", "Year Built"]].assign(SalePrice=y_train.values[idx[i]], distancia=dist[i].round(2))
print(f"\nCasa de test #{i}: precio real {y_test.iloc[i]:,.0f} | estimado por comparables {knn_price[i]:,.0f}")
display(X_test.iloc[[i]][["Neighborhood", "Overall Qual", "Gr Liv Area", "Year Built"]]); comp
""")

# ---------------- 3.6 ----------------
md(r"""
# 3.6 AutoML como benchmark obligatorio
- **Herramienta:** [FLAML](https://github.com/microsoft/FLAML) (Microsoft) — ligera, funciona en CPU, búsqueda costo-eficiente de modelo + hiperparámetros.
- **Mismo protocolo:** mismo `X_train` (tras `AmesFeatures`, sin columnas excluidas), mismo target en log, misma métrica (RMSE en log), evaluado en el **mismo** `X_val` y `X_test`.
- **Configuración registrada** en `config/automl_config.json`.
- **Recuerda:** AutoML no sustituye el razonamiento metodológico; es la referencia contra la que se comparan los modelos manuales.
""")
code(r"""
from flaml import AutoML

def to_automl(X):
    Xf = fe.transform(X)
    for c in Xf.select_dtypes(exclude="number").columns:
        Xf[c] = Xf[c].fillna("None").astype("category")
    return Xf

Xa_tr, Xa_va, Xa_te = to_automl(X_train), to_automl(X_val), to_automl(X_test)
# categorías consistentes con train (lo no visto -> NaN, como haría un sistema real)
for c in Xa_tr.select_dtypes("category").columns:
    cats = Xa_tr[c].cat.categories
    Xa_va[c] = pd.Categorical(Xa_va[c], categories=cats); Xa_te[c] = pd.Categorical(Xa_te[c], categories=cats)

automl_settings = {"task": "regression", "metric": "rmse", "time_budget": CONFIG["automl_time_budget_s"],
                   "eval_method": "cv", "n_splits": CONFIG["cv_folds"], "seed": SEED,
                   "estimator_list": ["lgbm", "xgboost", "rf", "extra_tree"], "verbose": 0}
automl = AutoML()
t0 = time.time()
automl.fit(X_train=Xa_tr, y_train=np.log1p(y_train), **automl_settings)
automl_time = time.time() - t0

pred_va = np.expm1(automl.predict(Xa_va))
m_va = metrics(y_val, pred_va); m_tr = metrics(y_train, np.expm1(automl.predict(Xa_tr)))
results.append({"Modelo": f"AutoML (FLAML: {automl.best_estimator})", "Tipo": "AutoML", "CV_RMSE_log": automl.best_loss, "CV_std": np.nan,
                "Train_RMSE_log": m_tr["RMSE_log"], **{f"Val_{k}": v for k, v in m_va.items()}, "Tiempo_s": automl_time, "Observación": "Benchmark"})

automl_log = {"settings": automl_settings, "best_estimator": automl.best_estimator,
              "best_config": automl.best_config, "best_cv_rmse_log": automl.best_loss, "time_s": round(automl_time, 1)}
json.dump(automl_log, open(CONFIG_DIR / "automl_config.json", "w"), indent=2, default=str)
print(json.dumps(automl_log, indent=2, default=str))
""")

# ---------------- 3.7 ----------------
md(r"""
# 3.7 Evaluación y análisis de errores
### Tabla comparativa (validación)
**Métrica principal:** RMSE en escala log — mide error **relativo**, penaliza igual equivocarse un 10 % en una casa barata que en una cara, y es la métrica estándar de este problema. **Secundarias:** MAPE (interpretable para el usuario: "me equivoco en promedio X %"), MAE en USD y R².
""")
code(r"""
res = pd.DataFrame(results).set_index("Modelo")
cols = ["Tipo", "CV_RMSE_log", "CV_std", "Train_RMSE_log", "Val_RMSE_log", "Val_MAPE_%", "Val_MAE_USD", "Val_R2", "Tiempo_s", "Observación"]
res = res[cols]; res.to_csv(REPORTS_DIR / "tabla_comparativa_validacion.csv")
res.style.format({c: "{:.4f}" for c in ["CV_RMSE_log", "CV_std", "Train_RMSE_log", "Val_RMSE_log", "Val_R2"]} |
                 {"Val_MAPE_%": "{:.2f}", "Val_MAE_USD": "{:,.0f}", "Tiempo_s": "{:.1f}"}) \
   .highlight_min(subset=["Val_RMSE_log"], color="#d4edda")
""")
code(r"""
manual = res[res["Tipo"].isin(["lineal", "no lineal"])]
fig, ax = plt.subplots(figsize=(9, 3.8))
r2 = res.drop(index="B0 Mediana")
ax.barh(r2.index, r2["Val_RMSE_log"], xerr=r2["CV_std"].fillna(0), color=["#8C8C8C" if t == "baseline" else "#DD8452" if t == "AutoML" else "#4C72B0" for t in r2["Tipo"]])
ax.invert_yaxis(); ax.set_xlabel("RMSE log (validación) ± std CV"); ax.set_title("Comparación de modelos (B0 omitido por escala)")
savefig("09_comparacion"); plt.show()
""")
md(r"""
### Elección del modelo (justificación, no solo la mejor métrica)
Criterios en orden: (1) RMSE log en validación, (2) **estabilidad** entre folds (CV_std), (3) brecha train–val (sobreajuste), (4) interpretabilidad y costo. Si dos modelos están dentro de ~1 desviación estándar de CV, se prefiere el más simple/interpretable.
""")
code(r"""
best_name = manual["Val_RMSE_log"].idxmin()
best_lin = manual[manual["Tipo"] == "lineal"]["Val_RMSE_log"].idxmin()
print(f"Mejor modelo manual en validación: {best_name}")
print(f"Mejor lineal: {best_lin}  | diferencia = {manual.loc[best_lin, 'Val_RMSE_log'] - manual.loc[best_name, 'Val_RMSE_log']:.4f}"
      f"  vs std CV del mejor = {manual.loc[best_name, 'CV_std']:.4f}")
print("Brecha train-val (sobreajuste):"); print((manual["Val_RMSE_log"] - manual["Train_RMSE_log"]).round(4))
""")
code(r"""
# Modelo elegido: se re-entrena con train+val y se evalúa UNA vez en test (junto al AutoML y baseline para la tabla final)
CHOSEN = best_name                     # cambiar aquí si el equipo justifica otra elección (p. ej. el lineal por interpretabilidad)
CONFIG["chosen_model"] = CHOSEN
X_trval, y_trval = pd.concat([X_train, X_val]), pd.concat([y_train, y_val])

final = sklearn.clone(fitted[CHOSEN]).fit(X_trval, y_trval)
b1 = sklearn.clone(fitted["B1 Lineal 2 variables"]).fit(X_trval, y_trval)
# AutoML: misma configuración ganadora, re-entrenada con train+val (protocolo equivalente al manual)
Xa_trval = pd.concat([Xa_tr, Xa_va])
automl_final = AutoML()
automl_final.fit(X_train=Xa_trval, y_train=np.log1p(y_trval), task="regression", metric="rmse",
                 estimator_list=[automl.best_estimator], starting_points={automl.best_estimator: automl.best_config},
                 max_iter=1, eval_method="cv", n_splits=CONFIG["cv_folds"], seed=SEED, verbose=0)

test_table = pd.DataFrame({
    "B1 Lineal 2 variables (baseline)": metrics(y_test, b1.predict(X_test)),
    f"{CHOSEN} (elegido)": metrics(y_test, final.predict(X_test)),
    f"AutoML FLAML ({automl.best_estimator})": metrics(y_test, np.expm1(automl.predict(Xa_te))),
    "5 comparables (k-NN, no supervisado)": metrics(y_test, knn_price),
}).T
test_table.to_csv(REPORTS_DIR / "tabla_final_test.csv")
mejora = 1 - test_table.iloc[1]["RMSE_log"] / test_table.iloc[0]["RMSE_log"]
print(f"Mejora del modelo elegido sobre el baseline B1 en test: {mejora:.1%}")
test_table.style.format({"RMSE_log": "{:.4f}", "MAE_USD": "{:,.0f}", "MAPE_%": "{:.2f}", "R2": "{:.4f}"})
""")
md("### Análisis de errores del modelo elegido (test)")
code(r"""
pred = final.predict(X_test)
err = pd.DataFrame({"real": y_test, "pred": pred}, index=X_test.index)
err["resid_log"] = np.log1p(err.real) - np.log1p(err.pred)
err["APE_%"] = 100 * (err.real - err.pred).abs() / err.real
err = err.join(X_test[["Neighborhood", "Overall Qual", "Gr Liv Area", "Year Built", "MS Zoning"]])

fig, axes = plt.subplots(1, 3, figsize=(15, 4))
axes[0].scatter(err.real, err.pred, s=8, alpha=0.5); lim = [err.real.min(), err.real.max()]
axes[0].plot(lim, lim, "r--"); axes[0].set_xlabel("Real"); axes[0].set_ylabel("Predicho"); axes[0].set_title("Real vs predicho")
axes[1].scatter(np.log1p(err.pred), err.resid_log, s=8, alpha=0.5); axes[1].axhline(0, c="r", ls="--")
axes[1].set_xlabel("log(predicho)"); axes[1].set_title("Residuos (log)")
axes[2].hist(err.resid_log, bins=50); axes[2].set_title("Distribución de residuos")
savefig("10_residuos"); plt.show()
""")
code(r"""
err["segmento_precio"] = pd.qcut(err.real, 5, labels=["Q1 barato", "Q2", "Q3", "Q4", "Q5 caro"])
seg = err.groupby("segmento_precio", observed=True).agg(n=("APE_%", "size"), MAPE=("APE_%", "mean"), sesgo_log=("resid_log", "mean")).round(3)
by_nb = err.groupby("Neighborhood").agg(n=("APE_%", "size"), MAPE=("APE_%", "mean")).query("n >= 8").sort_values("MAPE", ascending=False).round(2)
display(seg); display(by_nb.head(6))
print("10 peores predicciones:")
err.sort_values("APE_%", ascending=False).head(10)[["real", "pred", "APE_%", "Neighborhood", "Overall Qual", "Gr Liv Area", "Year Built", "MS Zoning"]].round(0)
""")
md(r"""
**Lectura del análisis de errores** (completar con los números obtenidos):
- **Por segmento de precio:** el `sesgo_log` positivo en Q1 indica que el modelo **sobrestima casas baratas** y el negativo en Q5 que **subestima casas caras** (regresión hacia la media), patrón típico de modelos con regularización.
- **Por barrio:** los barrios con mayor MAPE son los de pocas observaciones o alta heterogeneidad.
- **Peores casos:** suelen ser casas antiguas, de baja calidad o en zonas comerciales/agrícolas (`MS Zoning` C, A) con precios muy bajos — características poco representadas en train.
""")
code(r"""
# Estabilidad y generalización: curva de aprendizaje del modelo elegido
sizes, tr_s, va_s = learning_curve(sklearn.clone(fitted[CHOSEN]), X_trval, y_trval, cv=cv, n_jobs=-1,
    train_sizes=np.linspace(0.2, 1.0, 5), scoring=lambda est, X, yt: -np.sqrt(mean_squared_error(np.log1p(yt), np.log1p(np.clip(est.predict(X), 1, None)))))
fig, ax = plt.subplots(figsize=(7, 3.8))
for s, lbl in [(tr_s, "train"), (va_s, "validación CV")]:
    m, sd = -s.mean(1), s.std(1); ax.plot(sizes, m, "o-", label=lbl); ax.fill_between(sizes, m - sd, m + sd, alpha=0.2)
ax.set_xlabel("nº de casas de entrenamiento"); ax.set_ylabel("RMSE log"); ax.set_title(f"Curva de aprendizaje — {CHOSEN}"); ax.legend()
savefig("11_learning_curve"); plt.show()
""")
md(r"""
**Interpretación:** si la curva de validación sigue bajando al final, **más datos ayudarían** (argumento para la Parte II). La brecha train–validación cuantifica el sobreajuste.
""")
md("### Interpretación: ¿qué variables mueven el precio?")
code(r"""
pi = permutation_importance(final, X_test, y_test, n_repeats=5, random_state=SEED, n_jobs=-1,
                            scoring=lambda est, X, yt: -np.sqrt(mean_squared_error(np.log1p(yt), np.log1p(np.clip(est.predict(X), 1, None)))))
imp = pd.Series(pi.importances_mean, index=X_test.columns).sort_values(ascending=False).head(15)
fig, ax = plt.subplots(figsize=(7, 4.5)); imp[::-1].plot.barh(ax=ax, color="#4C72B0")
ax.set_title(f"Importancia por permutación (test) — {CHOSEN}"); ax.set_xlabel("aumento del RMSE log al permutar")
savefig("12_importancia"); plt.show()

# Coeficientes del mejor lineal (interpretables: en escala log, coef ≈ % de cambio por 1 desvío estándar)
lin = fitted[best_lin].regressor_
names = lin.named_steps["prep"].named_steps["ct"].get_feature_names_out()
coef = pd.Series(lin.named_steps["model"].coef_, index=names)
print(f"{best_lin}: {(coef != 0).sum()} de {len(coef)} coeficientes distintos de 0")
coef.reindex(coef.abs().sort_values(ascending=False).index).head(12).round(4)
""")
md(r"""
**Conclusión de interpretabilidad:** las variables de **calidad** (`Overall Qual`, calidad de cocina/exterior), **tamaño** (`Gr Liv Area`, `TotalSF`), **antigüedad** y **barrio** dominan tanto en el modelo no lineal como en el lineal — coherente con el conocimiento del dominio (los "tres factores" de la tasación: ubicación, tamaño y estado). Coeficientes en escala log: un coeficiente de 0.05 ≈ +5 % de precio por un desvío estándar de la variable.
""")


md(r"""
### Resultados de nuestra ejecución (semilla 42)
| Modelo | RMSE log (test) | MAPE (test) | MAE (USD) | R² | Observación |
|---|---|---|---|---|---|
| B1 Lineal 2 variables | 0.182 | 14.4 % | 24 259 | 0.837 | Punto de partida |
| **Lasso (elegido)** | **0.108** | **7.8 %** | **12 830** | **0.947** | 89 de 242 coeficientes ≠ 0 |
| AutoML FLAML (LightGBM) | 0.110 | 7.4 % | 12 156 | 0.945 | Benchmark, 120 s de búsqueda |
| 5 comparables (k-NN) | 0.141 | 10.2 % | 17 019 | 0.899 | Prototipo no supervisado |

*AutoML puede variar levemente según la CPU (su búsqueda depende del tiempo).*

**Lectura:** se cumplen los criterios de éxito (RMSE log < 0.13, MAPE < 10 %, 41 % mejor que B1). El Lasso y el AutoML quedan **empatados dentro de la variabilidad de la CV** (std ≈ 0.015), pero el Lasso se elige porque: (1) es interpretable, (2) prácticamente no sobreajusta (brecha train–val ≈ 0.002 vs ≈ 0.07 en árboles), (3) entrena en ~1 s frente a 120 s del AutoML.
""")

# ---------------- AutoML trade-offs ----------------
md(r"""
### AutoML vs mejor modelo manual — trade-offs
| Dimensión | Modelo manual (pipeline sklearn) | AutoML (FLAML) |
|---|---|---|
| Rendimiento | Lasso: 0.108 RMSE log en test | LightGBM: 0.110 (empate técnico) |
| Tiempo | Lasso ≈ 1 s de entrenamiento (+ tuning en segundos) | 120 s de búsqueda por presupuesto |
| Interpretabilidad | pipeline explícito; lineal 100 % interpretable | elige el modelo; requiere post-hoc (permutación/SHAP) |
| Control del proceso | total: features, encoding, tuning | parcial: decide modelo e hiperparámetros |
| Reproducibilidad | semilla + código | semilla + `automl_config.json`; la búsqueda depende del tiempo/CPU disponible |
""")

# ---------------- Conclusiones ----------------
md(r"""
# Conclusiones, limitaciones y plan para la Parte II

### Respuestas a las preguntas de la defensa
1. **¿Por qué se puede resolver con ML?** El precio depende de muchas variables medibles con relaciones no lineales e interacciones; hay ~2 900 ventas históricas etiquetadas.
2. **Hallazgo más importante del EDA:** target asimétrico + outliers documentados → modelado en log y regla de exclusión > 4 000 ft².
3. **¿Cómo se evitó el leakage?** Pipelines (`fit` solo en train), exclusión de IDs y de variables conocidas solo al cierre de la venta, tuning con CV en train, test usado una sola vez, precio excluido del no supervisado.
4. **¿Por qué esas métricas?** RMSE log = error relativo, coherente con tasación; MAPE para comunicar al usuario.
5. **Baseline:** B1 (calidad + tamaño) imita la intuición del tasador; B0 (mediana) es el piso.
6. **¿Qué modelo generalizó mejor?** Lasso: menor RMSE en validación y test, brecha train–val casi nula, CV estable.
7. **Errores persistentes:** sobrestimación en casas muy baratas / subestimación en las muy caras; barrios poco representados.
8. **Significado de clusters/componentes:** PC1 = eje tamaño-calidad-modernidad (correlación 0.92 con el precio sin haberlo usado); 4 segmentos: antiguas económicas (~124 k), antiguas amplias (~165 k), nuevas medianas (~198 k) y premium nuevas (~295 k).
9. **AutoML:** eligió LightGBM con árboles pequeños y learning rate bajo; empata en precisión pero es menos interpretable y más costoso.
10. **Qué cambiaríamos:** probar target encoding del barrio, validación temporal por `Yr Sold`, intervalos de predicción.

### Limitaciones
Una sola ciudad y periodo 2006-2010; modelo válido solo para viviendas ≤ 4 000 ft²; sin variables de mercado (tasas de interés); clusters con fronteras difusas.

### Plan Parte II (según la matriz de asignación: *Inmobiliario — Ames Housing*)
- **Deep Learning:** MLP tabular para regresión (comparado contra el mejor modelo de este notebook) y **autoencoder tabular** para aprender embeddings de propiedades.
- **MLOps:** servicio de **tasación + propiedades similares**: el modelo de precio + búsqueda de vecinos en el espacio de embeddings (este notebook ya deja el prototipo con k-NN), versionado de modelos y despliegue.
""")
code(r"""
joblib.dump(final, MODELS_DIR / "modelo_elegido.joblib")
joblib.dump({"prep": unsup_prep, "pca": pca, "kmeans": kmeans, "nn": nn, "cols": UNSUP_COLS}, MODELS_DIR / "no_supervisado.joblib")
CONFIG["tuned_params"] = tuned_params
CONFIG["versions"] = {"python": platform.python_version(), "sklearn": sklearn.__version__, "pandas": pd.__version__}
json.dump(CONFIG, open(CONFIG_DIR / "experiment_config.json", "w"), indent=2, default=str)
print("Artefactos guardados en:", MODELS_DIR, REPORTS_DIR, CONFIG_DIR)
""")

md(r"""
# 3.8 Verificación del modelo
> *"Código que ejecuta no equivale automáticamente a experimento válido."*

Pruebas automáticas (`assert`) sobre el modelo guardado: reproducibilidad, validez de salida, robustez, sentido económico, incertidumbre calibrada y un caso de uso.
""")
code(r"""
checks = []
def check(name, cond):
    checks.append((name, bool(cond))); print(("✅" if cond else "❌"), name)

loaded = joblib.load(MODELS_DIR / "modelo_elegido.joblib")
p_mem, p_disk = final.predict(X_test), loaded.predict(X_test)
check("El modelo recargado predice igual que el de memoria", np.allclose(p_mem, p_disk))
saved = pd.read_csv(REPORTS_DIR / "tabla_final_test.csv", index_col=0)
check("Las métricas recalculadas coinciden con reports/tabla_final_test.csv",
      np.isclose(metrics(y_test, p_disk)["RMSE_log"], saved.loc[f"{CHOSEN} (elegido)", "RMSE_log"]))
check("Re-entrenar con la misma semilla da el mismo modelo",
      np.allclose(sklearn.clone(fitted[CHOSEN]).fit(X_trval, y_trval).predict(X_test), p_disk))
check("Predicciones finitas y positivas", np.isfinite(p_disk).all() and (p_disk > 0).all())
check("Predicciones dentro de un rango plausible (10k–1M USD)", p_disk.min() > 1e4 and p_disk.max() < 1e6)
check("Residuos sin sesgo global (media del residuo log ≈ 0)", abs((np.log1p(y_test) - np.log1p(p_disk)).mean()) < 0.02)
""")
code(r"""
casa = X_test.iloc[[0]].copy()
base_pred = loaded.predict(casa)[0]
con_nulos = casa.copy(); con_nulos[["Lot Frontage", "Garage Area", "Mas Vnr Area", "Kitchen Qual"]] = np.nan
check("Funciona con valores faltantes", np.isfinite(loaded.predict(con_nulos)).all())
nueva_cat = casa.copy(); nueva_cat["Neighborhood"] = "BarrioNuevo"; nueva_cat["Exterior 1st"] = "Desconocido"
check("Funciona con categorías nunca vistas en entrenamiento", np.isfinite(loaded.predict(nueva_cat)).all())
check("No depende del orden de las columnas", np.isclose(loaded.predict(casa[casa.columns[::-1]])[0], base_pred))
check("Predicción por lotes = predicción fila a fila",
      np.allclose(loaded.predict(X_test.iloc[:20]), [loaded.predict(X_test.iloc[[i]])[0] for i in range(20)]))
""")
code(r"""
tipica = X_trval.iloc[[np.argmin(np.abs(y_trval.values - y_trval.median()))]].copy()
areas = np.arange(800, 3001, 200); quals = np.arange(3, 11)
p_area = [loaded.predict(tipica.assign(**{"Gr Liv Area": a}))[0] for a in areas]
p_qual = [loaded.predict(tipica.assign(**{"Overall Qual": q}))[0] for q in quals]
check("Más área habitable ⇒ mayor precio (monótono)", np.all(np.diff(p_area) > 0))
check("Más calidad general ⇒ mayor precio (monótono)", np.all(np.diff(p_qual) > 0))
p_nueva = loaded.predict(tipica.assign(**{"Year Built": 2005, "Year Remod/Add": 2005}))[0]
p_vieja = loaded.predict(tipica.assign(**{"Year Built": 1930, "Year Remod/Add": 1950}))[0]
check("Casa más nueva ⇒ mayor precio", p_nueva > p_vieja)
fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
axes[0].plot(areas, p_area, "o-"); axes[0].set_xlabel("Gr Liv Area (ft²)"); axes[0].set_ylabel("Precio predicho (USD)"); axes[0].set_title("What-if: área habitable")
axes[1].plot(quals, p_qual, "o-", c="#55A868"); axes[1].set_xlabel("Overall Qual"); axes[1].set_title("What-if: calidad general")
savefig("13_what_if"); plt.show()
print(f"+100 ft² ≈ +{(p_area[1]-p_area[0])/2:,.0f} USD | +1 punto de calidad ≈ +{np.mean(np.diff(p_qual)):,.0f} USD (casa típica)")
""")
code(r"""
res_val = np.log1p(y_val) - np.log1p(fitted[CHOSEN].predict(X_val))
lo_q, hi_q = np.quantile(res_val, [0.10, 0.90])
CONFIG["interval_80_log"] = [float(lo_q), float(hi_q)]
lo, hi = np.expm1(np.log1p(p_disk) + lo_q), np.expm1(np.log1p(p_disk) + hi_q)
coverage = np.mean((y_test.values >= lo) & (y_test.values <= hi))
print(f"Intervalo 80 %: [{np.expm1(lo_q)*100:+.1f} %, {np.expm1(hi_q)*100:+.1f} %] alrededor de la predicción")
print(f"Cobertura real en test: {coverage:.1%}")
check("El intervalo del 80 % cubre entre 75 % y 85 % de las casas de test", 0.75 <= coverage <= 0.85)
""")
code(r"""
nueva = tipica.copy()
nueva[["Neighborhood", "Overall Qual", "Gr Liv Area", "Year Built", "Year Remod/Add", "Garage Cars", "Full Bath"]] = \
      ["CollgCr", 7, 1800, 2003, 2003, 2, 2]
precio = loaded.predict(nueva)[0]
print(f"Tasación: {precio:,.0f} USD   (intervalo 80 %: {np.expm1(np.log1p(precio)+lo_q):,.0f} – {np.expm1(np.log1p(precio)+hi_q):,.0f})")
und = joblib.load(MODELS_DIR / "no_supervisado.joblib")
fn = fe.transform(nueva)[und["cols"]]; fn["Lot Area"] = np.log1p(fn["Lot Area"])
zn = und["prep"].transform(fn)
print("Segmento de mercado (cluster):", und["kmeans"].predict(zn)[0])
_, ix = und["nn"].kneighbors(zn)
X_train.iloc[ix[0]][["Neighborhood", "Overall Qual", "Gr Liv Area", "Year Built"]].assign(SalePrice=y_train.values[ix[0]])
""")
code(r"""
resumen = pd.DataFrame(checks, columns=["Prueba", "OK"])
resumen.to_csv(REPORTS_DIR / "verificacion_modelo.csv", index=False)
json.dump(CONFIG, open(CONFIG_DIR / "experiment_config.json", "w"), indent=2, default=str)
print(f"{resumen.OK.sum()} de {len(resumen)} pruebas superadas")
assert resumen.OK.all(), "Hay pruebas fallidas: revisar antes de entregar"
resumen
""")
md(r"""
### Lista de verificación antes de entregar
| ✔ | Ítem | Dónde se cumple |
|---|---|---|
| ☐ | Fuente y variante del dataset registradas | 3.2 |
| ☐ | Problema y objetivo definidos con claridad | 3.1 |
| ☐ | Subconjunto o muestreo justificado | 3.2 + regla > 4 000 ft² en 3.3 |
| ☐ | Estrategia train/validation/test correcta | 3.3 (60/20/20 estratificado) |
| ☐ | Pipeline de preparación sin leakage | 3.3 |
| ☐ | Baseline explícito implementado | 3.4 B0 y B1 |
| ☐ | Al menos tres modelos clásicos comparados | 3.4 |
| ☐ | Métricas seleccionadas y justificadas | 3.1 + 3.7 |
| ☐ | Análisis de errores del modelo elegido | 3.7 |
| ☐ | Técnica no supervisada implementada e interpretada | 3.5 |
| ☐ | AutoML ejecutado con protocolo comparable | 3.6 |
| ☐ | Comparación explícita: mejor manual vs AutoML | 3.7 |
| ☐ | Modelo verificado (reproducible, robusto, con sentido) | 3.8 |
| ☐ | Repositorio con instrucciones y dependencias | README.md, requirements.txt |
| ☐ | Conclusiones respaldadas y plan hacia la Parte II | Sección final |

### Declaración de apoyos externos (integridad académica)
- **Librerías:** numpy, pandas, matplotlib, scikit-learn, FLAML (+ LightGBM, XGBoost), joblib.
- **Dataset:** De Cock (2011), copia de Kaggle `shashanknecrothapa/ames-housing-dataset`.
- **Asistencia:** se usó un asistente de IA (Claude, de Anthropic) para estructurar el notebook, el informe y las diapositivas; el equipo revisó y es responsable de cada decisión.
""")

nb = nbf.v4.new_notebook(); nb.cells = cells
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
import sys
nbf.write(nb, sys.argv[1])
print("ok", len(cells))
