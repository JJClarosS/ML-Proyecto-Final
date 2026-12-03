"""Genera notebooks/PII_Ames_Housing_CRISP-DM.ipynb (Parte II).
Uso:  python src/build_notebook_pii.py notebooks/PII_Ames_Housing_CRISP-DM.ipynb
"""
import sys
import nbformat as nbf

cells = []
def md(s): cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))
def code(s): cells.append(nbf.v4.new_code_cell(s.strip("\n")))

# =====================================================================================
md(r"""
# Proyecto Integrador — Parte II (Evaluación final integrada)
## Tasación de viviendas + propiedades similares con Deep Learning y MLOps · Dataset **Ames Housing**

**Asignatura:** SIS-351 Machine Learning · **Metodología:** CRISP-DM · **Grupo 4 — Inmobiliario**

En la Parte I (EC2) llegamos hasta la fase 5 de CRISP-DM con modelos clásicos (el Lasso fue el elegido). En esta Parte II completamos lo que quedó pendiente según la diapositiva *"Continuidad hacia la Parte II"* y la *Matriz de asignación técnica* del docente:

| Lo que pide la guía | Dónde lo hacemos en este notebook |
|---|---|
| Deep Learning apropiado al problema (foco DL: **MLP / autoencoder tabular**) | 4.1 MLP · 4.2 Autoencoder |
| Embeddings y representaciones avanzadas | 4.2 Autoencoder vs PCA |
| RAG o recuperación semántica | 4.3 Búsqueda de propiedades similares (índice vectorial) |
| MLOps: tracking, versionado e inferencia (foco MLOps: **tasación + propiedades similares**) | 4.4 MLflow · 6.1–6.3 artefactos, registro y API |
| Demo del sistema integrado | 6.4 demo (API + página web) |
| Monitoreo y política de actualización | 6.5 – 6.6 |
| Integración y defensa final | 7 Conclusiones |

| Fase CRISP-DM | Sección |
|---|---|
| 1. Comprensión del negocio | 1 |
| 2. Comprensión de los datos | 2 |
| 3. Preparación de datos | 3 |
| 4. Modelado (MLP, autoencoder, recuperación) | 4 |
| 5. Evaluación | 5 |
| 6. **Despliegue** (nuevo en la Parte II) | 6 |

> **Cómo usar este notebook:** ejecutar *Kernel → Restart & Run All* desde la carpeta `notebooks/`. Tarda ~3–5 minutos en una laptop sin GPU. Cada celda de código tiene arriba una explicación de **qué hace** y abajo (cuando hay resultados) **qué significa**.
""")

# =====================================================================================
md(r"""
## 0. Configuración y reproducibilidad
**Qué hace esta celda:** importa las librerías, define las rutas del repositorio y fija la semilla 42 en todo (NumPy, PyTorch). También importa nuestro código de `src/`:
- `src/features.py` → la misma ingeniería de variables de la Parte I (`AmesFeatures`).
- `src/dl_models.py` → las redes neuronales (MLP y autoencoder) y el bucle de entrenamiento.
- `src/monitoring.py` → la función PSI para detectar cambios en los datos.
""")
code(r"""
import sys, json, time, hashlib, warnings, platform, subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import sklearn, torch, joblib

ROOT = Path(".").resolve()
if ROOT.name == "notebooks":
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT))                # para poder hacer "from src... import ..."

from sklearn.compose import ColumnTransformer, TransformedTargetRegressor, make_column_selector
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import Lasso, LinearRegression
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.neighbors import NearestNeighbors
from sklearn.manifold import TSNE
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score, mean_absolute_percentage_error

from src.features import AmesFeatures, UNSUP_COLS
from src.dl_models import MLPTasador, AutoencoderTabular, entrenar_red, predecir, fijar_semilla
from src.monitoring import psi, estado_psi

warnings.filterwarnings("ignore")
pd.set_option("display.max_columns", 40)
plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})

DATA_DIR, MODELS_DIR, REPORTS_DIR, CONFIG_DIR = (ROOT / d for d in ["data", "models", "reports", "config"])
PII_DIR = MODELS_DIR / "pii"                 # artefactos nuevos; los de la Parte I no se tocan
FIG_DIR = REPORTS_DIR / "figures"
for d in [PII_DIR, FIG_DIR]:
    d.mkdir(parents=True, exist_ok=True)

CFG_I = json.loads((CONFIG_DIR / "experiment_config.json").read_text(encoding="utf-8"))   # config de la Parte I
SEED = 42
fijar_semilla(SEED)
torch.set_num_threads(4)

def savefig(nombre):
    plt.tight_layout(); plt.savefig(FIG_DIR / f"{nombre}.png", bbox_inches="tight")

print("Python", platform.python_version(), "| sklearn", sklearn.__version__, "| torch", torch.__version__,
      "| pandas", pd.__version__)
""")

# =====================================================================================
md(r"""
# 1. Comprensión del negocio
> **Pregunta guía:** ¿qué problema real resolvemos y cómo sabremos que lo logramos?

### 1.1 Contexto y necesidad
En la Parte I demostramos que un modelo puede estimar el precio de una casa en Ames con ~8 % de error. Pero un modelo dentro de un notebook **no le sirve a nadie del negocio**. Cuando un tasador, un banco o una inmobiliaria valoran una casa en la vida real hacen dos cosas:

1. **Dan un precio** (con un margen de confianza).
2. **Lo justifican con "comparables"**: casas parecidas que se vendieron hace poco y a qué precio. Este es el *método comparativo de mercado*, el más usado en tasación.

El modelo de la Parte I solo hacía lo primero, y sin poder usarse fuera de Python. Además, el mercado cambia (en 2008 hubo crisis inmobiliaria en EE. UU.), así que un modelo que no se vigila se vuelve viejo sin que nadie se entere.

### 1.2 Actores (quién usa el sistema y para qué)
| Actor | Qué necesita | Cómo lo usa |
|---|---|---|
| Tasador / perito | Un precio de referencia rápido y casas comparables para su informe | Formulario web → precio + comparables |
| Banco (crédito hipotecario) | Saber si el valor declarado de la garantía es razonable | API `/tasar` integrada en su sistema |
| Inmobiliaria / vendedor | Precio de publicación competitivo | Demo web |
| Comprador | Saber si le están cobrando de más | Comparar el precio pedido con el intervalo |
| Equipo técnico (nosotros) | Saber cuándo el modelo empieza a fallar | Monitoreo (PSI + error) |

### 1.3 Situación actual vs situación deseada
| | Hoy (tasación manual) | Con el sistema |
|---|---|---|
| Tiempo por tasación | Horas o días | Menos de 1 segundo |
| Justificación | Criterio del perito, difícil de auditar | Precio + intervalo + comparables reales |
| Consistencia | Dos peritos pueden dar precios distintos | Misma casa → mismo precio |
| Actualización | Depende de la experiencia del perito | Monitoreo con reglas de reentrenamiento |

### 1.4 Objetivos de negocio → objetivos de ML (minería de datos)
| Objetivo de negocio | Objetivo técnico en la Parte II |
|---|---|
| Tasar con precisión | Probar Deep Learning (MLP) contra el Lasso de la Parte I con la **misma partición y métrica** |
| Justificar con casas parecidas | Aprender una **representación (embedding)** de cada casa con un autoencoder y buscar las más cercanas |
| Que se pueda usar | Servir el modelo con una **API** (FastAPI) y una **demo** web |
| Poder repetir y auditar | **Tracking** de experimentos (MLflow) y **versionado** de modelos |
| No quedarse desactualizado | **Monitoreo** de cambios en los datos y del error + política de actualización |

### 1.5 Costo de equivocarse (por qué medimos error relativo)
- **Sobreestimar** una casa: el banco presta más de lo que vale la garantía (riesgo de crédito); el comprador paga de más.
- **Subestimar**: el vendedor pierde dinero o la casa no se vende.
- Un error de 20 000 USD pesa más en una casa de 100 000 que en una de 400 000 → seguimos usando el **RMSE sobre log(precio)** y el **MAPE** como en la Parte I. En la Parte I vimos que las casas **baratas** tienen más error (12 %) y se **sobreestiman**: es justo donde más daño hace al comprador con menos recursos, así que lo revisamos otra vez.

### 1.6 Criterios de éxito de la Parte II (fijados antes de modelar)
| # | Criterio | Medida | Umbral |
|---|---|---|---|
| C1 | El modelo de DL es competitivo | RMSE log en validación del MLP | ≤ 0.121 (máx. 5 % peor que el Lasso, 0.115) |
| C2 | Cambiamos el modelo en producción solo si vale la pena | Mejora del RMSE log en validación frente al Lasso | ≥ 2 % mejor; si no, se queda el Lasso |
| C3 | Precisión final | MAPE en test del modelo en producción | < 10 % (se mantiene el criterio de la Parte I) |
| C4 | Comparables útiles | MAPE del precio mediano de los 5 comparables | ≤ 10.2 % (lo que logró el k-NN de la Parte I) |
| C5 | Intervalo honesto | Cobertura del intervalo 80 % en test | Entre 75 % y 85 % |
| C6 | Servicio usable | Latencia de `/tasar` en una laptop | < 200 ms por casa |
| C7 | Monitoreo que sirva | El sistema detecta el cambio de mercado 2009–2010 | Alertas de PSI / error al simularlo |

### 1.7 Restricciones y riesgos
- **Pocos datos para Deep Learning** (~1 750 casas de entrenamiento): es muy posible que la red **no** le gane al Lasso. Si pasa, lo decimos.
- **Sin GPU**: todo tiene que entrenar en CPU en minutos.
- **Datos de 2006–2010 y una sola ciudad**: el sistema solo vale para Ames y casas ≤ 4 000 ft².
- **Comparables**: el dataset no trae coordenadas, así que "parecido" significa parecido en características, no en distancia física.
- **Ética**: el precio sugerido no debe reemplazar la decisión del perito; es una herramienta de apoyo.

### 1.8 Plan del proyecto (Parte II)
`Repetir preparación de la Parte I → MLP → Autoencoder + comparables → Tracking MLflow → Evaluación en test (una sola vez) → Guardar y versionar → API + demo → Monitoreo y política`
""")

# =====================================================================================
md(r"""
# 2. Comprensión de los datos
Los datos son **los mismos de la Parte I** (versión completa de Ames Housing, De Cock 2011: 2 930 ventas de 2006 a 2010, 80 variables). Ahí ya hicimos el EDA completo, así que aquí solo:
1. Cargamos el CSV y comprobamos que es la misma versión (mismo tamaño).
2. Miramos algo que en la Parte I no usamos y ahora sí importa: **cómo están repartidas las ventas en el tiempo**, porque lo necesitamos para simular el monitoreo.

**Qué hace esta celda:** lee el CSV, quita la columna de índice si viene guardada y calcula una "huella" (hash MD5) del archivo. El hash sirve para **versionar los datos**: si alguien cambia el CSV, el hash cambia y se nota.
""")
code(r"""
path = DATA_DIR / CFG_I["data_file"]
df_raw = pd.read_csv(path)
df_raw = df_raw.loc[:, ~df_raw.columns.str.startswith("Unnamed")]
HASH_DATOS = hashlib.md5(path.read_bytes()).hexdigest()
print("Forma:", df_raw.shape, "| hash MD5 de los datos:", HASH_DATOS)
assert df_raw.shape[0] == 2930, "No es la versión completa del dataset"
""")

md(r"""
**Qué hace esta celda:** cuenta las ventas por año y calcula la mediana del precio por año y trimestre. Genera la **Figura 1**.
""")
code(r"""
df_raw["Trimestre"] = df_raw["Yr Sold"].astype(str) + "-T" + ((df_raw["Mo Sold"] - 1) // 3 + 1).astype(str)
por_anio = df_raw.groupby("Yr Sold").agg(ventas=("SalePrice", "size"), precio_mediano=("SalePrice", "median"))
por_trim = df_raw.groupby("Trimestre").agg(ventas=("SalePrice", "size"), precio_mediano=("SalePrice", "median"))

fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
ax[0].bar(por_anio.index.astype(str), por_anio["ventas"], color="#1f4e79")
ax[0].set_title("Ventas por año"); ax[0].set_ylabel("Nº de casas vendidas")
ax[1].plot(por_trim.index, por_trim["precio_mediano"] / 1000, marker="o", color="#1f4e79")
ax[1].set_title("Precio mediano por trimestre (miles USD)"); ax[1].tick_params(axis="x", rotation=60)
ax[1].axvline("2008-T3", color="red", ls="--", lw=1); ax[1].text("2008-T3", ax[1].get_ylim()[1]*0.97, " crisis 2008", color="red", fontsize=8, va="top")
savefig("pii_01_ventas_tiempo")
plt.show()
df_raw = df_raw.drop(columns="Trimestre")
por_anio
""")
md(r"""
**Figura 1 — Ventas y precio a lo largo del tiempo.** A la izquierda vemos que cada año de 2006 a 2009 hay entre 620 y 700 ventas, pero 2010 tiene solo 341 porque **el dataset termina en julio de 2010**. A la derecha, el precio mediano sube y baja entre trimestres (hay estacionalidad: en verano se venden casas más caras), pero desde 2009 la tendencia es **a la baja** y el último trimestre (2010-T3, solo 8 ventas) llega al mínimo de 144 000 USD. En Ames la crisis de 2008 no fue un desplome, pero sí hay un enfriamiento del mercado. **Por qué nos importa:** si el sistema se entrenó con datos de 2006–2008 y se usa en 2009–2010, el mercado ya cambió un poco; esto lo usamos en la sección 6.5 para probar el monitoreo.
""")

# =====================================================================================
md(r"""
# 3. Preparación de datos
Para que la comparación con la Parte I sea **justa** (regla metodológica de la guía), repetimos **exactamente** la misma limpieza, partición y preprocesamiento:

- Excluir 5 casas con más de 4 000 ft² (recomendación del autor del dataset).
- Eliminar `Order`, `PID` (identificadores) y `Sale Type`, `Sale Condition` (se conocen recién al vender → fuga de información).
- Partición 60/20/20 estratificada por quintil de precio con semilla 42 → 1 755 train / 585 validación / 585 test.

**Qué hace esta celda:** aplica la limpieza y la partición, y verifica que los tamaños coinciden con la Parte I.
""")
code(r"""
df = df_raw[df_raw["Gr Liv Area"] <= 4000].drop(columns=CFG_I["excluded_columns"]).reset_index(drop=True)
df["MS SubClass"] = df["MS SubClass"].astype(str)
X, y = df.drop(columns="SalePrice"), df["SalePrice"]

X_tmp, X_test, y_tmp, y_test = train_test_split(X, y, test_size=0.20, stratify=pd.qcut(y, 5, labels=False),
                                                random_state=SEED)
X_train, X_val, y_train, y_val = train_test_split(X_tmp, y_tmp, test_size=0.25,
                                                  stratify=pd.qcut(y_tmp, 5, labels=False), random_state=SEED)
print(f"train {len(X_train)} | val {len(X_val)} | test {len(X_test)}")
assert (len(X_train), len(X_val), len(X_test)) == (1755, 585, 585), "La partición no coincide con la Parte I"
""")

md(r"""
### 3.1 Preprocesamiento para los modelos supervisados (Lasso y MLP)
**Qué hace esta celda:** arma el mismo `Pipeline` de la Parte I (ingeniería de variables → imputación → one-hot + estandarización). Se ajusta **solo con train** y luego se aplica a validación y test. El resultado son matrices de 242 columnas.

Para la red neuronal además **estandarizamos el target** (log del precio): le restamos la media y dividimos por la desviación de train. Las redes aprenden mejor cuando la salida está cerca de 0; luego deshacemos el cambio para volver a USD.
""")
code(r"""
num_pipe = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())])
cat_pipe = Pipeline([("imp", SimpleImputer(strategy="constant", fill_value="None")),
                     ("ohe", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=10, sparse_output=False))])
preprocess = Pipeline([("fe", AmesFeatures()), ("ct", ColumnTransformer([
    ("num", num_pipe, make_column_selector(dtype_include="number")),
    ("cat", cat_pipe, make_column_selector(dtype_exclude="number"))]))])

Xtr = preprocess.fit_transform(X_train).astype(np.float32)     # fit SOLO con train
Xva = preprocess.transform(X_val).astype(np.float32)
Xte = preprocess.transform(X_test).astype(np.float32)

ytr_log, yva_log, yte_log = np.log1p(y_train.values), np.log1p(y_val.values), np.log1p(y_test.values)
Y_MEAN, Y_STD = ytr_log.mean(), ytr_log.std()                  # estadísticos SOLO de train
ytr_z, yva_z = (ytr_log - Y_MEAN) / Y_STD, (yva_log - Y_MEAN) / Y_STD
print("Matrices:", Xtr.shape, Xva.shape, Xte.shape, "| media log-precio train:", round(Y_MEAN, 3), "| desv:", round(Y_STD, 3))
""")

md(r"""
### 3.2 Variables estructurales para el autoencoder
Para buscar "casas parecidas" usamos las mismas **14 variables físicas** que en el no supervisado de la Parte I (calidad, área, baños, antigüedad, garaje, lote, etc.). **No** usamos el precio (si no, sería trampa: la casa nueva no tiene precio) **ni el barrio** (así podemos comprobar después si las casas parecidas caen en el mismo barrio sin habérselo dicho).

**Qué hace esta celda:** calcula esas 14 variables (con `Lot Area` en logaritmo porque es muy asimétrica), las imputa con la mediana y las estandariza, todo ajustado con train.
""")
code(r"""
from src.sistema import features_estructurales

prep_estructural = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())])
Str = prep_estructural.fit_transform(features_estructurales(X_train)).astype(np.float32)
Sva = prep_estructural.transform(features_estructurales(X_val)).astype(np.float32)
Ste = prep_estructural.transform(features_estructurales(X_test)).astype(np.float32)
print("Variables estructurales:", UNSUP_COLS)
print("Formas:", Str.shape, Sva.shape, Ste.shape)
""")

# =====================================================================================
md(r"""
# 4. Modelado

## 4.0 Línea base: el Lasso de la Parte I
**Qué hace esta celda:** vuelve a entrenar el Lasso elegido en la Parte I con el mismo `alpha` (0.00089, guardado en `config/experiment_config.json`). Lo reentrenamos en vez de cargar el `.joblib` viejo porque cambió la versión de scikit-learn y así evitamos problemas de compatibilidad. Si todo está bien, su RMSE log en validación debe dar **≈ 0.115**, igual que en la Parte I.

También definimos la función `metricas()` que usaremos para todos los modelos (RMSE log, MAE en USD, MAPE y R²).
""")
code(r"""
def metricas(y_true, y_pred):
    y_pred = np.clip(y_pred, 1, None)
    return {"RMSE_log": np.sqrt(mean_squared_error(np.log1p(y_true), np.log1p(y_pred))),
            "MAE_USD": mean_absolute_error(y_true, y_pred),
            "MAPE_%": 100 * mean_absolute_percentage_error(y_true, y_pred),
            "R2": r2_score(y_true, y_pred)}

t0 = time.time()
lasso = TransformedTargetRegressor(Lasso(alpha=CFG_I["tuned_params"]["Lasso"]["alpha"], max_iter=50000),
                                   func=np.log1p, inverse_func=np.expm1).fit(Xtr, y_train)
t_lasso = time.time() - t0
m_lasso_val = metricas(y_val, lasso.predict(Xva))
print(f"Lasso -> RMSE log val = {m_lasso_val['RMSE_log']:.4f} | MAPE val = {m_lasso_val['MAPE_%']:.2f} % | {t_lasso:.1f} s")
""")

md(r"""
## 4.1 Deep Learning: MLP (perceptrón multicapa)
**¿Por qué un MLP?** Es la red neuronal más adecuada para datos **tabulares** (filas y columnas), que es lo que tenemos. Las CNN son para imágenes y los Transformers/RNN para texto o secuencias; aquí no aplican directamente. El MLP puede aprender relaciones **no lineales** entre variables (por ejemplo, que el área vale más cuando la calidad es alta) sin que se las programemos a mano.

**Arquitectura** (`src/dl_models.py`): `Linear → BatchNorm → ReLU → Dropout` repetido, y una neurona de salida.
- **BatchNorm:** normaliza dentro de la red para que entrene más estable.
- **Dropout:** apaga neuronas al azar durante el entrenamiento → evita memorizar (sobreajuste), el problema que tuvieron los árboles en la Parte I.
- **Weight decay:** penalización tipo Ridge sobre los pesos (otra forma de regularizar).
- **Early stopping:** entrenamos hasta 400 épocas pero nos quedamos con la época de menor pérdida en **validación**; si en 30 épocas no mejora, paramos.
- Optimizador **Adam**, pérdida **MSE** sobre el log-precio estandarizado.

### 4.1.1 Búsqueda de hiperparámetros (con validación, nunca con test)
Probamos 6 configuraciones a mano, de más simple a más compleja. Con ~1 750 casas no tiene sentido una búsqueda enorme.

**Qué hace esta celda:** entrena cada configuración, guarda su historial de pérdida y mide el RMSE log en validación. Además cada corrida se registra en **MLflow** (ver 4.4), así no se pierde ningún experimento.
""")
code(r"""
import mlflow
mlflow.set_tracking_uri("sqlite:///" + (ROOT / "mlflow.db").as_posix())
mlflow.set_experiment("PII_Ames_tasacion")
import logging; logging.getLogger("mlflow").setLevel(logging.ERROR)

configs = [
    {"nombre": "MLP-1 chico",        "capas": [64],            "dropout": 0.1, "lr": 1e-3, "weight_decay": 1e-4},
    {"nombre": "MLP-2 mediano",      "capas": [128, 64],       "dropout": 0.2, "lr": 1e-3, "weight_decay": 1e-4},
    {"nombre": "MLP-3 mediano+reg",  "capas": [128, 64],       "dropout": 0.3, "lr": 5e-4, "weight_decay": 1e-3},
    {"nombre": "MLP-4 ancho",        "capas": [256, 128],      "dropout": 0.3, "lr": 5e-4, "weight_decay": 1e-3},
    {"nombre": "MLP-5 profundo",     "capas": [256, 128, 64],  "dropout": 0.3, "lr": 5e-4, "weight_decay": 1e-3},
    {"nombre": "MLP-6 ancho+mucha reg", "capas": [256, 128],   "dropout": 0.5, "lr": 5e-4, "weight_decay": 1e-2},
]

def mlp_a_usd(modelo, X_):
    return np.expm1(predecir(modelo, X_) * Y_STD + Y_MEAN)

resultados_mlp, historiales, modelos_mlp = [], {}, {}
for cfg in configs:
    fijar_semilla(SEED)
    red = MLPTasador(Xtr.shape[1], tuple(cfg["capas"]), cfg["dropout"])
    red, hist = entrenar_red(red, Xtr, ytr_z, Xva, yva_z, lr=cfg["lr"], weight_decay=cfg["weight_decay"], seed=SEED)
    m_tr, m_va = metricas(y_train, mlp_a_usd(red, Xtr)), metricas(y_val, mlp_a_usd(red, Xva))
    n_par = sum(p.numel() for p in red.parameters())
    fila = {**cfg, "parametros": n_par, "mejor_epoca": hist["mejor_epoca"], "tiempo_s": hist["tiempo_s"],
            "RMSE_log_train": m_tr["RMSE_log"], "RMSE_log_val": m_va["RMSE_log"], "MAPE_val_%": m_va["MAPE_%"]}
    resultados_mlp.append(fila); historiales[cfg["nombre"]] = hist; modelos_mlp[cfg["nombre"]] = red
    with mlflow.start_run(run_name=cfg["nombre"]):
        mlflow.set_tags({"fase": "4.1 MLP", "datos_md5": HASH_DATOS})
        mlflow.log_params({k: str(v) for k, v in cfg.items() if k != "nombre"} | {"parametros": n_par})
        mlflow.log_metrics({"rmse_log_train": m_tr["RMSE_log"], "rmse_log_val": m_va["RMSE_log"],
                            "mape_val": m_va["MAPE_%"], "mejor_epoca": hist["mejor_epoca"], "tiempo_s": hist["tiempo_s"]})

tabla_mlp = pd.DataFrame(resultados_mlp).set_index("nombre")
tabla_mlp.to_csv(REPORTS_DIR / "pii_tabla_mlp_validacion.csv")
tabla_mlp[["capas", "dropout", "lr", "weight_decay", "parametros", "mejor_epoca", "tiempo_s",
           "RMSE_log_train", "RMSE_log_val", "MAPE_val_%"]].round(4)
""")
md(r"""
**Tabla 1 — Búsqueda de hiperparámetros del MLP (validación).** - Todas las redes quedan entre **0.115 y 0.122** de RMSE log en validación, o sea, en el mismo rango que el Lasso (0.115). La mejor es **MLP-4 ancho** (256→128 neuronas, dropout 0.3): **0.1149**, prácticamente igual al Lasso.
- Las redes más chicas (MLP-1, MLP-2) quedan peor: les falta capacidad. Agregar una tercera capa (MLP-5) no ayuda, y regularizar demasiado (MLP-6, dropout 0.5) tampoco.
- El RMSE de train (~0.08) es menor que el de validación (~0.115), pero la brecha es mucho más chica que en los árboles de la Parte I (train 0.05 vs val 0.12): el dropout y el early stopping sí controlan el sobreajuste.
- Todas entrenan en **menos de 6 segundos** en CPU: el Deep Learning aquí es barato.
- **Conclusión:** con ~1 750 casas, la red **empata** con el Lasso pero no lo supera claramente. Es lo que esperábamos (sección 1.7).
""")

md(r"""
### 4.1.2 Curvas de aprendizaje (pérdida por época)
**Qué hace esta celda:** dibuja la pérdida de entrenamiento y de validación por época para la mejor configuración y para la más grande. Sirve para ver si la red **sobreajusta** (train sigue bajando y validación sube). Genera la **Figura 2**.
""")
code(r"""
MEJOR_MLP = tabla_mlp["RMSE_log_val"].idxmin()
mas_grande = tabla_mlp["parametros"].idxmax()
fig, ax = plt.subplots(1, 2, figsize=(12, 3.8), sharey=True)
for a, nombre in zip(ax, [MEJOR_MLP, mas_grande]):
    h = historiales[nombre]
    a.plot(h["train"], label="train"); a.plot(h["val"], label="validación")
    a.axvline(h["mejor_epoca"] - 1, color="gray", ls="--", lw=1, label=f"mejor época ({h['mejor_epoca']})")
    a.set_title(nombre); a.set_xlabel("época"); a.set_yscale("log"); a.legend()
ax[0].set_ylabel("MSE (log-precio estandarizado)")
savefig("pii_02_curvas_mlp")
plt.show()
print("Mejor configuración en validación:", MEJOR_MLP)
""")
md(r"""
**Figura 2 — Curvas de pérdida del MLP.** En las dos redes la pérdida de **validación** (naranja) baja muy rápido en las primeras ~5 épocas y luego se queda plana, mientras la de **train** (azul) sigue bajando. Ese es el típico inicio de **sobreajuste**: a partir de ahí la red empieza a memorizar las casas de train sin mejorar en casas nuevas. Por eso el **early stopping** guarda la época 20 (MLP-4) y la 22 (MLP-5) y para el entrenamiento 30 épocas después. Las curvas de validación son bastante estables (no suben mucho), lo que indica que la regularización (dropout + weight decay) está funcionando.
""")

md(r"""
### 4.1.3 ¿El resultado depende de la suerte? (5 semillas)
Una red neuronal empieza con pesos aleatorios, así que el resultado puede cambiar según la semilla. Para no engañarnos con un "buen número de casualidad", entrenamos la mejor configuración con **5 semillas distintas** y miramos el promedio y la desviación.

**Qué hace esta celda:** repite el entrenamiento de la mejor configuración con 5 semillas. Además arma un **ensamble**: promedio de las 5 redes (suele ser más estable que una sola).
""")
code(r"""
cfg_best = next(c for c in configs if c["nombre"] == MEJOR_MLP)
redes_semillas, rmse_semillas = [], []
for s in [42, 7, 123, 2024, 99]:
    fijar_semilla(s)
    red = MLPTasador(Xtr.shape[1], tuple(cfg_best["capas"]), cfg_best["dropout"])
    red, _ = entrenar_red(red, Xtr, ytr_z, Xva, yva_z, lr=cfg_best["lr"], weight_decay=cfg_best["weight_decay"], seed=s)
    redes_semillas.append(red); rmse_semillas.append(metricas(y_val, mlp_a_usd(red, Xva))["RMSE_log"])

def mlp_ensamble_log(X_):
    return np.mean([predecir(r, X_) for r in redes_semillas], axis=0) * Y_STD + Y_MEAN

rmse_ens_mlp = metricas(y_val, np.expm1(mlp_ensamble_log(Xva)))["RMSE_log"]
print("RMSE log val por semilla:", np.round(rmse_semillas, 4))
print(f"Promedio {np.mean(rmse_semillas):.4f} ± {np.std(rmse_semillas):.4f} | ensamble de 5 redes: {rmse_ens_mlp:.4f}")
""")
md(r"""
**Interpretación:** con la misma configuración, cambiar solo la semilla mueve el RMSE log entre 0.115 y 0.119 (promedio **0.1173 ± 0.0013**). O sea, la red con semilla 42 tuvo un poco de "suerte": el valor típico es algo peor que el Lasso. En cambio, el **ensamble de las 5 redes** da **0.1142**, mejor que cualquier red sola y que el Lasso, porque los errores aleatorios de cada red se compensan. Por eso en adelante usamos el ensamble de 5 redes como "el MLP".
""")

md(r"""
### 4.1.4 Combinar Lasso + MLP
El Lasso es lineal y el MLP no lineal: cometen errores **distintos**, así que promediarlos puede reducir el error. Probamos pesos para el MLP de 0 (solo Lasso) a 1 (solo MLP) en validación.

**Qué hace esta celda:** calcula el RMSE log en validación para cada peso y aplica la **regla de decisión C2** que fijamos en la sección 1: solo cambiamos el modelo de producción si mejora al Lasso en al menos 2 %. Genera la **Figura 3**.
""")
code(r"""
p_lasso_va = np.log1p(lasso.predict(Xva))
p_mlp_va = mlp_ensamble_log(Xva)
pesos = np.round(np.linspace(0, 1, 11), 1)
rmse_pesos = [np.sqrt(mean_squared_error(yva_log, (1 - w) * p_lasso_va + w * p_mlp_va)) for w in pesos]
w_opt = float(pesos[int(np.argmin(rmse_pesos))])

mejora = 1 - min(rmse_pesos) / rmse_pesos[0]
if mejora >= 0.02:
    PESO_MLP = w_opt
    decision = f"Se adopta la combinación (peso MLP = {w_opt}): mejora {mejora:.1%} ≥ 2 %."
else:
    PESO_MLP = 0.0
    decision = f"Se mantiene el Lasso: la mejor combinación solo mejora {mejora:.1%} (< 2 %)."
NOMBRE_FINAL = {0.0: "Lasso", 1.0: "MLP"}.get(PESO_MLP, f"Ensamble Lasso+MLP (w={PESO_MLP})")

plt.figure(figsize=(6.5, 3.5))
plt.plot(pesos, rmse_pesos, marker="o", color="#1f4e79")
plt.axhline(rmse_pesos[0] * 0.98, color="red", ls="--", lw=1, label="umbral: 2 % mejor que Lasso")
plt.scatter([w_opt], [min(rmse_pesos)], s=120, facecolors="none", edgecolors="red", label=f"mínimo (w={w_opt})")
plt.xlabel("peso del MLP en la combinación (0 = solo Lasso, 1 = solo MLP)"); plt.ylabel("RMSE log validación")
plt.title("Combinación Lasso + MLP"); plt.legend()
savefig("pii_03_combinacion")
plt.show()
print(decision, "| Modelo de producción:", NOMBRE_FINAL)
""")
md(r"""
**Figura 3 — Peso del MLP en la combinación.** La curva tiene forma de "U": usar solo el Lasso (w = 0) da 0.1150 y solo el MLP (w = 1) da 0.1142, pero **mezclarlos mitad y mitad (w = 0.5) da 0.1118**, que está por debajo de la línea roja del 2 %. La mejora es de **2.7 %**, así que según la regla C2 que fijamos **antes** de ver los resultados, el modelo de producción pasa a ser el **ensamble Lasso + MLP (w = 0.5)**. La razón de que funcione: el Lasso es lineal y el MLP no; se equivocan en casas distintas y al promediar se cancelan parte de los errores.
""")

# --------------------------------------------------------------------------------
md(r"""
## 4.2 Embeddings: autoencoder tabular
**Idea:** un autoencoder es una red con forma de reloj de arena. La parte de entrada (**encoder**) comprime las 14 variables de la casa en un vector pequeño (el **embedding**), y la parte de salida (**decoder**) intenta reconstruir las 14 variables a partir de ese vector. Si logra reconstruirlas bien, el embedding "resume" la casa. Después, **dos casas con embeddings cercanos son casas parecidas** → eso es lo que necesitamos para los comparables.

`14 variables → 32 → 16 → [embedding de d dimensiones] → 16 → 32 → 14 variables`

Es como el PCA de la Parte I, pero **no lineal**. Por eso lo comparamos directamente con PCA del mismo tamaño.

### 4.2.1 ¿Cuántas dimensiones? Autoencoder vs PCA
**Qué hace esta celda:** para d = 2, 3, 4, 6 y 8 entrena un autoencoder y un PCA (ambos solo con train) y mide el **error de reconstrucción en validación** (MSE sobre las variables estandarizadas: 1.0 sería no reconstruir nada, 0 sería perfecto). Cada autoencoder también se registra en MLflow. Genera la **Figura 4**.
""")
code(r"""
dims = [2, 3, 4, 6, 8]
rec = []
aes = {}
for d in dims:
    fijar_semilla(SEED)
    ae = AutoencoderTabular(Str.shape[1], d)
    ae, h = entrenar_red(ae, Str, Str, Sva, Sva, lr=1e-3, weight_decay=1e-5, epocas=600, paciencia=40, seed=SEED)
    aes[d] = ae
    mse_ae = float(np.mean((predecir(ae, Sva) - Sva) ** 2))
    pca_d = PCA(n_components=d, random_state=SEED).fit(Str)
    mse_pca = float(np.mean((pca_d.inverse_transform(pca_d.transform(Sva)) - Sva) ** 2))
    rec.append({"dim": d, "MSE_recon_AE": mse_ae, "MSE_recon_PCA": mse_pca, "epocas": h["mejor_epoca"]})
    with mlflow.start_run(run_name=f"Autoencoder d={d}"):
        mlflow.set_tags({"fase": "4.2 Autoencoder", "datos_md5": HASH_DATOS})
        mlflow.log_params({"dim_latente": d, "ocultas": "32,16", "lr": 1e-3})
        mlflow.log_metrics({"mse_recon_val": mse_ae, "mse_recon_val_pca": mse_pca})
tabla_rec = pd.DataFrame(rec).set_index("dim")
tabla_rec["AE_mejor_en_%"] = 100 * (1 - tabla_rec["MSE_recon_AE"] / tabla_rec["MSE_recon_PCA"])
tabla_rec.to_csv(REPORTS_DIR / "pii_tabla_autoencoder_pca.csv")

plt.figure(figsize=(6.5, 3.5))
plt.plot(dims, tabla_rec["MSE_recon_PCA"], marker="s", label="PCA (lineal)")
plt.plot(dims, tabla_rec["MSE_recon_AE"], marker="o", label="Autoencoder (no lineal)")
plt.xlabel("dimensiones del embedding"); plt.ylabel("error de reconstrucción (MSE val)")
plt.title("Cuánta información se pierde al comprimir 14 variables"); plt.legend()
savefig("pii_04_ae_vs_pca")
plt.show()
tabla_rec.round(4)
""")
md(r"""
**Tabla 2 / Figura 4 — Error de reconstrucción del autoencoder vs PCA.** - Con **cualquier** número de dimensiones el autoencoder reconstruye mejor que PCA, entre **20 % y 34 %** menos error. Esto confirma que hay relaciones **no lineales** entre las variables de una casa que PCA (lineal) no puede capturar.
- Con 6 dimensiones (la cantidad que usamos en la Parte I) el autoencoder pierde solo el **11 %** de la información (MSE 0.112) frente al 17 % de PCA; es donde la ventaja es mayor (34 %).
- Elegimos **6 dimensiones**: es una buena compresión (14 → 6) y nos permite comparar justo contra el PCA de la Parte I.
""")

md(r"""
### 4.2.2 Autoencoder supervisado (multitarea)
El autoencoder normal solo aprende a **reconstruir** la casa: dos casas pueden quedar "cerca" porque se parecen en cosas que no afectan el precio (por ejemplo, número de chimeneas). Para tasar queremos que **cercano = de valor parecido**. Por eso probamos una variante **multitarea**: el encoder tiene que reconstruir la casa **y además** predecir el log-precio desde el embedding:

`pérdida = error de reconstrucción + λ · error de predicción del precio`

¿Es trampa usar el precio? **No**: el precio solo se usa para *entrenar* con las casas de train. Para codificar una casa nueva el encoder solo necesita sus 14 variables físicas (igual que antes).

**Qué hace esta celda:** primero define `evaluar_comparables()` (la usamos aquí y en 4.3): busca los 5 vecinos de cada casa de validación entre las casas de train y mide qué tan bien la mediana de sus precios estima el precio real. Después entrena el autoencoder supervisado con λ = 1, 2 y 5 (misma dimensión `DIM = 6`) y elige λ con el MAPE de comparables en **validación**.
""")
code(r"""
DIM = 6                         # = componentes que necesitó el PCA de la Parte I para explicar el 80 % de la varianza
ae = aes[DIM]                   # autoencoder "normal" (solo reconstrucción)
pca = PCA(n_components=DIM, random_state=SEED).fit(Str)

def evaluar_comparables(E_ref, E_q, y_ref, X_ref, X_q, y_q, k=5):
    _, idx = NearestNeighbors(n_neighbors=k).fit(E_ref).kneighbors(E_q)
    precio_comp = np.median(np.asarray(y_ref)[idx], axis=1)
    m = metricas(y_q, precio_comp)
    return {"MAPE_%": m["MAPE_%"], "RMSE_log": m["RMSE_log"],
            "%_mismo_barrio": 100 * np.mean(X_ref["Neighborhood"].to_numpy(dtype=object)[idx] == X_q["Neighborhood"].to_numpy(dtype=object)[:, None]),
            "dif_año_constr": np.mean(np.abs(X_ref["Year Built"].to_numpy()[idx] - X_q["Year Built"].to_numpy()[:, None])),
            "dif_área_ft2": np.mean(np.abs(X_ref["Gr Liv Area"].to_numpy()[idx] - X_q["Gr Liv Area"].to_numpy()[:, None]))}

from src.dl_models import entrenar_ae_supervisado
ytr_z32, yva_z32 = ytr_z.astype(np.float32), yva_z.astype(np.float32)
sup, aes_sup = [], {}
for lam in [1.0, 2.0, 5.0]:
    fijar_semilla(SEED)
    m_ae, h = entrenar_ae_supervisado(AutoencoderTabular(Str.shape[1], DIM), Str, ytr_z32, Sva, yva_z32, lam=lam, seed=SEED)
    aes_sup[lam] = m_ae
    ev = evaluar_comparables(m_ae.codificar(Str), m_ae.codificar(Sva), y_train, X_train, X_val, y_val)
    rec_mse = float(np.mean((predecir(m_ae, Sva) - Sva) ** 2))
    sup.append({"lambda": lam, "MAPE_comparables_val_%": ev["MAPE_%"], "MSE_recon_val": rec_mse, "mejor_epoca": h["mejor_epoca"]})
    with mlflow.start_run(run_name=f"Autoencoder supervisado λ={lam}"):
        mlflow.set_tags({"fase": "4.2 Autoencoder", "datos_md5": HASH_DATOS})
        mlflow.log_params({"dim_latente": DIM, "lambda": lam, "ocultas": "32,16"})
        mlflow.log_metrics({"mse_recon_val": rec_mse, "mape_val": ev["MAPE_%"]})
tabla_sup = pd.DataFrame(sup).set_index("lambda")
LAM = float(tabla_sup["MAPE_comparables_val_%"].idxmin())
ae_sup = aes_sup[LAM]
print("λ elegido en validación:", LAM)
tabla_sup.round(3)
""")
md(r"""
**Tabla 3 — Autoencoder supervisado según λ (validación).** Al subir λ el embedding le da más importancia al precio: el **error de los comparables baja** de 11.3 % (λ = 1) a **9.96 %** (λ = 5), y a cambio el error de reconstrucción sube (0.15 → 0.27). Es un intercambio lógico: el embedding "se olvida" un poco de detalles físicos que no influyen en el precio. Como nuestro objetivo de negocio es tasar, elegimos **λ = 5** (decidido con validación).
""")

md(r"""
### 4.2.3 ¿El embedding "entiende" el valor de la casa?
Si el embedding guarda información útil, una simple regresión lineal sobre el embedding debería predecir el log-precio razonablemente. Comparamos los 4 espacios: las 14 variables estandarizadas (Parte I), PCA, autoencoder normal y autoencoder supervisado (los tres últimos con 6 dimensiones).

**Qué hace esta celda:** calcula los embeddings de train/val/test en cada espacio, ajusta una regresión lineal *embedding → log-precio* en train y mide el R² en validación.
""")
code(r"""
E = {"Estandarizado (14 var.)": (Str, Sva, Ste),
     f"PCA ({DIM} dim.)": (pca.transform(Str), pca.transform(Sva), pca.transform(Ste)),
     f"Autoencoder ({DIM} dim.)": (ae.codificar(Str), ae.codificar(Sva), ae.codificar(Ste)),
     f"AE supervisado ({DIM} dim.)": (ae_sup.codificar(Str), ae_sup.codificar(Sva), ae_sup.codificar(Ste))}
r2_emb = {k: r2_score(yva_log, LinearRegression().fit(v[0], ytr_log).predict(v[1])) for k, v in E.items()}
pd.Series(r2_emb, name="R2 val (lineal: embedding → log-precio)").round(3).to_frame()
""")
md(r"""
**Tabla 4 — Información de precio contenida en cada espacio.** Una regresión lineal sobre solo 6 números explica el **85–89 %** de la variación del log-precio en cualquiera de los espacios. El autoencoder normal (0.856) guarda un poco menos información de precio que PCA (0.874) aunque reconstruye mejor la casa: **reconstruir bien no significa representar bien el valor**. El autoencoder supervisado llega a **0.892**, el más alto, incluso más que las 14 variables originales (0.888), con menos de la mitad de dimensiones.
""")

md(r"""
### 4.2.4 Visualización del espacio de embeddings
**Qué hace esta celda:** baja los embeddings (6 dimensiones) a 2 dimensiones con **t-SNE** (solo para poder dibujarlos) y colorea cada casa de train por su precio: a la izquierda el autoencoder normal, a la derecha el supervisado. También ajusta el K-Means con k = 4 de la Parte I, que la API usa para decir a qué segmento de mercado pertenece una casa. Genera la **Figura 5**.
""")
code(r"""
kmeans = KMeans(n_clusters=4, n_init=10, random_state=SEED).fit(Str)       # mismos segmentos de la Parte I
seg_tr = kmeans.labels_
orden = pd.Series(y_train.values).groupby(seg_tr).median().sort_values().index
NOMBRES_SEG = {int(k): v for k, v in zip(orden, ["Antiguas económicas", "Antiguas amplias", "Nuevas medianas", "Premium nuevas"])}

fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
for a, (nombre, modelo_ae) in zip(ax, [("Autoencoder normal (solo reconstrucción)", ae), (f"Autoencoder supervisado (λ={LAM})", ae_sup)]):
    Z2 = TSNE(n_components=2, perplexity=30, random_state=SEED, init="pca").fit_transform(modelo_ae.codificar(Str))
    sc = a.scatter(Z2[:, 0], Z2[:, 1], c=ytr_log, s=7, cmap="viridis")
    a.set_title(nombre); a.set_xticks([]); a.set_yticks([])
plt.colorbar(sc, ax=ax, label="log(precio de venta)")
plt.savefig(FIG_DIR / "pii_05_embedding_tsne.png", bbox_inches="tight")
plt.show()
print("Segmentos K-Means:", {NOMBRES_SEG[k]: int((seg_tr == k).sum()) for k in NOMBRES_SEG})
""")
md(r"""
**Figura 5 — Espacio de embeddings (t-SNE) coloreado por precio.** Cada punto es una casa de train. En el autoencoder **normal** (izquierda) se forman "islas" separadas: agrupa casas por tipo físico (por ejemplo, con o sin sótano, de uno o dos pisos), y dentro de cada isla hay casas de precios muy distintos. En el autoencoder **supervisado** (derecha) el espacio se ordena como un **degradado de precio**: casas baratas (azul) a la izquierda y caras (amarillo) a la derecha. Eso es justamente lo que buscábamos: que estar cerca en el embedding signifique tener un valor parecido, para que los comparables sean útiles para tasar. Los segmentos de K-Means (639 antiguas económicas, 450 antiguas amplias, 411 nuevas medianas y 255 premium nuevas) son los mismos de la Parte I.
""")

# --------------------------------------------------------------------------------
md(r"""
## 4.3 Recuperación de propiedades similares (búsqueda vectorial)
Este es el corazón del foco MLOps *"tasación + propiedades similares"*. Es la versión para datos tabulares de la **recuperación semántica**: en vez de buscar textos parecidos, buscamos **casas parecidas** en el espacio de embeddings.

**Cómo funciona:**
1. Guardamos el embedding de cada casa vendida en un **índice vectorial** (`NearestNeighbors` de scikit-learn, distancia euclídea; con 2 300 casas no hace falta FAISS).
2. Llega una casa nueva → calculamos su embedding → pedimos los **k = 5 vecinos** más cercanos.
3. Devolvemos esas casas con su precio real. La **mediana** de sus precios es una segunda tasación, independiente del Lasso/MLP, y fácil de explicar a un cliente.

**¿Cómo medimos si los comparables son buenos?**
- **MAPE de los comparables:** qué tan cerca está la mediana de los 5 precios del precio real de la casa consultada.
- **% mismo barrio:** cuántos de los 5 vecinos son del mismo barrio. El barrio **no** entró al embedding, así que si coincide, el espacio capturó algo real del mercado.
- **Diferencia de año de construcción y de área** con los vecinos (comparables creíbles para un perito).

**Qué hace esta celda:** usa `evaluar_comparables()` (definida en 4.2.2) con los 4 espacios: construye un índice con las casas de **train** y usa las casas de **validación** como consultas.
""")
code(r"""
tabla_comp_val = pd.DataFrame({k: evaluar_comparables(v[0], v[1], y_train, X_train, X_val, y_val) for k, v in E.items()}).T
tabla_comp_val.to_csv(REPORTS_DIR / "pii_tabla_comparables_val.csv")
for k, fila in tabla_comp_val.iterrows():
    with mlflow.start_run(run_name=f"Comparables k=5 · {k}"):
        mlflow.set_tags({"fase": "4.3 Recuperación", "datos_md5": HASH_DATOS})
        mlflow.log_params({"espacio": k, "k": 5})
        mlflow.log_metrics({"mape_val": fila["MAPE_%"], "pct_mismo_barrio": fila["%_mismo_barrio"]})
tabla_comp_val.round(2)
""")
md(r"""
**Tabla 5 — Calidad de los comparables según el espacio de búsqueda (validación).** - El **autoencoder supervisado** es el único espacio que baja del 10.2 % de la Parte I: **9.96 %** en validación. El autoencoder normal es el peor (12.5 %), por lo mismo que vimos en la Figura 5.
- El precio de esa mejora: los vecinos del AE supervisado se parecen un poco **menos** en barrio (28 % vs 33 %) y en año de construcción (11 años de diferencia vs 8). Es decir, el espacio supervisado busca "casas que valen parecido" más que "casas físicamente idénticas".
- Para un perito esto es un punto a discutir: por eso la API devuelve los comparables **con** su barrio, año y área, para que el usuario juzgue si son creíbles.
- Elegimos el espacio con menor MAPE en validación: **AE supervisado**.
""")

md(r"""
**Qué hace esta celda:** prueba cuántos comparables conviene devolver (k = 3 a 15) en el espacio elegido, usando validación. Genera la **Figura 6**.
""")
code(r"""
ESPACIO = tabla_comp_val["MAPE_%"].idxmin()
ks = [3, 5, 7, 10, 15]
mape_k = {nombre: [evaluar_comparables(v[0], v[1], y_train, X_train, X_val, y_val, k=k)["MAPE_%"] for k in ks]
          for nombre, v in E.items()}
plt.figure(figsize=(6.5, 3.5))
for nombre, vals in mape_k.items():
    plt.plot(ks, vals, marker="o", label=nombre)
plt.axhline(10.2, color="red", ls="--", lw=1, label="criterio C4 (10.2 %, Parte I)")
plt.xlabel("k (número de comparables)"); plt.ylabel("MAPE validación (%)"); plt.legend(fontsize=8)
plt.title("Error de la tasación por comparables según k")
savefig("pii_06_comparables_k")
plt.show()
print("Espacio con menor MAPE en validación (k=5):", ESPACIO)
""")
md(r"""
**Figura 6 — MAPE de los comparables según k.** En todos los espacios el error baja al pasar de 3 a 5–7 comparables y después se estabiliza: con muy pocos vecinos la mediana es inestable, y con muchos se empiezan a mezclar casas menos parecidas. El AE supervisado (rojo) es el mejor para **cualquier k** y queda bajo el criterio C4 desde k = 5. Usamos **k = 5** por defecto: es lo que un tasador suele presentar y ya cumple el criterio (la API permite pedir hasta 20).
""")

# --------------------------------------------------------------------------------
md(r"""
## 4.4 Tracking de experimentos con MLflow
Todo lo que entrenamos arriba quedó registrado en **MLflow** (base de datos local `mlflow.db`): parámetros, métricas, fecha y la huella (hash) de los datos. Esto responde a la pregunta del docente *"¿cómo sabemos qué experimento produjo qué resultado?"*.

**Qué hace esta celda:** consulta MLflow y muestra todas las corridas registradas en este notebook (Tabla 6). Para verlas en la interfaz gráfica: abrir una terminal en la raíz del repositorio y ejecutar `mlflow ui --backend-store-uri sqlite:///mlflow.db` → http://127.0.0.1:5000
""")
code(r"""
runs = mlflow.search_runs(experiment_names=["PII_Ames_tasacion"])
cols = ["tags.mlflow.runName", "tags.fase", "metrics.rmse_log_val", "metrics.mape_val", "metrics.mse_recon_val",
        "metrics.pct_mismo_barrio", "start_time"]
vista = runs[[c for c in cols if c in runs.columns]].rename(columns=lambda c: c.split(".")[-1])
print("Corridas registradas:", len(runs))
vista.sort_values("start_time").tail(20).round(4)
""")
md(r"""
**Tabla 6 — Corridas registradas en MLflow.** Cada vez que se ejecuta el notebook se agregan corridas nuevas (no se borran las anteriores), así queda la historia completa de los experimentos.
""")

# =====================================================================================
md(r"""
# 5. Evaluación
Ahora sí, **una sola vez**, medimos todo en el conjunto de **test** (585 casas que ningún modelo vio ni se usaron para decidir nada). Las decisiones (mejor MLP, peso de la combinación, dimensión del embedding, espacio de búsqueda) ya se tomaron con validación.

## 5.1 Tabla final de modelos en test
**Qué hace esta celda:** calcula las métricas en test para Lasso, MLP (ensamble de 5 semillas), la combinación y la tasación por comparables. Agrega las filas del baseline y del AutoML de la Parte I (leídas de `reports/tabla_final_test.csv`, misma partición). Genera la **Tabla 7** y la **Figura 7**.
""")
code(r"""
p_lasso_te = lasso.predict(Xte)
p_mlp_te = np.expm1(mlp_ensamble_log(Xte))
p_comb_te = np.expm1((1 - w_opt) * np.log1p(p_lasso_te) + w_opt * np.log1p(p_mlp_te))
p_final_te = np.expm1((1 - PESO_MLP) * np.log1p(p_lasso_te) + PESO_MLP * np.log1p(p_mlp_te))

t0 = time.time(); _ = mlp_ensamble_log(Xte); t_inf_mlp = (time.time() - t0) / len(Xte) * 1000
filas = {
    "Lasso (Parte I, reentrenado)": metricas(y_test, p_lasso_te),
    f"MLP {MEJOR_MLP} (ensamble 5 semillas)": metricas(y_test, p_mlp_te),
    f"Combinación Lasso+MLP (w={w_opt})": metricas(y_test, p_comb_te),
}
e_tr, e_va, e_te = E[ESPACIO]
nn_test = NearestNeighbors(n_neighbors=5).fit(np.vstack([e_tr, e_va]))       # índice con train+val (casas con precio conocido)
_, idx_te = nn_test.kneighbors(e_te)
precio_comp_te = np.median(np.concatenate([y_train.values, y_val.values])[idx_te], axis=1)
filas[f"5 comparables · {ESPACIO}"] = metricas(y_test, precio_comp_te)

previa = pd.read_csv(REPORTS_DIR / "tabla_final_test.csv", index_col=0)
previa.index = [i + " [Parte I]" for i in previa.index]
tabla_test = pd.concat([previa.rename(columns={"MAE_USD": "MAE_USD"}), pd.DataFrame(filas).T])
tabla_test = tabla_test.loc[[i for i in tabla_test.index if "Lasso (elegido)" not in i]]
tabla_test.to_csv(REPORTS_DIR / "pii_tabla_final_test.csv")
tabla_test.round(4)
""")
md(r"""
**Tabla 7 — Resultados en test (585 casas).** - **El ensamble Lasso + MLP es el mejor modelo en RMSE log (0.108) y R² (0.949)**, con MAPE de **7.56 %** (error medio de ~12 200 USD). Le gana al Lasso reentrenado (0.110) y al AutoML de la Parte I (0.111).
- El MLP solo (ensamble de 5 redes) tiene el MAE más bajo (12 106 USD) pero un RMSE log algo mayor: se equivoca menos en promedio pero tiene algunos errores grandes.
- Las diferencias entre los cuatro mejores modelos son **pequeñas** (menos de 0.4 puntos de MAPE). Lo honesto es decir que el Deep Learning **iguala y mejora un poco** a los modelos clásicos, no que los supera por mucho.
- La tasación por **comparables del AE supervisado** baja de 10.2 % (Parte I) a **9.47 %**. Es menos precisa que el modelo, pero es explicable: "estas 5 casas parecidas se vendieron en tanto".
- Nota: el Lasso reentrenado da 0.110 en vez de 0.1075 de la Parte I porque ahora usamos matrices en `float32` (para PyTorch); la diferencia es mínima.
""")
code(r"""
orden_plot = tabla_test.sort_values("RMSE_log")
colores = ["#c0392b" if "comparables" in i else ("#7f8c8d" if "Parte I" in i else "#1f4e79") for i in orden_plot.index]
plt.figure(figsize=(8, 4))
plt.barh(orden_plot.index, orden_plot["MAPE_%"], color=colores)
for i, v in enumerate(orden_plot["MAPE_%"]):
    plt.text(v + 0.1, i, f"{v:.1f} %", va="center", fontsize=8)
plt.axvline(10, color="red", ls="--", lw=1); plt.xlabel("MAPE en test (%) — menor es mejor")
plt.title("Comparación final en test, ordenada por RMSE log\n(gris = Parte I, azul = Parte II, rojo = solo comparables)")
plt.gca().invert_yaxis()
savefig("pii_07_comparacion_final")
plt.show()
""")
md(r"""
**Figura 7 — MAPE en test de todos los enfoques.** Las barras están ordenadas por RMSE log (el mejor arriba). Los modelos de la Parte II (azul) quedan arriba junto al AutoML, todos alrededor de 7.5–7.9 %, muy lejos del baseline (14.4 %). Las dos barras rojas son tasaciones solo por comparables: la nueva (AE supervisado) cruza por debajo de la línea roja del 10 %, la de la Parte I no.
""")

md(r"""
## 5.2 Análisis de errores: ¿dónde se equivoca cada modelo?
**Qué hace esta celda:** divide las casas de test en 5 grupos por precio (Q1 = las más baratas) y calcula el MAPE y el **sesgo** (error promedio en log: negativo = el modelo **sobreestima**) para el Lasso y el MLP. Genera la **Figura 8**.
""")
code(r"""
q = pd.qcut(y_test.values, 5, labels=["Q1 baratas", "Q2", "Q3", "Q4", "Q5 caras"])
def por_quintil(pred):
    err = np.log1p(y_test.values) - np.log1p(pred)
    return pd.DataFrame({"MAPE_%": 100 * np.abs(pred - y_test.values) / y_test.values, "sesgo_log": err}).groupby(q).mean()
eq = pd.concat({"Lasso": por_quintil(p_lasso_te), "MLP": por_quintil(p_mlp_te)}, axis=1)

fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
eq.xs("MAPE_%", axis=1, level=1).plot.bar(ax=ax[0], color=["#7f8c8d", "#1f4e79"], rot=0)
ax[0].set_title("MAPE por quintil de precio (test)"); ax[0].set_ylabel("%")
eq.xs("sesgo_log", axis=1, level=1).plot.bar(ax=ax[1], color=["#7f8c8d", "#1f4e79"], rot=0)
ax[1].axhline(0, color="black", lw=0.8); ax[1].set_title("Sesgo (negativo = sobreestima)")
savefig("pii_08_errores_quintil")
plt.show()
eq.round(3)
""")
md(r"""
**Figura 8 / Tabla 8 — Error por rango de precio.** - Igual que en la Parte I, las **casas baratas (Q1)** son las difíciles: 12.6 % de error con Lasso y **14.3 % con el MLP**. En el resto de quintiles el MLP es mejor que el Lasso (por ejemplo Q4: 5.4 % vs 6.9 %).
- El sesgo en Q1 es negativo en ambos (−0.028 y −0.038): los modelos **sobreestiman** las casas baratas, y el MLP lo hace más. Esto importa para el negocio: un comprador de pocos recursos podría pagar de más si confía ciegamente en el sistema.
- Esto también explica por qué combinar ayuda: el Lasso compensa al MLP en Q1 y el MLP compensa al Lasso en Q2–Q4.
""")

md(r"""
**Qué hace esta celda:** gráfico de precio real vs predicho del modelo de producción y los barrios donde más se equivoca. Genera la **Figura 9**.
""")
code(r"""
err_pct = 100 * np.abs(p_final_te - y_test.values) / y_test.values
fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
ax[0].scatter(y_test / 1000, p_final_te / 1000, s=8, alpha=0.6, color="#1f4e79")
lim = [0, max(y_test.max(), p_final_te.max()) / 1000]
ax[0].plot(lim, lim, "r--", lw=1); ax[0].set_xlabel("precio real (miles USD)"); ax[0].set_ylabel("predicho (miles USD)")
ax[0].set_title(f"{NOMBRE_FINAL}: real vs predicho (test)")
barrios = pd.Series(err_pct).groupby(X_test["Neighborhood"].values).agg(["mean", "size"])
barrios = barrios[barrios["size"] >= 8].sort_values("mean", ascending=False).head(8)
ax[1].barh(barrios.index, barrios["mean"], color="#1f4e79"); ax[1].invert_yaxis()
ax[1].set_xlabel("MAPE (%)"); ax[1].set_title("Barrios con más error (≥ 8 casas en test)")
savefig("pii_09_real_vs_predicho")
plt.show()
""")
md(r"""
**Figura 9 — Precio real vs predicho y barrios con más error.** A la izquierda los puntos siguen bien la diagonal roja (predicción perfecta) hasta ~450 000 USD; arriba de eso hay pocas casas y el modelo tiende a **subestimar** las más caras. A la derecha, los barrios con más error son **Edwards, IDOTRR y OldTown** (11–13 %), los mismos que en la Parte I: son barrios antiguos con casas muy heterogéneas y algunas ventas fuera de mercado. Esto es una limitación conocida que el sistema debería comunicar (por ejemplo, mostrando un intervalo más ancho en esos barrios).
""")

md(r"""
## 5.3 Intervalo de confianza del 80 %
Un tasador no da solo un número: da un rango. Calculamos el intervalo con los **residuos de validación** del modelo de producción (percentiles 10 y 90 del error en log) y comprobamos en test si de verdad contiene al ~80 % de las casas (criterio C5).

**Qué hace esta celda:** calcula los percentiles y la cobertura en test.
""")
code(r"""
p_final_va_log = (1 - PESO_MLP) * p_lasso_va + PESO_MLP * p_mlp_va
res_val = yva_log - p_final_va_log
Q_LO, Q_HI = np.quantile(res_val, [0.10, 0.90])
lo, hi = np.expm1(np.log1p(p_final_te) + Q_LO), np.expm1(np.log1p(p_final_te) + Q_HI)
cobertura = np.mean((y_test.values >= lo) & (y_test.values <= hi))
print(f"Intervalo 80 %: [{np.expm1(Q_LO)*100:+.1f} %, {np.expm1(Q_HI)*100:+.1f} %] alrededor del precio estimado")
print(f"Cobertura real en test: {cobertura:.1%}")
""")

md(r"""
## 5.4 ¿Cumplimos los criterios de éxito?
**Qué hace esta celda:** junta todos los resultados en la tabla de criterios definida en la sección 1.6. (C6 y C7 se completan en la sección 6, cuando probamos la API y el monitoreo.)
""")
code(r"""
m_final_te = metricas(y_test, p_final_te)
mlp_val = tabla_mlp.loc[MEJOR_MLP, "RMSE_log_val"]
comp_test = filas[f"5 comparables · {ESPACIO}"]["MAPE_%"]
criterios = pd.DataFrame([
    ["C1", "MLP competitivo (RMSE log val ≤ 0.121)", f"{mlp_val:.4f}", mlp_val <= 0.121],
    ["C2", "Cambiar modelo solo si mejora ≥ 2 % en val", f"mejora {mejora:.1%} → {NOMBRE_FINAL}", True],
    ["C3", "MAPE test del modelo en producción < 10 %", f"{m_final_te['MAPE_%']:.2f} %", m_final_te["MAPE_%"] < 10],
    ["C4", "MAPE comparables ≤ 10.2 %", f"{comp_test:.2f} %", comp_test <= 10.2],
    ["C5", "Cobertura intervalo 80 % entre 75 y 85 %", f"{cobertura:.1%}", 0.75 <= cobertura <= 0.85],
], columns=["#", "Criterio", "Resultado", "¿Cumple?"])
criterios
""")
md(r"""
**Tabla 9 — Criterios de éxito (parte 1).** Cumplimos **C1 a C5**. El intervalo del 80 % va de **−9.9 % a +12.3 %** alrededor del precio estimado y en test contiene al **80.2 %** de las casas, así que es "honesto": cuando decimos 80 %, es 80 %. Es asimétrico (más margen hacia arriba) porque los errores grandes suelen ser casas que se vendieron más caro de lo esperado.
""")

# =====================================================================================
md(r"""
# 6. Despliegue (fase nueva de la Parte II)
`Guardar artefactos → Versionar → Servir (API) → Demo → Monitorear → Política de actualización`

## 6.1 Guardar los artefactos del sistema
**Qué hace esta celda:** guarda en `models/pii/` todo lo que la API necesita:
| Archivo | Qué es |
|---|---|
| `preprocess.joblib` | Pipeline de preparación (ajustado con train) |
| `lasso.joblib` | Lasso de la Parte I reentrenado |
| `mlp_0.pt` … `mlp_4.pt` | Pesos de las 5 redes MLP del ensamble (una por semilla) |
| `autoencoder.pt` | Pesos del autoencoder elegido para los comparables (embedding de 6 dimensiones) |
| `indice_comparables.joblib` | Índice vectorial + tabla de casas de referencia (train+val) + K-Means de segmentos |
| `modelo_final.json` | "Ficha" del modelo: versión, pesos, intervalo, métricas, hash de los datos |

Para el índice de la API usamos **train + validación** (2 340 casas con precio conocido), así hay más comparables disponibles.
""")
code(r"""
from datetime import date
TIPO_ESPACIO = ("autoencoder" if "AE supervisado" in ESPACIO else "pca" if "PCA" in ESPACIO
                else "autoencoder_normal" if "Autoencoder" in ESPACIO else "estandarizado")
ae_prod = ae_sup if "AE supervisado" in ESPACIO else ae
if TIPO_ESPACIO == "autoencoder_normal":
    TIPO_ESPACIO = "autoencoder"
X_ref = pd.concat([X_train, X_val]); y_ref = pd.concat([y_train, y_val])
S_ref = prep_estructural.transform(features_estructurales(X_ref)).astype(np.float32)
E_ref = {"autoencoder": ae_prod.codificar, "pca": pca.transform, "estandarizado": lambda z: z}[TIPO_ESPACIO](S_ref)
indice = NearestNeighbors(n_neighbors=5).fit(E_ref)
COLS_REF = ["Neighborhood", "House Style", "Gr Liv Area", "Overall Qual", "Year Built", "TotRms AbvGrd",
            "Garage Cars", "Yr Sold"]
referencia = X_ref[COLS_REF].copy(); referencia["SalePrice"] = y_ref.values
referencia = referencia.reset_index(drop=True)

plantilla = X_train.iloc[[0]].copy()                       # casa "típica": mediana / moda de train
for c in X_train.columns:
    plantilla[c] = X_train[c].median() if pd.api.types.is_numeric_dtype(X_train[c]) else X_train[c].mode()[0]

joblib.dump(preprocess, PII_DIR / "preprocess.joblib")
joblib.dump(lasso, PII_DIR / "lasso.joblib")
for f in PII_DIR.glob("mlp*.pt"):
    f.unlink()                                             # borrar pesos de ejecuciones anteriores
ARCHIVOS_MLP = []
for i, red in enumerate(redes_semillas):                   # el ensamble completo (5 redes)
    torch.save(red.state_dict(), PII_DIR / f"mlp_{i}.pt"); ARCHIVOS_MLP.append(f"mlp_{i}.pt")
torch.save(ae_prod.state_dict(), PII_DIR / "autoencoder.pt")
joblib.dump({"prep_estructural": prep_estructural, "indice": indice, "referencia": referencia, "kmeans": kmeans, "pca": pca,
             "nombres_segmento": NOMBRES_SEG, "plantilla": plantilla}, PII_DIR / "indice_comparables.joblib")

ficha = {
    "nombre": NOMBRE_FINAL, "version": "2.0.0", "fecha": str(date.today()), "datos_md5": HASH_DATOS,
    "peso_mlp": PESO_MLP, "intervalo_80_log": [float(Q_LO), float(Q_HI)],
    "espacio_comparables": TIPO_ESPACIO, "lambda_autoencoder": LAM,
    "mlp": {"n_entrada": int(Xtr.shape[1]), "capas": cfg_best["capas"], "dropout": cfg_best["dropout"], "archivos": ARCHIVOS_MLP,
            "y_mean": float(Y_MEAN), "y_std": float(Y_STD)},
    "autoencoder": {"n_entrada": int(Str.shape[1]), "dim_latente": DIM, "ocultas": [32, 16]},
    "metricas_test": {k: float(v) for k, v in m_final_te.items()},
    "comparables_test_mape": float(comp_test), "cobertura_intervalo_test": float(cobertura),
    "versiones": {"python": platform.python_version(), "sklearn": sklearn.__version__, "torch": torch.__version__},
}
(PII_DIR / "modelo_final.json").write_text(json.dumps(ficha, indent=2, ensure_ascii=False), encoding="utf-8")
for f in sorted(PII_DIR.iterdir()):
    print(f"{f.name:28s} {f.stat().st_size/1024:8.1f} KB")
""")

md(r"""
## 6.2 Versionado: registro de modelos
**Qué hace esta celda:** mantiene un **registro de versiones** (`models/registro_modelos.json`) con cada versión que pasó a producción, sus métricas y el hash de los datos. También registra los archivos del modelo como una corrida "producción" en MLflow. Así, si mañana la v2 falla, sabemos exactamente qué había en la v1 y podemos volver atrás (*rollback*).
""")
code(r"""
registro_path = MODELS_DIR / "registro_modelos.json"
registro = [
    {"version": "1.0.0", "modelo": "Lasso (Parte I / EC2)", "estado": "archivado", "datos_md5": HASH_DATOS,
     "rmse_log_test": 0.1075, "mape_test": 7.77, "artefacto": "models/modelo_elegido.joblib"},
    {"version": ficha["version"], "modelo": NOMBRE_FINAL + " + comparables (autoencoder)", "estado": "producción",
     "datos_md5": HASH_DATOS, "rmse_log_test": round(m_final_te["RMSE_log"], 4), "mape_test": round(m_final_te["MAPE_%"], 2),
     "artefacto": "models/pii/"},
]
registro_path.write_text(json.dumps(registro, indent=2, ensure_ascii=False), encoding="utf-8")

with mlflow.start_run(run_name=f"PRODUCCIÓN v{ficha['version']}"):
    mlflow.set_tags({"fase": "6 Despliegue", "datos_md5": HASH_DATOS, "estado": "producción"})
    mlflow.log_params({"modelo": NOMBRE_FINAL, "peso_mlp": PESO_MLP, "dim_embedding": DIM, "espacio_comparables": ESPACIO})
    mlflow.log_metrics({"rmse_log_test": m_final_te["RMSE_log"], "mape_test": m_final_te["MAPE_%"],
                        "cobertura_80_test": cobertura, "mape_comparables_test": comp_test})
    mlflow.log_artifacts(str(PII_DIR), artifact_path="modelo")
pd.DataFrame(registro)
""")

md(r"""
## 6.3 Servicio de inferencia (API con FastAPI)
El código está en `src/api.py` y usa la clase `TasadorAmes` de `src/sistema.py`. Endpoints:
| Método | Ruta | Qué devuelve |
|---|---|---|
| GET | `/health` | Estado del servicio y versión del modelo |
| POST | `/tasar` | Precio estimado + intervalo 80 % + segmento de mercado |
| POST | `/similares?k=5` | Las k casas más parecidas con su precio de venta |
| GET | `/` | Página web de demo |
| GET | `/docs` | Documentación automática (Swagger) |

La entrada se **valida** con Pydantic (por ejemplo, área entre 300 y 4 000 ft², calidad entre 1 y 10): si alguien manda datos imposibles, la API responde error 422 en vez de inventar un precio. Los campos que no se envían se rellenan con la casa típica de train.

**Qué hace esta celda:** levanta la API dentro del notebook con `TestClient` (sin abrir un servidor) y hace las mismas consultas que haría un usuario. Medimos la latencia (criterio C6).
""")
code(r"""
from fastapi.testclient import TestClient
import importlib, src.sistema, src.api
importlib.reload(src.sistema); importlib.reload(src.api)
cliente = TestClient(src.api.app)

print("GET /health ->", cliente.get("/health").json())
casa = {"barrio": "CollgCr", "area_habitable": 1800, "calidad_general": 7, "anio_construccion": 2003,
        "area_sotano": 900, "area_segundo_piso": 800, "garaje_autos": 2, "banos_completos": 2, "calidad_cocina": "Gd"}
r = cliente.post("/tasar", json=casa).json()
print("POST /tasar  ->", json.dumps(r, ensure_ascii=False))
lat = [cliente.post("/tasar", json=casa).json()["latencia_ms"] for _ in range(30)]
LATENCIA_MS = float(np.median(lat))
print(f"Latencia mediana en 30 consultas: {LATENCIA_MS:.1f} ms")
print("Datos inválidos (área 9000) -> código", cliente.post("/tasar", json={**casa, "area_habitable": 9000}).status_code)
""")
md(r"""
**Interpretación:** la API responde correctamente: para la casa de ejemplo (CollgCr, 1 800 ft², calidad 7, construida en 2003) estima unos **185 000 USD** con intervalo de ~167 000 a ~208 000 USD y la clasifica como "Nuevas medianas". La latencia mediana es de **~47 ms** (criterio C6: < 200 ms), incluso cargando 5 redes + Lasso. Cuando le mandamos un dato imposible (9 000 ft²) responde **error 422** en lugar de inventar un precio: el modelo solo es válido hasta 4 000 ft².
""")

md(r"""
## 6.4 Demo del sistema integrado: tasación + propiedades similares
**Qué hace esta celda:** consulta `/similares` para la misma casa y muestra los comparables como los vería un tasador (Tabla 10).

**Para la demo en vivo** (defensa), desde la raíz del repositorio:
```
uvicorn src.api:app --port 8000
```
y abrir http://127.0.0.1:8000 (formulario) o http://127.0.0.1:8000/docs (Swagger).
""")
code(r"""
s = cliente.post("/similares?k=6", json=casa).json()
print(f"Precio estimado por el modelo: {r['precio_estimado']:,.0f} USD | mediana de los comparables: {s['precio_mediano_comparables']:,.0f} USD")
pd.DataFrame(s["comparables"])
""")
md(r"""
**Tabla 10 — Comparables devueltos por el sistema para una casa de ejemplo.** Para la casa de ejemplo, los 6 comparables son casas de **2 pisos de ~1 450–1 770 ft², calidad 6–8 y garaje para 2 autos**, vendidas entre 164 000 y 215 000 USD; la mediana (≈ 173 000 USD) está cerca de la estimación del modelo (≈ 185 000 USD) y ambas dentro del intervalo. La columna `distancia` indica qué tan parecida es cada casa en el espacio del embedding (menor = más parecida). Se nota lo que vimos en la Tabla 5: el comparable de OldTown es de 1910, físicamente distinto pero de valor parecido; por eso mostramos el año para que el tasador pueda descartarlo si quiere.
""")

md(r"""
### 6.4.1 Pruebas automáticas (pytest)
Reutilizamos la idea de las 14 pruebas de la Parte I pero ahora sobre el **sistema servido** (`tests/test_sistema.py`): reproducibilidad, validación de entradas, robustez a datos faltantes, sentido económico (más área o calidad → más precio; más antigüedad → menos) y formato de los comparables.

**Qué hace esta celda:** ejecuta `pytest` y muestra el resumen.
""")
code(r"""
res = subprocess.run([sys.executable, "-m", "pytest", "-q", "tests"], cwd=ROOT, capture_output=True, text=True)
print(res.stdout[-1500:])
""")

md(r"""
## 6.5 Monitoreo: ¿qué pasa cuando cambia el mercado?
En producción las casas nuevas no tienen precio todavía, así que vigilamos dos cosas:
1. **Drift de datos (sin precio):** ¿las casas que llegan se parecen a las de entrenamiento? Usamos el **PSI** (*Population Stability Index*) por variable y también sobre las predicciones. Regla de la industria: PSI < 0.10 estable · 0.10–0.25 vigilar · > 0.25 alerta.
2. **Error real (cuando se conoce el precio de venta):** MAPE por periodo.

**Nota:** el dataset termina en julio de 2010, así que el trimestre 2010-T3 tiene solo 8 ventas; lo excluimos porque con tan pocas casas el PSI no es confiable (regla: mínimo 30 ventas por periodo).

**Simulación:** hacemos de cuenta que el sistema se entrenó a fines de **2008** (con las ventas 2006–2008) y que "llegan" las ventas de **2009 y 2010** trimestre por trimestre. Para la simulación usamos el Lasso (entrena en 1 segundo) con el mismo pipeline.

**Qué hace esta celda:** entrena el modelo "de 2008", calcula PSI y MAPE para cada trimestre de 2009–2010. Genera la **Figura 10**.
""")
code(r"""
df_t = df.copy()
df_t["periodo"] = df_t["Yr Sold"].astype(str) + "-T" + ((df_t["Mo Sold"] - 1) // 3 + 1).astype(str)
hist_df, nuevo_df = df_t[df_t["Yr Sold"] <= 2008], df_t[df_t["Yr Sold"] >= 2009]
Xh = hist_df.drop(columns=["SalePrice", "periodo"])
prep_m = sklearn.clone(preprocess).fit(Xh)
mod_2008 = TransformedTargetRegressor(Lasso(alpha=CFG_I["tuned_params"]["Lasso"]["alpha"], max_iter=50000),
                                      func=np.log1p, inverse_func=np.expm1).fit(prep_m.transform(Xh), hist_df["SalePrice"])
fe_h = AmesFeatures().transform(Xh)
pred_ref = np.log1p(mod_2008.predict(prep_m.transform(Xh)))
VIGILAR = ["Gr Liv Area", "Overall Qual", "HouseAge", "TotalSF", "Lot Area"]

filas_mon = []
for per, g in nuevo_df.groupby("periodo"):
    if len(g) < 30:            # con muy pocas ventas el PSI no es confiable (2010-T3 solo tiene 8)
        continue
    Xg = g.drop(columns=["SalePrice", "periodo"]); fe_g = AmesFeatures().transform(Xg)
    pg = mod_2008.predict(prep_m.transform(Xg))
    fila = {"periodo": per, "ventas": len(g), "MAPE_%": metricas(g["SalePrice"], pg)["MAPE_%"],
            "sesgo_%": 100 * np.median((pg - g["SalePrice"]) / g["SalePrice"]),
            "PSI_predicciones": psi(pred_ref, np.log1p(pg))}
    fila.update({f"PSI {v}": psi(fe_h[v], fe_g[v]) for v in VIGILAR})
    filas_mon.append(fila)
mon = pd.DataFrame(filas_mon).set_index("periodo")
mape_hist = metricas(hist_df["SalePrice"], mod_2008.predict(prep_m.transform(Xh)))["MAPE_%"]
mon.to_csv(REPORTS_DIR / "pii_tabla_monitoreo.csv")

fig, ax = plt.subplots(1, 2, figsize=(12, 3.9))
ax[0].plot(mon.index, mon["MAPE_%"], marker="o", color="#1f4e79", label="MAPE del trimestre")
ax[0].axhline(mape_hist, color="gray", ls=":", label=f"MAPE en datos de entrenamiento ({mape_hist:.1f} %)")
ax[0].axhline(10, color="red", ls="--", lw=1, label="umbral de alerta (10 %)")
ax[0].set_title("Error real por trimestre (modelo entrenado con 2006–2008)"); ax[0].legend(fontsize=8)
psi_cols = ["PSI_predicciones"] + [f"PSI {v}" for v in VIGILAR]
for c in psi_cols:
    ax[1].plot(mon.index, mon[c], marker=".", label=c.replace("PSI ", ""))
ax[1].axhline(0.10, color="orange", ls="--", lw=1); ax[1].axhline(0.25, color="red", ls="--", lw=1)
ax[1].set_title("Drift de datos (PSI) por trimestre"); ax[1].legend(fontsize=7, ncol=2)
for a in ax: a.tick_params(axis="x", rotation=45)
savefig("pii_10_monitoreo")
plt.show()
mon.round(3)
""")
md(r"""
**Figura 10 / Tabla 11 — Monitoreo simulado 2009–2010.** - **Error real (izquierda):** el modelo entrenado con 2006–2008 tenía 7.4 % de error en sus datos, pero en las ventas nuevas el MAPE **sube trimestre a trimestre**: 8.0 % → 8.4 % → 9.4 % → 9.7 % y en **2010-T2 pasa el umbral del 10 % (10.6 %)**. Es la señal de que el modelo se está volviendo viejo.
- **Drift de datos (derecha):** `HouseAge` (antigüedad) es la variable que más se mueve: PSI 0.41 en 2009-T1 (alerta) y luego 0.21–0.24 (vigilar). Tiene sentido: cada año todas las casas son un año más viejas y en 2009–2010 se vendieron pocas casas nuevas por la crisis. `Gr Liv Area`, `TotalSF` y `Lot Area` tienen PSI entre 0.10 y 0.15 en algunos trimestres (vigilar). `Overall Qual` y las predicciones se mantienen estables (< 0.10).
- **Lección:** el drift en las variables aparece **antes** que el aumento del error (desde 2009-T1), así que sirve como alarma temprana cuando todavía no se conocen los precios reales.
""")

md(r"""
**Qué hace esta celda:** comprueba si **reentrenar** ayuda. Compara, para las ventas de 2010, el modelo "viejo" (2006–2008) contra uno reentrenado con 2006–2009. Esto es lo que haría la política de actualización.
""")
code(r"""
ventas_2010 = df_t[df_t["Yr Sold"] == 2010]; X2010 = ventas_2010.drop(columns=["SalePrice", "periodo"])
hasta_2009 = df_t[df_t["Yr Sold"] <= 2009]; X09 = hasta_2009.drop(columns=["SalePrice", "periodo"])
prep_09 = sklearn.clone(preprocess).fit(X09)
mod_2009 = TransformedTargetRegressor(Lasso(alpha=CFG_I["tuned_params"]["Lasso"]["alpha"], max_iter=50000),
                                      func=np.log1p, inverse_func=np.expm1).fit(prep_09.transform(X09), hasta_2009["SalePrice"])
m_viejo = metricas(ventas_2010["SalePrice"], mod_2008.predict(prep_m.transform(X2010)))
m_nuevo = metricas(ventas_2010["SalePrice"], mod_2009.predict(prep_09.transform(X2010)))
reent = pd.DataFrame({"Modelo 2006–2008 (sin reentrenar)": m_viejo, "Modelo 2006–2009 (reentrenado)": m_nuevo}).T
reent.round(4)
""")
md(r"""
**Interpretación:** sorprendentemente, reentrenar con 2009 incluido **casi no mejora** el error en 2010 (10.35 % → 10.30 %). Esto nos dice que el aumento del error **no** se debe solo a que el modelo "olvidó" el mercado: 2010 tiene pocas ventas y más casas atípicas, y con un modelo lineal agregar un año más de datos no cambia mucho. Por eso la política de actualización no puede ser solo "reentrenar cuando suba el error": también hay que **revisar los datos** (¿hay más ventas atípicas?, ¿cambió el tipo de casas?) y probar si otro modelo o nuevas variables ayudan. Es una conclusión honesta de la simulación.
""")

md(r"""
## 6.6 Política de actualización
Con lo observado en la simulación definimos estas reglas (Tabla 12):

| Señal | Cómo se mide | Umbral | Acción |
|---|---|---|---|
| Drift en variables de entrada | PSI de `Gr Liv Area`, `Overall Qual`, `HouseAge`, `TotalSF`, `Lot Area` vs train | > 0.25 en alguna, o > 0.10 en 2 trimestres seguidos | Revisar datos; si persiste → reentrenar |
| Drift en las predicciones | PSI del log-precio predicho | > 0.10 | Investigar (¿cambió el tipo de casas que se consultan?) |
| Error real | MAPE trimestral con las ventas cerradas | > 10 % en un trimestre | **Reentrenar** con los datos más recientes |
| Sesgo | Mediana del error relativo | fuera de ±5 % | Reentrenar (el mercado subió o bajó en bloque) |
| Calendario | — | Cada 12 meses aunque no haya alertas | Reentrenar y comparar contra la versión en producción |
| Calidad del servicio | Latencia `/tasar`, errores 422/500 en `logs/` | > 200 ms o > 1 % de errores | Revisar infraestructura |

**Procedimiento de reentrenamiento** (lo mismo que hace este notebook): 1) agregar las ventas nuevas a `data/`; 2) ejecutar el notebook (misma semilla y reglas: validación para decidir, test una vez); 3) comparar contra la versión en producción con la misma partición; 4) solo si mejora, registrar la nueva versión en `registro_modelos.json` / MLflow y reemplazar `models/pii/`; 5) si algo sale mal, **rollback** a la versión anterior del registro.
""")

md(r"""
### Criterios de éxito (parte 2: despliegue)
**Qué hace esta celda:** completa la tabla de criterios con C6 (latencia) y C7 (monitoreo).
""")
code(r"""
alertas = int(((mon[[f"PSI {v}" for v in VIGILAR] + ["PSI_predicciones"]] > 0.10).any(axis=1) | (mon["MAPE_%"] > 10)).sum())
criterios = pd.concat([criterios, pd.DataFrame([
    ["C6", "Latencia /tasar < 200 ms", f"{LATENCIA_MS:.1f} ms", LATENCIA_MS < 200],
    ["C7", "El monitoreo detecta cambios 2009–2010", f"{alertas} de {len(mon)} trimestres con alguna señal", alertas > 0],
], columns=criterios.columns)], ignore_index=True)
criterios.to_csv(REPORTS_DIR / "pii_criterios_exito.csv", index=False)
criterios
""")
md(r"""
**Tabla 13 — Criterios de éxito completos.** **Cumplimos los 7 criterios de éxito.** El más ajustado es C2: la mejora del ensamble (2.7 %) supera por poco el umbral del 2 %. C7 se cumple porque el monitoreo da alguna señal en 5 de los 6 trimestres simulados (sobre todo por `HouseAge` y, al final, por el error > 10 %).
""")

# =====================================================================================
md(r"""
# 7. Conclusiones
1. **El Deep Learning es apropiado pero no milagroso con datos tabulares chicos.** Un MLP con dropout, BatchNorm y early stopping **empata** con el Lasso (0.115 vs 0.115 en validación). Lo que sí funcionó fue **combinarlos**: el ensamble Lasso + MLP es el mejor modelo del proyecto en test (RMSE log 0.108, MAPE 7.56 %, R² 0.949).
2. **Los embeddings sirven para buscar propiedades similares, si se entrenan con el objetivo correcto.** El autoencoder normal comprime mejor que PCA (34 % menos error de reconstrucción) pero da peores comparables; el **autoencoder supervisado** ordena las casas por valor y baja el error de los comparables de 10.2 % (Parte I) a **9.47 %**.
3. **El sistema ya se puede usar:** API con FastAPI (`/tasar`, `/similares`, `/health`), demo web, validación de entradas, ~47 ms por consulta y 16 pruebas automáticas que pasan.
4. **MLOps:** cada experimento quedó registrado en MLflow con la huella de los datos; los modelos tienen versión (v1 Lasso → v2 ensamble) y se puede volver atrás.
5. **El modelo envejece:** en la simulación 2009–2010 el error subió de 8 % a 10.6 % y el PSI avisó antes. Reentrenar no lo arregló solo, así que la política combina alertas de drift, de error y revisión de datos.
6. **Seguimos teniendo más error en casas baratas** (12–14 %) y en barrios como Edwards, IDOTRR y OldTown; el sistema debe usarse como apoyo al tasador, no como reemplazo.

### Limitaciones
- Solo ~1 750 casas para entrenar: poco para Deep Learning.
- Una ciudad y 2006–2010; no hay coordenadas, así que "parecido" no significa "cerca".
- El monitoreo se probó con una simulación (ventas históricas), no con usuarios reales.
- La API corre en local; no la desplegamos en la nube.

### Trabajo futuro
- Agregar ubicación (latitud/longitud) para que los comparables también sean cercanos físicamente.
- Probar un FT-Transformer o embeddings aprendidos para el barrio.
- Generar un informe de tasación en texto con un LLM usando los comparables recuperados (RAG).
- Desplegar con Docker en un servidor y conectar el monitoreo a los logs reales.

### Declaración de herramientas
Librerías: pandas, NumPy, scikit-learn, PyTorch, MLflow, FastAPI, Pydantic, Matplotlib, pytest. Se usó un asistente de IA (Claude) como apoyo para organizar el código y revisar la redacción; todas las decisiones y resultados fueron revisados por el grupo y cada integrante puede explicarlos.

### Referencias
- De Cock, D. (2011). *Ames, Iowa: Alternative to the Boston Housing Data as an End of Semester Regression Project.* Journal of Statistics Education, 19(3).
- Chapman, P. et al. (2000). *CRISP-DM 1.0: Step-by-step data mining guide.* SPSS.
- Goodfellow, I., Bengio, Y., Courville, A. (2016). *Deep Learning.* MIT Press (cap. 6 MLP, cap. 14 autoencoders).
- Paszke, A. et al. (2019). *PyTorch: An Imperative Style, High-Performance Deep Learning Library.* NeurIPS.
- Pedregosa, F. et al. (2011). *Scikit-learn: Machine Learning in Python.* JMLR 12.
- Zaharia, M. et al. (2018). *Accelerating the Machine Learning Lifecycle with MLflow.* IEEE Data Eng. Bull.
- Siddiqi, N. (2006). *Credit Risk Scorecards* (definición y umbrales del PSI). Wiley.
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
out = sys.argv[1] if len(sys.argv) > 1 else "notebooks/PII_Ames_Housing_CRISP-DM.ipynb"
nbf.write(nb, out)
print("Notebook escrito en", out, "con", len(cells), "celdas")
