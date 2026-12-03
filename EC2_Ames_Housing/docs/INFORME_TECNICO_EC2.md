# Informe técnico EC2 — Tasación de viviendas con Machine Learning (Ames Housing)

SIS-351 Machine Learning · Proyecto Integrador — Parte I (EC2) · Metodología CRISP-DM · Oct 19, 2026

> Copia en markdown del informe publicado como documento en Claude. Los dos gráficos del documento original
> (diagrama del pipeline y comparación train vs validación) se regeneran en `reports/figures/`.

## Resumen ejecutivo

Un modelo Lasso con ingeniería de features estima el precio de una vivienda en Ames (Iowa) con un error relativo medio de **7.8 %** (RMSE log 0.108, R² 0.947) sobre 585 casas que nunca vio, un 41 % mejor que la regla "calidad + tamaño" que usaría un tasador.

- **Problema:** la tasación manual es lenta, subjetiva y difícil de auditar. Se formula como regresión supervisada del precio de venta (`SalePrice`).
- **Datos:** versión completa del dataset Ames Housing (De Cock, 2011): 2 930 ventas de 2006 a 2010 con 80 variables explicativas.
- **Método:** CRISP-DM con pipelines de scikit-learn sin fuga de información, partición 60/20/20, dos baselines, cuatro modelos clásicos ajustados por validación cruzada, PCA y K-Means para segmentar el mercado y FLAML como benchmark de AutoML.
- **Resultado:** el Lasso empata con el mejor AutoML (LightGBM, RMSE log 0.110) pero se elige por ser interpretable, no sobreajustar y entrenar en 1 segundo frente a 120.
- **Verificación:** el modelo guardado se recarga, reproduce sus métricas, tolera datos faltantes y categorías nuevas, y responde con sentido económico.
- **Siguiente paso (Parte II):** MLP y autoencoder tabular, y un servicio de tasación con propiedades similares.

## 1. Comprensión del problema

**Contexto y necesidad.** Hoy la tasación la hace un agente o perito comparando "propiedades similares". El resultado depende de quién tasa, tarda días y no deja un razonamiento auditable. Bancos (crédito hipotecario) y municipios (avalúo fiscal) necesitan estimaciones repetibles.

**Problema formulado.** Dadas las características físicas, de ubicación y de calidad de una vivienda en Ames, ¿cuál es su precio de venta esperado y qué tan confiable es esa estimación?

**Objetivo y variable objetivo.** Regresión supervisada. Target `SalePrice` (USD), modelado como `log(1 + SalePrice)` porque el error que importa en una tasación es relativo.

### Criterios de éxito (fijados antes de modelar)

| Criterio | Medida | Umbral | Resultado |
| --- | --- | --- | --- |
| Rendimiento | RMSE en escala log sobre test | < 0.13 y ≥ 30 % mejor que el baseline B1 | 0.108, 41 % mejor: cumple |
| Utilidad | MAPE | < 10 % | 7.8 %: cumple |
| Interpretabilidad | Variables que explican el precio | Coherentes con el dominio | Calidad, tamaño, antigüedad y barrio: cumple |
| Factibilidad | Tiempo de entrenamiento en CPU | < 5 min por modelo | ≈ 1 s: cumple |

### Restricciones y riesgos
- Una sola ciudad y 2006–2010 (incluye crisis de 2008).
- ~2 900 casas limitan la complejidad útil.
- Ventas atípicas (parciales, entre familiares) y faltantes estructurales.
- Sesgo hacia viviendas unifamiliares típicas.
- Todo debe correr en una laptop sin GPU.

## 2. Comprensión de los datos

2 930 ventas, 82 columnas (39 numéricas, 43 categóricas), sin duplicados.

- **Origen:** De Cock, D. (2011). *Ames, Iowa: Alternative to the Boston Housing Data as an End of Semester Regression Project.* JSE 19(3).
- **Copia usada:** Kaggle `shashanknecrothapa/ames-housing-dataset` (`AmesHousing.csv`), también en OpenML.
- **Variante:** la completa; NO el `train.csv` de Kaggle House Prices (1 460 filas, subconjunto).
- **Subconjunto:** se retiran solo 5 casas con > 4 000 ft² (recomendación del autor; 3 son ventas parciales). Modelo válido hasta 4 000 ft².

### Diagnóstico de calidad

| Aspecto | Hallazgo | Tratamiento |
| --- | --- | --- |
| Duplicados | 0 | — |
| Faltantes estructurales | `Pool QC` 99.6 %, `Misc Feature` 96.4 %, `Alley` 93.2 %, `Fence` 80.5 %, `Fireplace Qu` 48.5 %, `Garage *` 5.4 %, `Bsmt *` ~2.8 % | Significan "no tiene": `None` o 0 |
| Faltantes reales | `Lot Frontage` 16.7 % | Mediana de train |
| Outliers | 5 casas > 4 000 ft² | Excluidas |
| Categorías raras | Barrios con 1–8 casas | One-hot `min_frequency=10` |
| Asimetría target | 1.74 | Escala log |

### EDA: cinco hallazgos → decisiones
1. Precio asimétrico (mediana 160 000, máx. 755 000) → modelar en log.
2. `Overall Qual` (0.83) y `Gr Liv Area` (0.70) dominan; relación no lineal → modelos no lineales + feature `QualxArea`.
3. Outliers de ventas parciales → regla de exclusión.
4. Mediana por barrio varía > 3× y hay barrios raros → one-hot agrupado.
5. Calidades en texto ordinal (Po<Fa<TA<Gd<Ex) → números 0–5.

### Riesgos de leakage
| Riesgo | Tratamiento |
| --- | --- |
| `Order`, `PID` | Excluidos |
| `Sale Type`, `Sale Condition` (se conocen al cerrar la venta) | Excluidos |
| Ajustar imputación/escala/encoding con todo el dataset | Todo en `Pipeline`, fit solo en train |
| Elegir hiperparámetros mirando test | Tuning con CV en train, test una vez |
| Usar el precio en clustering | Solo para interpretar después |

## 3. Preparación de datos

Pipeline: Limpieza → `AmesFeatures` (sin estado) → Imputación → One-hot + StandardScaler → Modelo, con `TransformedTargetRegressor(log1p/expm1)`. 242 columnas tras el pipeline.

Features creadas: escalas ordinales 0–5, `TotalSF`, `TotalBath`, `HouseAge`, `YearsSinceRemod`, `PorchSF`, `QualxArea`, `HasGarage`, `HasBsmt`.

| Conjunto | Casas | Uso | Mediana |
| --- | --- | --- | --- |
| Train | 1 755 (60 %) | Ajuste + CV 5 folds | 160 000 |
| Validación | 585 (20 %) | Elegir modelo | 160 000 |
| Test | 585 (20 %) | Medición final, una vez | 160 500 |

Partición estratificada por quintil de precio, semilla 42.

## 4. Modelado supervisado

- **B0 Mediana:** RMSE log 0.40, MAPE 31 %.
- **B1 Regla del tasador** (`Overall Qual` + `Gr Liv Area`, lineal): RMSE log 0.198 en validación, MAPE 15.5 %.

| Modelo | Tipo | Búsqueda | Mejores hiperparámetros | RMSE log CV |
| --- | --- | --- | --- | --- |
| Ridge | Lineal L2 | Grid 25 `alpha` | alpha = 146.8 | 0.125 ± 0.015 |
| Lasso | Lineal L1 | Grid 20 `alpha` | alpha = 0.00089 | 0.122 ± 0.015 |
| Random Forest | Bagging | Random 12 | 500 árboles, prof. 15, max_features 0.3 | 0.134 ± 0.015 |
| HistGradientBoosting | Boosting | Random 15 | lr 0.02, 15 hojas, min_samples_leaf 10 | 0.126 ± 0.015 |

Comparación justa: mismas variables, pipeline, partición, CV, target y métrica.

## 5. Aprendizaje no supervisado

Entrada: 14 variables estructurales estandarizadas (sin precio, sin barrio).

- **PCA:** 6 componentes = 80 % varianza. PC1 = tamaño-calidad-modernidad (correlación **0.92** con log-precio sin haberlo usado). PC2 = grandes-antiguas vs nuevas-compactas.
- **K-Means:** k=2 da silhouette máx. (0.29) pero solo separa viejas/nuevas; se elige **k=4** (silhouette 0.19).

| Segmento | Casas train | Precio mediano | Calidad | Área | Antigüedad | Barrio |
| --- | --- | --- | --- | --- | --- | --- |
| Antiguas económicas | 639 | 124 000 | 5.0 | 1 069 | 53 | NAmes |
| Antiguas amplias | 450 | 165 000 | 5.7 | 1 644 | 45 | NAmes |
| Nuevas medianas | 411 | 198 000 | 7.1 | 1 494 | 5 | CollgCr |
| Premium nuevas | 255 | 295 000 | 7.9 | 2 097 | 6 | NridgHt |

- **Comparables (k-NN, 5 vecinos):** RMSE log 0.141, MAPE 10.2 % en test. Prototipo del módulo "tasación + propiedades similares".
- **Limitaciones:** fronteras difusas, K-Means supone grupos esféricos, dependen de las variables elegidas; segmentos descriptivos, no categorías reales.

## 6. AutoML (FLAML)

| Parámetro | Valor |
| --- | --- |
| Métrica | RMSE sobre log(1+SalePrice) |
| Validación | CV 5 folds en train |
| Presupuesto | 120 s, semilla 42 |
| Candidatos | LightGBM, XGBoost, RF, Extra Trees |
| Ganador | LightGBM: 1 754 árboles, 11 hojas, lr 0.0088, colsample 0.55, L1 0.31, L2 0.26 |
| CV | 0.123 |

| Dimensión | Lasso | AutoML |
| --- | --- | --- |
| Rendimiento test | 0.108 · MAPE 7.8 % | 0.110 · MAPE 7.4 % |
| Tiempo | ≈ 1 s | 120 s |
| Interpretabilidad | Coeficientes = % de precio | Requiere SHAP/permutación |
| Control | Total | Parcial |
| Reproducibilidad | Exacta | Depende de CPU/tiempo |

## 7. Evaluación y análisis de errores

Validación (train / val RMSE log): Lasso 0.113/0.115 · Ridge 0.117/0.117 · HistGB 0.048/0.117 · RF 0.050/0.123 · AutoML 0.062/0.114 · B1 0.196/0.198.

Elección: Lasso (empate técnico con AutoML; brecha train–val 0.002; interpretable; 1 s).

| Modelo (test) | RMSE log | MAPE | MAE | R² |
| --- | --- | --- | --- | --- |
| B1 baseline | 0.182 | 14.4 % | 24 259 | 0.837 |
| **Lasso** | **0.108** | **7.8 %** | **12 830** | **0.947** |
| AutoML LightGBM | 0.110 | 7.4 % | 12 156 | 0.945 |
| 5 comparables | 0.141 | 10.2 % | 17 019 | 0.899 |

| Segmento precio | MAPE | Sesgo log |
| --- | --- | --- |
| Q1 baratas | 12.2 % | −0.031 (sobreestima) |
| Q2 | 6.6 % | +0.015 |
| Q3 | 6.9 % | −0.003 |
| Q4 | 6.6 % | −0.011 |
| Q5 caras | 6.6 % | +0.017 (subestima) |

- Barrios con más error: Edwards 12.6 %, IDOTRR 11.6 %, Timber 10.6 %, OldTown 10.6 %.
- Peores casos (~92 % de error): ventas fuera de mercado.
- Curva de aprendizaje: val baja de 0.141 (375 casas) a 0.122 (1 870) → más datos ayudarían.
- Importancia: `Overall Qual`, `Gr Liv Area`, `Year Built`, superficies, `Overall Cond`, `Neighborhood`. Coef. Lasso: calidad +9 %/σ, TotalSF +9 %, antigüedad −6 %, funcionalidad deficiente −15 %, sin aire central −5.5 %.

## 8. Verificación del modelo (14/14 pruebas)

Reproducibilidad (3), validez de salida (3), robustez (4: faltantes, categorías nuevas, orden de columnas, lotes), sentido económico (3: área, calidad, antigüedad), intervalo 80 % (cobertura 79.5 % en test, rango −9.6 % / +13 %).
What-if: +100 ft² ≈ +1 900 USD; +1 calidad ≈ +11 100 USD. Caso: casa CollgCr 1 800 ft², calidad 7, 2003 → **194 353 USD** (175 773–219 676).

## 9. Conclusiones, limitaciones y continuidad

1. ML resuelve el problema: 41 % mejor que el baseline, cumple los 4 criterios.
2. La preparación pesó más que el algoritmo.
3. Los árboles memorizan sin generalizar mejor.
4. El mercado tiene estructura (PCA 0.92, 4 segmentos).
5. Modelo confiable: 14/14 pruebas.

Limitaciones: una ciudad, 2006–2010, ≤ 4 000 ft², más error en casas baratas, sin variables macro.

Qué cambiar: validación temporal por `Yr Sold`, target encoding del barrio, atención a casas baratas.

| Parte II | Qué | Punto de partida |
| --- | --- | --- |
| Deep Learning | MLP tabular vs Lasso | Mismo pipeline/partición/métrica |
| Embeddings | Autoencoder tabular | Representación de 14 variables |
| MLOps | Servicio tasación + similares (tracking, versionado, inferencia) | `.joblib`, k-NN, intervalo, tests |

## Referencias
- De Cock (2011), JSE 19(3).
- Pedregosa et al. (2011), Scikit-learn, JMLR 12.
- Wang et al. (2021), FLAML, MLSys.
- Chapman et al. (2000), CRISP-DM 1.0.
