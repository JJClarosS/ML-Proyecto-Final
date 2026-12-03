# Guion de exposición EC2 + 20 preguntas (Parte I, ya defendida)

Exposición 10–12 min + 5–8 min de preguntas. 4 expositores. Diapositivas: https://canva.link/rexowo21bf3z73k (14 diapositivas).

| # | Diapositiva | Expositor | Tiempo |
| --- | --- | --- | --- |
| 1 | Portada | 1 | 0:20 |
| 2 | CRISP-DM | 1 | 0:45 |
| 3 | Problema, objetivo y criterio de éxito | 1 | 1:00 |
| 4 | Dataset, fuente y subconjunto | 1 | 0:40 |
| 5 | EDA: hallazgos | 2 | 1:00 |
| 6 | Pipeline y validación | 2 | 1:00 |
| 7 | Baselines y modelos | 2 | 0:45 |
| 8 | Tabla de métricas y mejor modelo | 3 | 1:00 |
| 9 | Análisis de errores | 3 | 0:50 |
| 10 | No supervisado | 3 | 1:00 |
| 11 | AutoML | 4 | 0:50 |
| 12 | Verificación | 4 | 0:45 |
| 13 | Conclusiones y plan Parte II | 4 | 0:50 |
| 14 | Preguntas | 4 | 0:15 |

## Ideas clave del guion
- **CRISP-DM:** 6 fases; el despliegue (fase 6) queda para la Parte II.
- **Problema:** tasación manual lenta/subjetiva → regresión del log del precio. Éxito: RMSE log < 0.13, MAPE < 10 %, ≥ 30 % mejor que baseline, entrenable en laptop.
- **Datos:** Ames completo (2 930 ventas, 80 variables), no el subconjunto Kaggle; 5 casas > 4 000 ft² excluidas.
- **EDA:** asimetría → log; calidad 0.83 / área 0.70 → features; outliers → regla; barrios raros → agrupar; calidades texto → 0–5.
- **Pipeline:** todo se ajusta solo con train; 60/20/20 estratificado; Sale Type/Condition excluidas.
- **Resultados:** Lasso 7.8 % de error (R² 0.947), 41 % mejor que B1; AutoML empata (0.110 vs 0.108); Lasso elegido por interpretabilidad, sin sobreajuste, 1 s.
- **Errores:** casas baratas 12 %; Edwards, IDOTRR, OldTown; ventas fuera de mercado.
- **No supervisado:** PC1 correlación 0.92; 4 segmentos 124k/165k/198k/295k; comparables 10.2 %.
- **Verificación:** 14/14 pruebas, intervalo 80 % cubrió 79.5 %.

## 20 preguntas con respuesta

1. **¿Por qué con ML?** Muchas variables medibles con relaciones no lineales + ~3 000 ventas etiquetadas.
2. **¿Por qué esta versión del dataset?** La de Kaggle (1 460) es subconjunto; usamos la completa (2 930).
3. **¿Por qué log del precio?** Asimetría 1.74 y el error relevante es relativo.
4. **¿Por qué eliminar 5 casas?** Recomendación del autor (ventas parciales); declarado como limitación.
5. **¿Faltantes?** La mayoría = "no tiene" → None/0; reales (`Lot Frontage` 17 %) → mediana de train.
6. **Hallazgo EDA principal?** Asimetría del precio → target y métrica; calidad y área → `TotalSF`, `QualxArea`.
7. **¿Cómo evitaron leakage?** Pipeline fit en train; excluir IDs y Sale Type/Condition; tuning con CV en train; test una vez.
8. **¿Por qué excluir Sale Condition?** No se conoce al momento de tasar.
9. **¿Por qué 60/20/20 estratificado?** Entrenar / elegir / medir sin sesgo; casas caras en proporción.
10. **Baseline?** Lineal con calidad + área (regla del tasador): RMSE log 0.182, MAPE 14.4 %; y la mediana como piso.
11. **¿Por qué esas métricas?** RMSE log = error relativo; MAPE comunicable; RMSE USD dominado por casas caras.
12. **¿Qué modelo generalizó mejor?** Lasso: 0.108 test, R² 0.947, brecha train–val 0.002.
13. **¿Por qué ganó un lineal?** Las features ya capturan las relaciones; los árboles memorizaron (0.05 train) sin mejorar.
14. **Tuning?** Grid de alpha (Ridge/Lasso); random search RF (12) y HGB (15); CV 5 folds en train.
15. **Errores que persisten?** Casas baratas 12 % (sobreestima), barrios heterogéneos, ventas fuera de mercado.
16. **Significado de clusters/componentes?** PC1 tamaño-calidad-modernidad (0.92); 4 segmentos de mercado.
17. **¿Por qué k=4 si k=2 tenía mejor silhouette?** k=2 solo separa viejas/nuevas; k=4 da segmentos útiles; silhouette 0.19 declarado.
18. **¿Qué encontró AutoML?** LightGBM en 120 s, empate (0.110 vs 0.108); menos interpretable y más costoso.
19. **¿Cómo saben que funciona?** 14 pruebas automáticas superadas + intervalo calibrado.
20. **¿Qué cambiarían para la Parte II?** Validación temporal, target encoding del barrio, foco en casas baratas; MLP, autoencoder y servicio de tasación con MLOps.
