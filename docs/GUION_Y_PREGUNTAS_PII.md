# Guion de defensa — Parte II (Evaluación final integrada)

**Proyecto:** Tasación de viviendas y propiedades similares (Ames Housing) · SIS-351 Machine Learning
**Grupo 4:** Juan José Claros Suntura · Brayan Joel Apaza Candia · Alan Ariel Maldonado Carvajal
**Docente:** Ing. Ovidio Roger Paton Gutierrez
**Presentación:** `docs/PRESENTACION_PII.pdf` (27 diapositivas, 16 figuras y 10 tablas numeradas)
**Duración objetivo:** ~12 min de exposición + 5–8 min de preguntas.

## Cronograma oficial (comunicado de la asignatura)

| Actividad | Fecha | Hora |
|---|---|---|
| Prueba final | Miércoles 9 de diciembre | 17:45 |
| **Defensa final – Grupo 4** | **Viernes 11 de diciembre** | **18:55 – 19:25 (30 min)** |

Cómo repartir los 30 minutos (el control del horario es estricto):

| Bloque | Tiempo | Hora aprox. |
|---|---|---|
| Conectarse y compartir pantalla (PDF + demo ya abiertos) | 1 min | 18:55 |
| Exposición (diapositivas 1–27, sin la demo en vivo) | 13 min | 18:56 – 19:09 |
| Demo en vivo (diapositiva 19: tasar una casa y probar un dato imposible) | 3 min | 19:09 – 19:12 |
| Preguntas del docente | 10 min | 19:12 – 19:22 |
| Margen para imprevistos | 3 min | hasta 19:25 |

- Solo debe estar presente el grupo que defiende: entren a las 18:50 y esperen a que termine el Grupo 1 (18:50).
- El comunicado pide conectarse y verificar el entorno con anticipación: a las 18:30 levanten la API, abran la demo, Swagger y el PDF, y prueben compartir pantalla.
- Si a las 19:09 van atrasados, salten la demo en vivo y muestren las capturas de las diapositivas 19 y 20.

| Expositor | Diapositivas | Tiempo | Contenido |
|---|---|---|---|
| Expositor 1 | 1–8 y 24 | ~4:00 | Introducción, CRISP-DM, negocio, datos, preparación y conclusiones |
| Expositor 2 | 9–14 y 21–22 | ~4:15 | Modelado (MLP, autoencoder, comparables, MLflow), monitoreo y política |
| Expositor 3 | 15–20, 23 y 25–27 | ~3:45 | Evaluación, arquitectura, demo, API, criterios, limitaciones y cierre |

> Repartan los nombres reales en la columna "Expositor" según cómo se dividan.

## Antes de empezar (checklist)

1. Levantar la API 5 minutos antes: `.venv\Scripts\activate` y luego `uvicorn src.api:app --port 8000`.
2. Dejar abiertas en el navegador `http://127.0.0.1:8000` (demo) y `http://127.0.0.1:8000/docs` (Swagger).
3. (Opcional) `mlflow ui --backend-store-uri sqlite:///mlflow.db` → `http://127.0.0.1:5000`.
4. Plan B: si la demo falla, las diapositivas 19 y 20 tienen capturas reales de la demo y de la API.

---

## Guion diapositiva por diapositiva

### Expositor 1

**1. Portada (0:15).** "Buenos días. Somos el grupo 4 y presentamos la Parte II del proyecto integrador: pasamos de un modelo que estimaba precios dentro de un notebook a un sistema que tasa una vivienda y muestra propiedades similares, usando Deep Learning, embeddings y MLOps con CRISP-DM. A la derecha se ve una captura real de la demo."

**2. Contenido (0:10).** "Seguimos el orden de las seis fases de CRISP-DM, y al final las conclusiones."

**3. El problema y la pregunta (0:35).** "En la Parte I nuestro Lasso tenía 7.8 % de error, pero solo daba un número. Nos planteamos dos preguntas: una de negocio, si podemos dar precio, intervalo y casas comparables que lo justifiquen, y avisar cuando el modelo envejece; y una técnica, si el Deep Learning mejora a los modelos clásicos con solo 1 755 casas. A la derecha están los siete puntos que pide la guía y en qué diapositiva los cubrimos."

**4. CRISP-DM (0:30).** "Estas son las seis fases y lo que hicimos en cada una. En la Parte I llegamos hasta la evaluación; ahora, por primera vez, cubrimos el despliegue."

**5. Fase 1 – Actores (0:40).** "La tasación la usan el perito, el banco, el comprador y el vendedor, y el equipo que mantiene el modelo. En la Tabla 1 está lo que necesita cada uno y lo que le damos. Hoy se tasa por el método comparativo de mercado, buscando casas parecidas a mano. Sobreestimar perjudica al banco y al comprador, y subestimar al vendedor; como un error de 20 mil dólares no pesa igual en una casa barata que en una cara, medimos error relativo."

**6. Fase 1 – Objetivos y criterios (0:35).** "Lo tradujimos en tres objetivos: precisión, comparables y operación. Antes de entrenar fijamos los siete criterios de la Tabla 2. El C2 es clave: solo cambiamos el modelo si mejora al menos 2 %. También identificamos los riesgos: pocos datos y un mercado que cambia."

**7. Fase 2 – Datos (0:30).** "Usamos el mismo Ames Housing y guardamos su hash para versionarlo. En la Figura 1 vemos algo nuevo: 2010 tiene la mitad de ventas porque el dataset termina en julio, y el precio mediano baja desde 2009 por la crisis. Eso lo usamos luego para el monitoreo."

**8. Fase 3 – Preparación (0:30).** "No cambiamos ni la partición ni el pipeline de la Parte I, para comparar de forma justa: 1 755, 585 y 585 casas y 242 columnas. Para la red estandarizamos el log-precio, y para el autoencoder usamos 14 variables físicas. La validación decide todo; el test se usa una sola vez."

> *Pase:* "Ahora mi compañero explica los modelos."

### Expositor 2

**9. MLP (0:45).** "Elegimos un MLP porque es la red adecuada para datos en tabla. Probamos las seis configuraciones de la Tabla 3. En la Figura 2 se ve que la validación deja de mejorar hacia la época 20, y ahí el early stopping guarda los pesos. La mejor red, la MLP-4, logra 0.1149, prácticamente igual que el Lasso, 0.1150."

**10. Combinación (0:40).** "Con cinco semillas la red varía poco, y el promedio de las cinco da 0.1142. Lo que sí funcionó fue mezclarla con el Lasso: la Figura 3 tiene forma de U con el mínimo en 0.5. La mejora es de 2.7 %, más que el 2 % del criterio C2, así que el ensamble pasa a producción."

**11. Autoencoder (0:35).** "El autoencoder comprime las 14 variables de una casa en 6 números y luego las reconstruye. En la Figura 4 y la Tabla 4 se ve que reconstruye mejor que PCA en todas las dimensiones, hasta 34 % mejor con 6."

**12. t-SNE (0:40).** "Pero reconstruir bien no basta. En la Figura 5, el autoencoder normal agrupa por tipo de casa y mezcla precios. Por eso entrenamos uno supervisado, que además predice el precio: a la derecha el espacio queda ordenado de barato a caro, y en la Tabla 5 explica más del precio. No hay trampa, porque el precio solo se usa al entrenar."

**13. Propiedades similares (0:40).** "Con esos embeddings armamos un índice de 2 340 casas vendidas y buscamos las más cercanas: es recuperación semántica aplicada a casas. En la Figura 6 y la Tabla 6, solo el autoencoder supervisado baja del 10.2 % de la Parte I. El costo es que sus vecinos coinciden menos en barrio. Usamos k = 5."

**14. MLflow (0:25).** "Cada experimento quedó registrado en MLflow: la Figura 7 es una captura real con las 19 corridas. En la Tabla 7 está el registro de versiones: la 1 es el Lasso y la 2 el ensamble; si la 2 falla, volvemos a la 1."

> *Pase:* "Ahora vemos los resultados en test."

### Expositor 3

**15. Resultados en test (0:40).** "Medimos una sola vez en 585 casas nunca vistas. En la Tabla 8, el ensamble logra RMSE log 0.108, MAPE 7.56 % y R² 0.949, el mejor del proyecto. Siendo honestos, la diferencia con el Lasso y el AutoML es pequeña. El mayor avance está en los comparables, que bajan de 10.2 a 9.47 %."

**16. Real vs predicho (0:30).** "En la Figura 9 los puntos siguen la diagonal. Los barrios con más error son Edwards, IDOTRR y OldTown. El intervalo del 80 % contiene al 80.2 % de las casas de test, justo lo que promete."

**17. Errores por quintil (0:30).** "En la Figura 10 se ve el punto débil: las casas baratas tienen más de 12 % de error y se sobreestiman, lo que perjudica a compradores de pocos recursos. En los demás rangos el MLP es mejor que el Lasso, y por eso la combinación funciona. El sistema apoya al perito, no lo reemplaza."

**18. Arquitectura (0:30).** "Esta es la fase 6. A la izquierda, el notebook entrena, registra en MLflow y guarda los artefactos. A la derecha, la API los carga y responde; cada consulta queda en un log que alimenta el monitoreo y la política de actualización."

**19. Demo (0:45, en vivo).** "Ingresamos una casa en CollgCr de 1 800 pies cuadrados, calidad 7, de 2003. El sistema responde 185 mil dólares, con un intervalo de 167 a 208 mil, segmento nuevas medianas, y las casas más parecidas con su precio real; su mediana es 173 mil."

**20. API y pruebas (0:30).** "Estas son respuestas reales de la API. Si mandamos un área de 9 000 pies o calidad 11, responde error 422 y explica por qué, en vez de inventar un precio. Y las 16 pruebas automáticas pasan: servicio, validación, monotonía y comparables."

> *Pase:* "Mi compañero explica cómo mantenemos el modelo."

### Expositor 2

**21. Monitoreo (0:45).** "Simulamos un modelo entrenado hasta 2008 y usado en 2009 y 2010. En la Figura 16, el error sube de 8.0 a 10.6 % y cruza el umbral en 2010. El PSI de la antigüedad avisa antes, desde el primer trimestre, sin necesitar precios. Y reentrenar con 2009 casi no ayudó."

**22. Política (0:35).** "Por eso la política tiene tres pasos: vigilar el PSI y la API cada trimestre; decidir con el error real cuando hay ventas, o cada 12 meses; y actualizar con el mismo notebook, publicando solo si la nueva versión es mejor. Y si el mercado cambia de nivel, primero hay que revisar los datos."

### Expositor 3

**23. Criterios (0:20).** "Volviendo a la fase 1, en la Tabla 10 cumplimos los siete criterios. El más ajustado es el C2."

### Expositor 1

**24. Conclusiones (0:40).** "Respondiendo nuestras preguntas: el Deep Learning es apropiado pero no milagroso con pocos datos, y la ganancia vino de combinar modelos. Los embeddings sirven si se entrenan con el objetivo correcto. Y el modelo ya es un sistema que se puede usar y vigilar. Más complejidad no garantiza más precisión."

### Expositor 3

**25. Limitaciones (0:25).** "Como limitaciones: una sola ciudad y años viejos, casas baratas difíciles y sin ubicación geográfica. A futuro agregaríamos coordenadas, un FT-Transformer, un informe con LLM y despliegue en la nube."

**26. Referencias (0:10).** "Estas son nuestras referencias. Declaramos que usamos un asistente de IA como apoyo; revisamos todo y cada uno puede explicarlo."

**27. Gracias (0:05).** "Gracias, quedamos atentos a sus preguntas."

---

## Preguntas probables y respuestas cortas

**Negocio y metodología**

1. **¿Por qué CRISP-DM?** Porque obliga a empezar por el negocio y terminar en el despliegue, que era justo lo que faltaba en la Parte I.
2. **¿Quiénes usan el sistema?** El perito (comparables), el banco (intervalo y riesgo), comprador y vendedor (referencia) y el equipo de datos (monitoreo). Ver Tabla 1.
3. **¿Por qué MAPE / error relativo?** Porque un error de 20 mil USD es grave en una casa de 100 mil y pequeño en una de 400 mil; el negocio piensa en porcentaje.
4. **¿Usaron test para elegir algo?** No. Todo se decidió con validación; el test se usó una sola vez al final.

**Deep Learning**

5. **¿Por qué MLP y no CNN o Transformer?** Los datos son tablas, no imágenes ni secuencias. El FT-Transformer queda como trabajo futuro; con 1 755 filas probablemente sobreajuste.
6. **¿Por qué el MLP no le gana al Lasso?** Con pocos datos y relaciones casi lineales en log-precio, un modelo lineal regularizado ya es muy bueno. El MLP se equivoca en casas distintas, y por eso combinarlos mejora.
7. **¿Qué hacen early stopping, Dropout y BatchNorm?** Early stopping corta cuando la validación deja de mejorar y recupera los mejores pesos; Dropout y weight decay reducen el sobreajuste; BatchNorm estabiliza el entrenamiento.
8. **¿Por qué 5 semillas?** Porque la red depende de la inicialización aleatoria; así medimos la variación (±0.0013) y el promedio es más estable.
9. **¿Cómo eligieron el peso 0.5?** Probando de 0 a 1 en validación (Figura 3) y aplicando la regla C2.

**Embeddings y comparables**

10. **¿Qué es el embedding?** Un vector de 6 números que resume las 14 variables físicas de una casa; las casas parecidas quedan cerca.
11. **¿El autoencoder supervisado tiene fuga de información?** No. El precio solo se usa al entrenar con casas de train; una casa nueva se codifica con sus 14 variables.
12. **¿Por qué no incluir el barrio?** Para que la similitud sea física, como en la Parte I; el barrio se muestra al usuario. La ubicación geográfica queda como trabajo futuro.
13. **¿Por qué k = 5?** Porque en la Figura 6 el error ya no baja desde 5, y es el número habitual de comparables en una tasación.
14. **¿Esto es RAG?** Es la parte de recuperación (búsqueda vectorial de vecinos). La generación con un LLM quedó como trabajo futuro.

**MLOps, despliegue y monitoreo**

15. **¿Qué guarda MLflow?** Parámetros, métricas, artefactos y el hash de los datos de cada corrida (19 en total).
16. **¿Cómo se versiona?** Con `models/registro_modelos.json`: la v1.0.0 (Lasso) está archivada y la v2.0.0 (ensamble) en producción. El rollback consiste en volver a cargar la v1.
17. **¿Qué pasa con datos inválidos?** Pydantic valida y responde 422 (Figura 14). Los campos que faltan se rellenan con una casa típica, y un barrio nuevo no rompe el sistema.
18. **¿Qué prueban los 16 tests?** Que el servicio responde, que es reproducible, que el precio es razonable y cae dentro del intervalo, que rechaza datos imposibles, la monotonía y los comparables (Figura 15).
19. **¿Qué es el PSI?** El Population Stability Index compara la distribución de una variable entre entrenamiento y producción. Por debajo de 0.10 es estable, entre 0.10 y 0.25 hay que vigilar y por encima de 0.25 es alerta.
20. **¿Por qué reentrenar no mejoró?** Porque el cambio fue de nivel de precios (crisis) y había pocas ventas nuevas; por eso la política pide revisar los datos antes de reentrenar.
21. **¿Cómo lo llevarían a producción real?** Con el Dockerfile en un servidor o en la nube, MLflow compartido y el monitoreo programado cada trimestre.

**Integridad**

22. **¿Usaron IA?** Sí, como apoyo para programar y redactar; está declarado. Ejecutamos y revisamos todo, y cada integrante puede explicar cualquier parte.
