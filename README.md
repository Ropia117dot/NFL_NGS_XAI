# Modelado Predictivo y Explicabilidad (XAI) del NGS Athleticism Score en el NFL Combine (2023–2025)

Pipeline de aprendizaje automático auditado, reproducible y transparente para predecir el `ngs_athleticism_score` (calificación atlética oficial de la NFL, escala continua de 0 a 100) a partir de las pruebas físicas y antropométricas del NFL Combine, con explicabilidad mediante SHAP.

**Autor:** Edson Daniel López López

---

## Tabla de contenido

1. [Objetivo](#objetivo)
2. [Datos](#datos)
3. [Metodología](#metodología)
4. [Resultados principales](#resultados-principales)
5. [Explicabilidad (SHAP)](#explicabilidad-shap)
6. [Gobernanza y normativa](#gobernanza-y-normativa)
7. [Limitaciones](#limitaciones)
8. [Reproducibilidad](#reproducibilidad)
9. [Hoja de ruta](#hoja-de-ruta)

---

## Objetivo

1. Predecir el `ngs_athleticism_score` a partir de las mediciones del Combine.
2. Identificar, mediante SHAP, qué variables determinan realmente la calificación.
3. Evaluar la utilidad operativa del modelo para procesos de scouting (reclutamiento deportivo).

## Datos

- **Cohorte:** 510 prospectos de los drafts 2023, 2024 y 2025 (160, 177 y 173 prospectos respectivamente).
- **Variable objetivo:** `ngs_athleticism_score`, con media 72.5 y desviación estándar 10.6. Rango observado: 51–99.
- **Variables predictoras:** pruebas físicas (`forty`, `vertical`, `broad_jump`, `ten_yd_split`, `three_cone`, `short_shuttle`, `bench_reps`), antropometría (`combine_weight`, `combine_height`, `arm_length`, `hand_size`, `age_at_combine`) y variables categóricas (`combine_position`, `nfl_position`, `college_conference`).
- **Variable derivada:** `speed_score = (Peso × 200) / Forty⁴`. Es el predictor con mayor correlación lineal con el target (r = 0.575).
- **Variables excluidas:**
  - `ngs_final_score` y `ngs_college_production_score`, para evitar data leakage.
  - `wing_span` (r = 0.92 con `arm_length`) y `burst_index` (r = 0.97 con `vertical`), por multicolinealidad.
  - `nfl_id`, `display_name` y `birth_date`, por privacidad. La fecha de nacimiento se transformó en edad biológica antes del modelado.

### Calidad de datos

- Sin IDs duplicados (`nfl_id`) ni nulos en el target.
- Pruebas opcionales con más del 60% de datos faltantes: `three_cone` (64.7%), `bench_reps` (62.4%) y `short_shuttle` (60.6%). Se imputan por mediana dentro del pipeline, ajustado solo sobre Train.
- 12 outliers (regla 1.5 × IQR) en `X_train`. Se conservaron porque corresponden a perfiles de élite reales, no a errores de captura.

## Metodología

| Fase | Descripción |
|---|---|
| Marco | CRISP-DM con ejecución determinista (`RANDOM_STATE = 42`) |
| Partición | 80% Train (n = 408) / 20% Test (n = 102), estratificada por `combine_position` |
| Preprocesadores | `prep_clasico` (imputación por mediana, estandarización y One-Hot Encoding) y `prep_nativo` (soporte categórico nativo) |
| Validación | 5-Fold CV con `GridSearchCV` |
| Familias evaluadas | Bagging (Extra Trees), Gradient Boosting (HistGradientBoosting), Máquinas de Soporte Vectorial (SVR RBF) y Regresión lineal regularizada (Ridge) |

## Resultados principales

### Torneo de modelos (conjunto de prueba, n = 102)

| Modelo | Familia | RMSE Val (5-Fold) | RMSE Test | MAE Test | R² Test |
|---|---|---|---|---|---|
| **Extra Trees (Optimizado)** | Bagging aleatorizado | 6.193 | **6.192** | **4.632** | **0.661** |
| HistGradientBoosting | Gradient Boosting nativo | **5.964** | 6.506 | 4.991 | 0.625 |
| SVR (Kernel RBF) | Máquinas de soporte vectorial | 6.098 | 6.623 | 5.242 | 0.612 |
| Ridge Regression | Regresión lineal regularizada | 7.153 | 7.471 | 5.726 | 0.506 |

**Modelo campeón: Extra Trees Optimizado** (`max_features='sqrt'`, `min_samples_leaf=2`). Aunque HistGradientBoosting tuvo menor error en validación cruzada, Extra Trees generalizó mejor en el conjunto de prueba nunca visto.

Mejora frente al modelo original: el RMSE de Test pasó de 6.601 (versión sin `speed_score` y con OneHot) a 6.192.

### Evaluación operativa (scouting)

- **Curva REC:** 64.7% de los prospectos se predice dentro de ±5 puntos NGS, y 79.4% dentro de ±8 puntos.
- **Residuales:** distribuidos de forma simétrica alrededor de cero, sin sesgo sistemático.
- **Clasificación en tres bandas** (Promedio < 70, Sólido 70–79, Élite ≥ 80):
  - Exactitud global: 74.5% (76 de 102).
  - Falsos positivos extremos (Promedio clasificado como Élite): 0.0%.
  - Precisión en Élite: 82.4% (14 de 17 predichos).

## Explicabilidad (SHAP)

Impacto promedio absoluto en el puntaje NGS, consolidando las variables One-Hot a su dimensión original:

| Rank | Variable | Impacto medio (puntos NGS) |
|---|---|---|
| 1 | `speed_score` | ± 2.99 |
| 2 | `combine_position` | ± 2.13 |
| 3 | `vertical` | ± 1.43 |
| 4 | `forty` | ± 1.36 |
| 5 | `combine_weight` | ± 0.93 |
| — | Pruebas opcionales (`three_cone`, `bench_reps`, `short_shuttle`) | < 0.65 en conjunto |

**Interpretación:** el puntaje depende de la potencia ajustada a la masa corporal, más que de la velocidad o el peso por separado.

### Explicación individual

Cada predicción se descompone a partir del promedio de la liga. Ejemplo (Wyatt Milum, G; real 74, predicho 70.8):

- `combine_position`: +4.77
- `speed_score`: −4.54
- `combine_weight`: +1.11
- `vertical`: −1.07
- `ten_yd_split`: −1.06
- `forty`: −0.98
- `nfl_position`: +0.64
- `bench_reps`: −0.44

## Gobernanza y normativa

| Norma | Cómo se aplica |
|---|---|
| CRISP-DM / ISO/IEC 23053 | Ciclo de vida estructurado y reproducible |
| ISO/IEC 25012 (calidad del dato) | Integridad referencial, completitud y ausencia de duplicados |
| Prevención de data leakage | Exclusión de variables posteriores al Combine; preprocesadores ajustados solo en Train |
| NOM-151-SCFI-2016 | Lectura selectiva (`usecols`) sobre copias; los archivos originales no se alteran |
| LFPDPPP | Minimización y anonimización de datos personales antes del modelado |
| ISO/IEC 42001 y NIST AI RMF | Transparencia y auditabilidad mediante valores SHAP, global e individual |

## Limitaciones

- **Posible circularidad con el target.** El `ngs_athleticism_score` se deriva de mediciones de tracking del Combine, y `speed_score` combina peso y 40 yardas. Parte de la alta precisión puede reflejar que el modelo aprende una relación casi definicional. Conviene validar el modelo contra un resultado externo al score (por ejemplo, rendimiento en temporada regular).
- **Variables categóricas posteriores al Combine.** `nfl_position` se usa como predictor, pero se asigna después del Combine. Revisar si su inclusión cumple el principio de no-leakage que el reporte declara.
- **Tamaño de muestra.** Con 510 registros y 102 de prueba, las métricas tienen intervalos de confianza amplios.
- **Datos faltantes.** Las pruebas opcionales tienen más del 60% de ausencias. Su aporte es marginal y podría cambiar con mejor cobertura.
- **Generalización temporal.** No se evaluó la estabilidad del modelo entre generaciones; la validación se hizo con una partición aleatoria estratificada.
- **Uso en decisiones.** El modelo es una herramienta de apoyo para scouting, no un sustituto del criterio de los reclutadores.

## Reproducibilidad

Semilla fija: `RANDOM_STATE = 42`.

Dependencias típicas (ajustar según el entorno):

```bash
pip install pandas numpy scikit-learn shap matplotlib seaborn
```

Pasos generales del pipeline:

1. Cargar solo las columnas necesarias (`usecols`) desde una copia del archivo original.
2. Eliminar identificadores y datos personales; transformar `birth_date` en edad biológica.
3. Crear `speed_score` y excluir las variables de leakage y redundantes.
4. Partición 80/20 estratificada por `combine_position`.
5. Ajustar preprocesadores y modelos solo sobre Train; evaluar sobre Test una sola vez.
6. Calcular SHAP sobre Test (n = 102) para explicación global e individual.

> Nota: el reporte no incluye el código fuente ni la ruta de los datos. Agregar aquí la estructura del repositorio cuando esté disponible.

## Hoja de ruta

**Fase 2: Integración de sensores a 10 Hz**

- **`combine_tracking.csv`:** métricas cinemáticas de alta frecuencia durante el Combine (tasa máxima de desaceleración, eficiencia en cambios de dirección, tiempo de reacción inicial).
- **`player_play.csv`:** vinculación del perfil previo al Draft con desempeño real en temporada regular (separación en rutas, presión al quarterback, yards after catch).

Objetivo: validar si las métricas del Combine predicen rendimiento en campo, no solo la calificación NGS.
