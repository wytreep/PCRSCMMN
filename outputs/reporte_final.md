# Reporte final — Regresión polinómica sobre telemetría

**Versión:** Corte 3 — Entrega final  
**Módulo:** 3 — Orquestador final (`src/main_pipeline.py`)  
**Dataset crudo:** `data/raw/sample_telemetry.csv`  
**Repeticiones por benchmark:** 100  

## 1. Resumen ejecutivo

Se ejecutó el pipeline completo (limpieza → matrices → Cholesky → LU → Newton-Raphson → evaluación) sobre **2 caso(s)**, de los cuales **2** terminaron sin errores.

| Caso | Obs. | Parám. | R² | RMSE | κ(XᵀX) | Δβ máx. | Método más rápido |
|---|---:|---:|---:|---:|---:|---:|---|
| m1_volt_deg2 | 482 | 3 | 0.0019 | 2.939e+00 | 5.2e+02 | 4.6e-13 | LU Python puro |
| m2_vibration_deg1 | 484 | 2 | 0.0053 | 5.571e-01 | 1.9e+01 | 7.1e-15 | LU Python puro |

El ajuste se evalúa con el β de referencia (Cholesky); Δβ máx. es la mayor diferencia absoluta entre los coeficientes de Cholesky y los de LU en Python puro.

## 2. Pipeline ejecutado

```
data_prep.py       →  dataset limpio + X, XᵀX, Xᵀy, y  (.npy)
      ↓
cholesky_solver.py →  β (Cholesky) + comparativa vs LU numpy + gráfica
      ↓
lu_solver.py       →  β (LU Python puro) + benchmark de operaciones
      ↓
newton_raphson.py  →  umbral de saturación t* + validación vs scipy
      ↓
main_pipeline.py   →  métricas, validación cruzada y reporte final
```

| Etapa | Tiempo acumulado |
|---|---:|
| Preparación de datos (Corte 1) | 0.0730 s |
| Cholesky + comparativa (Corte 2) | 0.3844 s |
| LU Python puro + benchmark (Corte 2) | 0.0177 s |
| Newton-Raphson + validación (Corte 3) | 1.3681 s |
| Generación de reporte y tablas resumen | — |
| **Tiempo total del orquestador** | **1.9939 s** |

## 3. Calidad de datos (Corte 1)

| Métrica | Valor |
|---|---:|
| Filas crudas | 1,502 |
| Duplicados exactos eliminados | 2 |
| Valores nulos en sensores | 8 |
| Filas tras imputación por máquina | 1,500 |
| Outliers IQR eliminados | 53 |
| **Filas limpias finales** | **1,447** |
| Máquinas en el dataset limpio | 3 |
| Rango temporal | 2015-01-01 00:00:00 → 2015-01-21 19:00:00 |

Limpieza aplicada: eliminación de duplicados, imputación de nulos por máquina, filtro de outliers por IQR (k = 1.5) y normalización del eje temporal `t_norm` a [0, 1] por máquina.

## 4. Detalle por caso

### 4.1 machineID=1, sensor=volt, grado=2

- Observaciones: **482** · Parámetros: **3** · Rango de X: **3**
- Número de condición: **κ(XᵀX) = 5.198e+02**
- Ecuación ajustada: `P(t) = 170.337 + 0.964913·t - 0.544593·t^2`

**Coeficientes β (orden creciente de grado)**

| Grado | β Cholesky | β LU numpy | β LU Python puro | Diferencia abs. |
|---:|---:|---:|---:|---:|
| 0 | 170.3366234440 | 170.3366234440 | 170.3366234440 | 1.137e-13 |
| 1 | 0.9649134790 | 0.9649134790 | 0.9649134790 | 4.612e-13 |
| 2 | -0.5445925635 | -0.5445925635 | -0.5445925635 | 4.177e-13 |

**Métricas de ajuste (β de referencia)**

| Métrica | Valor |
|---|---:|
| R² | 0.0019 |
| RMSE | 2.939e+00 |
| MAE | 2.333e+00 |
| Error absoluto máximo | 8.001e+00 |
| Suma de cuadrados residual (SSE) | 4.165e+03 |
| Grados de libertad (n − p) | 479 |

**Comparación de solvers sobre XᵀX β = Xᵀy**

| Método | Tiempo (ms) | ‖XᵀXβ − Xᵀy‖ | Operaciones contadas | Costo teórico |
|---|---:|---:|---:|---:|
| Cholesky (numpy vectorizado) | 0.0485 | 0.000e+00 | — | ~n^3/3 (9) |
| LU (numpy, pivoteo parcial) | 0.0875 | 1.500e-11 | — | ~2n^3/3 (18) |
| LU (Python puro, pivoteo parcial) | 0.0057 | 1.500e-11 | 43 | ~2n^3/3 (18) |

**Umbral de saturación (Newton-Raphson)**

| Métrica | Valor |
|---|---:|
| Umbral objetivo | 100.0000 |
| t₀ (punto medio del cambio de signo) | 12.285000 |
| t* (raíz) | 12.285000703158 |
| Iteraciones | 2 |
| ¿Convergió? | Sí |
| Residual |P(t*) − umbral| | 0.000e+00 |
| Error vs scipy.brentq | 1.048e-13 |
| Equivalente en días | 255.4256 días |

El umbral se alcanza en t* = 12.285001 unidades de t_norm. Como una unidad equivale a 20.7917 días observados, la extrapolación es de aproximadamente 255.4256 días.

![Convergencia Newton-Raphson machineID=1, sensor=volt, grado=2](convergencia_nr_m1_volt_deg2.png)

_Gráfica: `convergencia_nr_m1_volt_deg2.png`_

**Diagnóstico**

- κ(XᵀX) = 5.198e+02: sistema bien condicionado; el error numérico amplificado por la matriz es pequeño.
- Validación cruzada correcta: Cholesky y LU coinciden con un error relativo de 3.713e-15 en los coeficientes β.
- R² = 0.0019: el polinomio explica poca varianza del sensor; considera otro grado o revisa si el sensor tiene tendencia polinómica.

![Ajuste machineID=1, sensor=volt, grado=2](ajuste_polinomio_m1_volt_deg2.png)

_Gráfica: `ajuste_polinomio_m1_volt_deg2.png`_

### 4.2 machineID=2, sensor=vibration, grado=1

- Observaciones: **484** · Parámetros: **2** · Rango de X: **2**
- Número de condición: **κ(XᵀX) = 1.935e+01**
- Ecuación ajustada: `P(t) = 41.1708 + 0.140892·t`

**Coeficientes β (orden creciente de grado)**

| Grado | β Cholesky | β LU numpy | β LU Python puro | Diferencia abs. |
|---:|---:|---:|---:|---:|
| 0 | 41.1708095115 | 41.1708095115 | 41.1708095115 | 7.105e-15 |
| 1 | 0.1408924920 | 0.1408924920 | 0.1408924920 | 0.000e+00 |

**Métricas de ajuste (β de referencia)**

| Métrica | Valor |
|---|---:|
| R² | 0.0053 |
| RMSE | 5.571e-01 |
| MAE | 4.392e-01 |
| Error absoluto máximo | 1.564e+00 |
| Suma de cuadrados residual (SSE) | 1.502e+02 |
| Grados de libertad (n − p) | 482 |

**Comparación de solvers sobre XᵀX β = Xᵀy**

| Método | Tiempo (ms) | ‖XᵀXβ − Xᵀy‖ | Operaciones contadas | Costo teórico |
|---|---:|---:|---:|---:|
| Cholesky (numpy vectorizado) | 0.0432 | 3.638e-12 | — | ~n^3/3 (2) |
| LU (numpy, pivoteo parcial) | 0.0353 | 1.819e-12 | — | ~2n^3/3 (5) |
| LU (Python puro, pivoteo parcial) | 0.0030 | 1.819e-12 | 17 | ~2n^3/3 (5) |

**Umbral de saturación (Newton-Raphson)**

_No se pudo calcular el umbral para este caso._

**Diagnóstico**

- κ(XᵀX) = 1.935e+01: sistema bien condicionado; el error numérico amplificado por la matriz es pequeño.
- Validación cruzada correcta: Cholesky y LU coinciden con un error relativo de 1.726e-16 en los coeficientes β.
- R² = 0.0053: el polinomio explica poca varianza del sensor; considera otro grado o revisa si el sensor tiene tendencia polinómica.
- No se pudo calcular el umbral de saturación: No se encontró cambio de signo en [0.0, 20.0]. Verifica el umbral o amplía el rango de escaneo con --scan-range.

![Ajuste machineID=2, sensor=vibration, grado=1](ajuste_polinomio_m2_vibration_deg1.png)

_Gráfica: `ajuste_polinomio_m2_vibration_deg1.png`_

## 5. Validación cruzada Cholesky ↔ LU

| Caso | ‖Δβ‖∞ | ‖Δβ‖₂ / ‖β_chol‖₂ | ¿Coinciden (≤ 1e-8)? |
|---|---:|---:|---|
| m1_volt_deg2 | 4.612e-13 | 3.713e-15 | Sí |
| m2_vibration_deg1 | 7.105e-15 | 1.726e-16 | Sí |

Ambos métodos resuelven el mismo sistema de ecuaciones normales, por lo que deben entregar los mismos coeficientes salvo error de redondeo. Una diferencia mayor a la tolerancia indicaría un problema de condicionamiento o un error de implementación.

## 6. Umbral de saturación (Newton-Raphson)

| Caso | Umbral | t* | Iter. | ¿Convergió? | Residual | Error vs scipy | Días equiv. |
|---|---:|---:|---:|---|---:|---:|---:|
| m1_volt_deg2 | 100.0000 | 12.285001 | 2 | Sí | 0.000e+00 | 1.048e-13 | 255.4256 |

Newton-Raphson resuelve f(t) = P(t) − umbral = 0. El t₀ se obtiene por cambio de signo en [0, 20] y el resultado se valida contra `scipy.optimize.brentq`. La extrapolación en días multiplica t* por la duración observada de la serie de cada máquina.

- **m1_volt_deg2:** t* = 12.285001 → ≈ 255.4256 días (≈ 8.3911 meses) desde el inicio del monitoreo.

## 7. Lectura de los resultados

- Condicionamiento: κ(XᵀX) va de **1.935e+01** a **5.198e+02**. La normalización de t a [0, 1] mantiene el sistema manejable para grados 1 y 2.
- Bondad de ajuste: R² entre **0.0019** y **0.0053** según el sensor y la máquina; el modelo es descriptivo de la tendencia, no un predictor de fallas.
- Costo algorítmico: el conteo de operaciones (independiente del lenguaje) confirma que Cholesky requiere aproximadamente la mitad de flops que LU; en sistemas 3×3 el tiempo de pared está dominado por el overhead de numpy, por lo que el benchmark de operaciones es la métrica más confiable.
- Trazabilidad: cada caso deja sus matrices, coeficientes, tablas y gráfica en `outputs/`, y este reporte se regenera con un solo comando.

## 8. Artefactos generados

| Archivo | Contenido |
|---|---|
| `resumen_coeficientes.csv` | Resumen de coeficientes β por caso (CSV) |
| `resumen_metricas.csv` | Resumen de métricas por caso (CSV) |
| `reporte_final.html` | Reporte final en HTML (autocontenido, gráficas embebidas) |
| `reporte_final.md` | Reporte final en Markdown (este archivo) |

Además, cada caso genera en `outputs/`:

- `comparativa_lu_cholesky_<caso>.csv` — Cholesky vs LU (numpy): tiempo, residual, κ.
- `benchmark_lu_cholesky_<caso>.csv` — LU Python puro vs Cholesky: tiempo y operaciones.
- `coeficientes_lu_<caso>.csv` — β obtenidos por LU en Python puro.
- `ajuste_polinomio_<caso>.png` — datos de telemetría y P(t) ajustado.
- `umbral_saturacion_<caso>.csv` — t*, iteraciones, residual y error vs scipy.
- `iteraciones_nr_<caso>.csv` — historial de iteraciones de Newton-Raphson.
- `convergencia_nr_<caso>.png` — convergencia del residual y trayectoria de t.

El primer caso además escribe los nombres canónicos (`comparativa_lu_cholesky.csv`, `benchmark_lu_cholesky.csv`, `coeficientes_lu.csv`, `ajuste_polinomio.png`, `umbral_saturacion.csv`, `iteraciones_nr.csv`, `convergencia_nr.png`) para no romper los comandos documentados de los módulos de los cortes 2 y 3.

## 9. Reproducibilidad

```bash
python src/main_pipeline.py --configs "1:volt:2,2:vibration:1" --repeats 100 --pdf
```

Entorno: Python 3.13.12 · numpy 2.4.3 · pandas 3.1.0 · scipy 1.18.1 · Windows-11-10.0.26200-SP0.
