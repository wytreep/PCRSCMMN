# Reporte final — Regresión polinómica sobre telemetría

**Versión:** Corte 3 — Entrega final  
**Módulo:** 3 — Orquestador final (`src/main_pipeline.py`)  
**Dataset crudo:** `data/raw/PdM_telemetry.csv`  
**Repeticiones por benchmark:** 50  

## 1. Resumen ejecutivo

Se ejecutó el pipeline completo (limpieza → matrices → Cholesky → LU → Newton-Raphson → evaluación) sobre **6 caso(s)**, de los cuales **6** terminaron sin errores.

| Caso | Obs. | Parám. | R² | RMSE | κ(XᵀX) | Δβ máx. | Método más rápido |
|---|---:|---:|---:|---:|---:|---:|---|
| m1_volt_deg2 | 8334 | 3 | 0.0012 | 1.472e+01 | 5.3e+02 | 2.5e-12 | LU Python puro |
| m5_volt_deg2 | 8327 | 3 | 8.471e-04 | 1.516e+01 | 5.2e+02 | 7.4e-14 | LU Python puro |
| m6_volt_deg2 | 8383 | 3 | 3.225e-04 | 1.490e+01 | 5.2e+02 | 3.2e-12 | LU Python puro |
| m8_volt_deg2 | 8349 | 3 | 0.0020 | 1.498e+01 | 5.2e+02 | 1.9e-12 | LU Python puro |
| m9_volt_deg2 | 8393 | 3 | 1.012e-04 | 1.514e+01 | 5.2e+02 | 1.4e-12 | LU Python puro |
| m10_volt_deg2 | 8340 | 3 | 0.0012 | 1.481e+01 | 5.3e+02 | 8.9e-13 | LU Python puro |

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
| Preparación de datos (Corte 1) | 37.9037 s |
| Cholesky + comparativa (Corte 2) | 1.8796 s |
| LU Python puro + benchmark (Corte 2) | 0.0497 s |
| Newton-Raphson + validación (Corte 3) | 3.9470 s |
| Generación de reporte y tablas resumen | — |
| **Tiempo total del orquestador** | **47.5004 s** |

## 3. Calidad de datos (Corte 1)

| Métrica | Valor |
|---|---:|
| Filas crudas | 876,100 |
| Duplicados exactos eliminados | 0 |
| Valores nulos en sensores | 0 |
| Filas tras imputación por máquina | 876,100 |
| Outliers IQR eliminados | 41,730 |
| **Filas limpias finales** | **834,370** |
| Máquinas en el dataset limpio | 100 |
| Rango temporal | 2015-01-01 06:00:00 → 2016-01-01 06:00:00 |

Limpieza aplicada: eliminación de duplicados, imputación de nulos por máquina, filtro de outliers por IQR (k = 1.5) y normalización del eje temporal `t_norm` a [0, 1] por máquina.

## 4. Detalle por caso

### 4.1 machineID=1, sensor=volt, grado=2

- Observaciones: **8334** · Parámetros: **3** · Rango de X: **3**
- Número de condición: **κ(XᵀX) = 5.282e+02**
- Ecuación ajustada: `P(t) = 172.232 - 6.156·t + 4.92077·t^2`

**Coeficientes β (orden creciente de grado)**

| Grado | β Cholesky | β LU numpy | β LU Python puro | Diferencia abs. |
|---:|---:|---:|---:|---:|
| 0 | 172.2322713919 | 172.2322713919 | 172.2322713919 | 5.400e-13 |
| 1 | -6.1559969832 | -6.1559969832 | -6.1559969832 | 2.497e-12 |
| 2 | 4.9207713637 | 4.9207713637 | 4.9207713637 | 2.254e-12 |

**Métricas de ajuste (β de referencia)**

| Métrica | Valor |
|---|---:|
| R² | 0.0012 |
| RMSE | 1.472e+01 |
| MAE | 1.186e+01 |
| Error absoluto máximo | 4.182e+01 |
| Suma de cuadrados residual (SSE) | 1.806e+06 |
| Grados de libertad (n − p) | 8331 |

**Comparación de solvers sobre XᵀX β = Xᵀy**

| Método | Tiempo (ms) | ‖XᵀXβ − Xᵀy‖ | Operaciones contadas | Costo teórico |
|---|---:|---:|---:|---:|
| Cholesky (numpy vectorizado) | 0.0476 | 4.835e-10 | — | ~n^3/3 (9) |
| LU (numpy, pivoteo parcial) | 0.0791 | 2.603e-10 | — | ~2n^3/3 (18) |
| LU (Python puro, pivoteo parcial) | 0.0065 | 2.603e-10 | 43 | ~2n^3/3 (18) |

**Umbral de saturación (Newton-Raphson)**

_No se pudo calcular el umbral para este caso._

**Diagnóstico**

- κ(XᵀX) = 5.282e+02: sistema bien condicionado; el error numérico amplificado por la matriz es pequeño.
- Validación cruzada correcta: Cholesky y LU coinciden con un error relativo de 1.976e-14 en los coeficientes β.
- R² = 0.0012: el polinomio explica poca varianza del sensor; considera otro grado o revisa si el sensor tiene tendencia polinómica.
- No se pudo calcular el umbral de saturación: No se encontró cambio de signo en [0.0, 20.0]. Verifica el umbral o amplía el rango de escaneo con --scan-range.

![Ajuste machineID=1, sensor=volt, grado=2](ajuste_polinomio_m1_volt_deg2.png)

_Gráfica: `ajuste_polinomio_m1_volt_deg2.png`_

### 4.2 machineID=5, sensor=volt, grado=2

- Observaciones: **8327** · Parámetros: **3** · Rango de X: **3**
- Número de condición: **κ(XᵀX) = 5.219e+02**
- Ecuación ajustada: `P(t) = 170.133 + 5.4485·t - 5.78412·t^2`

**Coeficientes β (orden creciente de grado)**

| Grado | β Cholesky | β LU numpy | β LU Python puro | Diferencia abs. |
|---:|---:|---:|---:|---:|
| 0 | 170.1334981723 | 170.1334981723 | 170.1334981723 | 0.000e+00 |
| 1 | 5.4485045740 | 5.4485045740 | 5.4485045740 | 7.372e-14 |
| 2 | -5.7841215624 | -5.7841215624 | -5.7841215624 | 7.017e-14 |

**Métricas de ajuste (β de referencia)**

| Métrica | Valor |
|---|---:|
| R² | 8.471e-04 |
| RMSE | 1.516e+01 |
| MAE | 1.221e+01 |
| Error absoluto máximo | 4.245e+01 |
| Suma de cuadrados residual (SSE) | 1.914e+06 |
| Grados de libertad (n − p) | 8324 |

**Comparación de solvers sobre XᵀX β = Xᵀy**

| Método | Tiempo (ms) | ‖XᵀXβ − Xᵀy‖ | Operaciones contadas | Costo teórico |
|---|---:|---:|---:|---:|
| Cholesky (numpy vectorizado) | 0.0500 | 0.000e+00 | — | ~n^3/3 (9) |
| LU (numpy, pivoteo parcial) | 0.0677 | 1.302e-10 | — | ~2n^3/3 (18) |
| LU (Python puro, pivoteo parcial) | 0.0059 | 1.302e-10 | 43 | ~2n^3/3 (18) |

**Umbral de saturación (Newton-Raphson)**

| Métrica | Valor |
|---|---:|
| Umbral objetivo | 100.0000 |
| t₀ (punto medio del cambio de signo) | 3.985000 |
| t* (raíz) | 3.984818869422 |
| Iteraciones | 3 |
| ¿Convergió? | Sí |
| Residual |P(t*) − umbral| | 0.000e+00 |
| Error vs scipy.brentq | 0.000e+00 |
| Equivalente en días | 1449.8099 días |

El umbral se alcanza en t* = 3.984819 unidades de t_norm. Como una unidad equivale a 363.8333 días observados, la extrapolación es de aproximadamente 1449.8099 días.

![Convergencia Newton-Raphson machineID=5, sensor=volt, grado=2](convergencia_nr_m5_volt_deg2.png)

_Gráfica: `convergencia_nr_m5_volt_deg2.png`_

**Diagnóstico**

- κ(XᵀX) = 5.219e+02: sistema bien condicionado; el error numérico amplificado por la matriz es pequeño.
- Validación cruzada correcta: Cholesky y LU coinciden con un error relativo de 5.975e-16 en los coeficientes β.
- R² = 8.471e-04: el polinomio explica poca varianza del sensor; considera otro grado o revisa si el sensor tiene tendencia polinómica.

![Ajuste machineID=5, sensor=volt, grado=2](ajuste_polinomio_m5_volt_deg2.png)

_Gráfica: `ajuste_polinomio_m5_volt_deg2.png`_

### 4.3 machineID=6, sensor=volt, grado=2

- Observaciones: **8383** · Parámetros: **3** · Rango de X: **3**
- Número de condición: **κ(XᵀX) = 5.213e+02**
- Ecuación ajustada: `P(t) = 169.906 + 1.39461·t - 0.476964·t^2`

**Coeficientes β (orden creciente de grado)**

| Grado | β Cholesky | β LU numpy | β LU Python puro | Diferencia abs. |
|---:|---:|---:|---:|---:|
| 0 | 169.9061599341 | 169.9061599341 | 169.9061599341 | 5.400e-13 |
| 1 | 1.3946118730 | 1.3946118730 | 1.3946118730 | 3.238e-12 |
| 2 | -0.4769643655 | -0.4769643655 | -0.4769643655 | 3.170e-12 |

**Métricas de ajuste (β de referencia)**

| Métrica | Valor |
|---|---:|
| R² | 3.225e-04 |
| RMSE | 1.490e+01 |
| MAE | 1.201e+01 |
| Error absoluto máximo | 4.179e+01 |
| Suma de cuadrados residual (SSE) | 1.860e+06 |
| Grados de libertad (n − p) | 8380 |

**Comparación de solvers sobre XᵀX β = Xᵀy**

| Método | Tiempo (ms) | ‖XᵀXβ − Xᵀy‖ | Operaciones contadas | Costo teórico |
|---|---:|---:|---:|---:|
| Cholesky (numpy vectorizado) | 0.0592 | 5.821e-11 | — | ~n^3/3 (9) |
| LU (numpy, pivoteo parcial) | 0.0930 | 2.667e-10 | — | ~2n^3/3 (18) |
| LU (Python puro, pivoteo parcial) | 0.0141 | 2.667e-10 | 43 | ~2n^3/3 (18) |

**Umbral de saturación (Newton-Raphson)**

| Métrica | Valor |
|---|---:|
| Umbral objetivo | 100.0000 |
| t₀ (punto medio del cambio de signo) | 13.655000 |
| t* (raíz) | 13.656313155951 |
| Iteraciones | 3 |
| ¿Convergió? | Sí |
| Residual |P(t*) − umbral| | 0.000e+00 |
| Error vs scipy.brentq | 0.000e+00 |
| Equivalente en días | 4982.2782 días |

El umbral se alcanza en t* = 13.656313 unidades de t_norm. Como una unidad equivale a 364.8333 días observados, la extrapolación es de aproximadamente 4982.2782 días.

![Convergencia Newton-Raphson machineID=6, sensor=volt, grado=2](convergencia_nr_m6_volt_deg2.png)

_Gráfica: `convergencia_nr_m6_volt_deg2.png`_

**Diagnóstico**

- κ(XᵀX) = 5.213e+02: sistema bien condicionado; el error numérico amplificado por la matriz es pequeño.
- Validación cruzada correcta: Cholesky y LU coinciden con un error relativo de 2.686e-14 en los coeficientes β.
- R² = 3.225e-04: el polinomio explica poca varianza del sensor; considera otro grado o revisa si el sensor tiene tendencia polinómica.

![Ajuste machineID=6, sensor=volt, grado=2](ajuste_polinomio_m6_volt_deg2.png)

_Gráfica: `ajuste_polinomio_m6_volt_deg2.png`_

### 4.4 machineID=8, sensor=volt, grado=2

- Observaciones: **8349** · Parámetros: **3** · Rango de X: **3**
- Número de condición: **κ(XᵀX) = 5.224e+02**
- Ecuación ajustada: `P(t) = 170.338 + 4.39587·t - 6.06861·t^2`

**Coeficientes β (orden creciente de grado)**

| Grado | β Cholesky | β LU numpy | β LU Python puro | Diferencia abs. |
|---:|---:|---:|---:|---:|
| 0 | 170.3378313161 | 170.3378313161 | 170.3378313161 | 3.695e-13 |
| 1 | 4.3958705845 | 4.3958705845 | 4.3958705845 | 1.910e-12 |
| 2 | -6.0686124599 | -6.0686124599 | -6.0686124599 | 1.694e-12 |

**Métricas de ajuste (β de referencia)**

| Métrica | Valor |
|---|---:|
| R² | 0.0020 |
| RMSE | 1.498e+01 |
| MAE | 1.208e+01 |
| Error absoluto máximo | 4.207e+01 |
| Suma de cuadrados residual (SSE) | 1.873e+06 |
| Grados de libertad (n − p) | 8346 |

**Comparación de solvers sobre XᵀX β = Xᵀy**

| Método | Tiempo (ms) | ‖XᵀXβ − Xᵀy‖ | Operaciones contadas | Costo teórico |
|---|---:|---:|---:|---:|
| Cholesky (numpy vectorizado) | 0.0523 | 5.821e-11 | — | ~n^3/3 (9) |
| LU (numpy, pivoteo parcial) | 0.0837 | 1.302e-10 | — | ~2n^3/3 (18) |
| LU (Python puro, pivoteo parcial) | 0.0059 | 1.302e-10 | 43 | ~2n^3/3 (18) |

**Umbral de saturación (Newton-Raphson)**

| Métrica | Valor |
|---|---:|
| Umbral objetivo | 100.0000 |
| t₀ (punto medio del cambio de signo) | 3.785000 |
| t* (raíz) | 3.785863899011 |
| Iteraciones | 3 |
| ¿Convergió? | Sí |
| Residual |P(t*) − umbral| | 1.421e-14 |
| Error vs scipy.brentq | 0.000e+00 |
| Equivalente en días | 1381.8403 días |

El umbral se alcanza en t* = 3.785864 unidades de t_norm. Como una unidad equivale a 365.0000 días observados, la extrapolación es de aproximadamente 1381.8403 días.

![Convergencia Newton-Raphson machineID=8, sensor=volt, grado=2](convergencia_nr_m8_volt_deg2.png)

_Gráfica: `convergencia_nr_m8_volt_deg2.png`_

**Diagnóstico**

- κ(XᵀX) = 5.224e+02: sistema bien condicionado; el error numérico amplificado por la matriz es pequeño.
- Validación cruzada correcta: Cholesky y LU coinciden con un error relativo de 1.513e-14 en los coeficientes β.
- R² = 0.0020: el polinomio explica poca varianza del sensor; considera otro grado o revisa si el sensor tiene tendencia polinómica.

![Ajuste machineID=8, sensor=volt, grado=2](ajuste_polinomio_m8_volt_deg2.png)

_Gráfica: `ajuste_polinomio_m8_volt_deg2.png`_

### 4.5 machineID=9, sensor=volt, grado=2

- Observaciones: **8393** · Parámetros: **3** · Rango de X: **3**
- Número de condición: **κ(XᵀX) = 5.221e+02**
- Ecuación ajustada: `P(t) = 170.182 + 2.06047·t - 1.82811·t^2`

**Coeficientes β (orden creciente de grado)**

| Grado | β Cholesky | β LU numpy | β LU Python puro | Diferencia abs. |
|---:|---:|---:|---:|---:|
| 0 | 170.1815579316 | 170.1815579316 | 170.1815579316 | 3.126e-13 |
| 1 | 2.0604658205 | 2.0604658205 | 2.0604658205 | 1.426e-12 |
| 2 | -1.8281058396 | -1.8281058396 | -1.8281058396 | 1.260e-12 |

**Métricas de ajuste (β de referencia)**

| Métrica | Valor |
|---|---:|
| R² | 1.012e-04 |
| RMSE | 1.514e+01 |
| MAE | 1.220e+01 |
| Error absoluto máximo | 4.257e+01 |
| Suma de cuadrados residual (SSE) | 1.923e+06 |
| Grados de libertad (n − p) | 8390 |

**Comparación de solvers sobre XᵀX β = Xᵀy**

| Método | Tiempo (ms) | ‖XᵀXβ − Xᵀy‖ | Operaciones contadas | Costo teórico |
|---|---:|---:|---:|---:|
| Cholesky (numpy vectorizado) | 0.0515 | 2.667e-10 | — | ~n^3/3 (9) |
| LU (numpy, pivoteo parcial) | 0.0626 | 2.603e-10 | — | ~2n^3/3 (18) |
| LU (Python puro, pivoteo parcial) | 0.0056 | 2.603e-10 | 43 | ~2n^3/3 (18) |

**Umbral de saturación (Newton-Raphson)**

| Métrica | Valor |
|---|---:|
| Umbral objetivo | 100.0000 |
| t₀ (punto medio del cambio de signo) | 6.785000 |
| t* (raíz) | 6.785119872908 |
| Iteraciones | 3 |
| ¿Convergió? | Sí |
| Residual |P(t*) − umbral| | 0.000e+00 |
| Error vs scipy.brentq | 0.000e+00 |
| Equivalente en días | 2476.2860 días |

El umbral se alcanza en t* = 6.785120 unidades de t_norm. Como una unidad equivale a 364.9583 días observados, la extrapolación es de aproximadamente 2476.2860 días.

![Convergencia Newton-Raphson machineID=9, sensor=volt, grado=2](convergencia_nr_m9_volt_deg2.png)

_Gráfica: `convergencia_nr_m9_volt_deg2.png`_

**Diagnóstico**

- κ(XᵀX) = 5.221e+02: sistema bien condicionado; el error numérico amplificado por la matriz es pequeño.
- Validación cruzada correcta: Cholesky y LU coinciden con un error relativo de 1.133e-14 en los coeficientes β.
- R² = 1.012e-04: el polinomio explica poca varianza del sensor; considera otro grado o revisa si el sensor tiene tendencia polinómica.

![Ajuste machineID=9, sensor=volt, grado=2](ajuste_polinomio_m9_volt_deg2.png)

_Gráfica: `ajuste_polinomio_m9_volt_deg2.png`_

### 4.6 machineID=10, sensor=volt, grado=2

- Observaciones: **8340** · Parámetros: **3** · Rango de X: **3**
- Número de condición: **κ(XᵀX) = 5.291e+02**
- Ecuación ajustada: `P(t) = 169.67 + 6.19089·t - 6.62765·t^2`

**Coeficientes β (orden creciente de grado)**

| Grado | β Cholesky | β LU numpy | β LU Python puro | Diferencia abs. |
|---:|---:|---:|---:|---:|
| 0 | 169.6695439797 | 169.6695439797 | 169.6695439797 | 1.421e-13 |
| 1 | 6.1908898504 | 6.1908898504 | 6.1908898504 | 8.926e-13 |
| 2 | -6.6276451176 | -6.6276451176 | -6.6276451176 | 8.473e-13 |

**Métricas de ajuste (β de referencia)**

| Métrica | Valor |
|---|---:|
| R² | 0.0012 |
| RMSE | 1.481e+01 |
| MAE | 1.197e+01 |
| Error absoluto máximo | 4.145e+01 |
| Suma de cuadrados residual (SSE) | 1.829e+06 |
| Grados de libertad (n − p) | 8337 |

**Comparación de solvers sobre XᵀX β = Xᵀy**

| Método | Tiempo (ms) | ‖XᵀXβ − Xᵀy‖ | Operaciones contadas | Costo teórico |
|---|---:|---:|---:|---:|
| Cholesky (numpy vectorizado) | 0.0635 | 2.667e-10 | — | ~n^3/3 (9) |
| LU (numpy, pivoteo parcial) | 0.0870 | 5.821e-11 | — | ~2n^3/3 (18) |
| LU (Python puro, pivoteo parcial) | 0.0107 | 5.821e-11 | 43 | ~2n^3/3 (18) |

**Umbral de saturación (Newton-Raphson)**

| Métrica | Valor |
|---|---:|
| Umbral objetivo | 100.0000 |
| t₀ (punto medio del cambio de signo) | 3.745000 |
| t* (raíz) | 3.742733126269 |
| Iteraciones | 3 |
| ¿Convergió? | Sí |
| Residual |P(t*) − umbral| | 0.000e+00 |
| Error vs scipy.brentq | 0.000e+00 |
| Equivalente en días | 1366.0976 días |

El umbral se alcanza en t* = 3.742733 unidades de t_norm. Como una unidad equivale a 365.0000 días observados, la extrapolación es de aproximadamente 1366.0976 días.

![Convergencia Newton-Raphson machineID=10, sensor=volt, grado=2](convergencia_nr_m10_volt_deg2.png)

_Gráfica: `convergencia_nr_m10_volt_deg2.png`_

**Diagnóstico**

- κ(XᵀX) = 5.291e+02: sistema bien condicionado; el error numérico amplificado por la matriz es pequeño.
- Validación cruzada correcta: Cholesky y LU coinciden con un error relativo de 7.292e-15 en los coeficientes β.
- R² = 0.0012: el polinomio explica poca varianza del sensor; considera otro grado o revisa si el sensor tiene tendencia polinómica.

![Ajuste machineID=10, sensor=volt, grado=2](ajuste_polinomio_m10_volt_deg2.png)

_Gráfica: `ajuste_polinomio_m10_volt_deg2.png`_

## 5. Validación cruzada Cholesky ↔ LU

| Caso | ‖Δβ‖∞ | ‖Δβ‖₂ / ‖β_chol‖₂ | ¿Coinciden (≤ 1e-8)? |
|---|---:|---:|---|
| m1_volt_deg2 | 2.497e-12 | 1.976e-14 | Sí |
| m5_volt_deg2 | 7.372e-14 | 5.975e-16 | Sí |
| m6_volt_deg2 | 3.238e-12 | 2.686e-14 | Sí |
| m8_volt_deg2 | 1.910e-12 | 1.513e-14 | Sí |
| m9_volt_deg2 | 1.426e-12 | 1.133e-14 | Sí |
| m10_volt_deg2 | 8.926e-13 | 7.292e-15 | Sí |

Ambos métodos resuelven el mismo sistema de ecuaciones normales, por lo que deben entregar los mismos coeficientes salvo error de redondeo. Una diferencia mayor a la tolerancia indicaría un problema de condicionamiento o un error de implementación.

## 6. Umbral de saturación (Newton-Raphson)

| Caso | Umbral | t* | Iter. | ¿Convergió? | Residual | Error vs scipy | Días equiv. |
|---|---:|---:|---:|---|---:|---:|---:|
| m5_volt_deg2 | 100.0000 | 3.984819 | 3 | Sí | 0.000e+00 | 0.000e+00 | 1449.8099 |
| m6_volt_deg2 | 100.0000 | 13.656313 | 3 | Sí | 0.000e+00 | 0.000e+00 | 4982.2782 |
| m8_volt_deg2 | 100.0000 | 3.785864 | 3 | Sí | 1.421e-14 | 0.000e+00 | 1381.8403 |
| m9_volt_deg2 | 100.0000 | 6.785120 | 3 | Sí | 0.000e+00 | 0.000e+00 | 2476.2860 |
| m10_volt_deg2 | 100.0000 | 3.742733 | 3 | Sí | 0.000e+00 | 0.000e+00 | 1366.0976 |

Newton-Raphson resuelve f(t) = P(t) − umbral = 0. El t₀ se obtiene por cambio de signo en [0, 20] y el resultado se valida contra `scipy.optimize.brentq`. La extrapolación en días multiplica t* por la duración observada de la serie de cada máquina.

- **m5_volt_deg2:** t* = 3.984819 → ≈ 1449.8099 días (≈ 47.6284 meses) desde el inicio del monitoreo.
- **m6_volt_deg2:** t* = 13.656313 → ≈ 4982.2782 días (≈ 163.6754 meses) desde el inicio del monitoreo.
- **m8_volt_deg2:** t* = 3.785864 → ≈ 1381.8403 días (≈ 45.3955 meses) desde el inicio del monitoreo.
- **m9_volt_deg2:** t* = 6.785120 → ≈ 2476.2860 días (≈ 81.3497 meses) desde el inicio del monitoreo.
- **m10_volt_deg2:** t* = 3.742733 → ≈ 1366.0976 días (≈ 44.8784 meses) desde el inicio del monitoreo.

## 7. Lectura de los resultados

- Condicionamiento: κ(XᵀX) va de **5.213e+02** a **5.291e+02**. La normalización de t a [0, 1] mantiene el sistema manejable para grados 1 y 2.
- Bondad de ajuste: R² entre **1.012e-04** y **0.0020** según el sensor y la máquina; el modelo es descriptivo de la tendencia, no un predictor de fallas.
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
python src/main_pipeline.py --configs "1:volt:2,5:volt:2,6:volt:2,8:volt:2,9:volt:2,10:volt:2" --repeats 50 --raw-path "C:/Users/carab/OneDrive/Documentos/Metodos Numericos/PROYECTO ACTUALIZADO/telemetry-project/data/raw/PdM_telemetry.csv" --processed-path "C:/Users/carab/OneDrive/Documentos/Metodos Numericos/PROYECTO ACTUALIZADO/telemetry-project/data/processed/dataset_limpio_azure.csv" --matrices-dir "C:/Users/carab/OneDrive/Documentos/Metodos Numericos/PROYECTO ACTUALIZADO/telemetry-project/outputs_azure/matrices" --outputs-dir "C:/Users/carab/OneDrive/Documentos/Metodos Numericos/PROYECTO ACTUALIZADO/telemetry-project/outputs_azure" --report-out "C:/Users/carab/OneDrive/Documentos/Metodos Numericos/PROYECTO ACTUALIZADO/telemetry-project/outputs_azure/reporte_final.md" --pdf
```

Entorno: Python 3.13.12 · numpy 2.4.3 · pandas 3.1.0 · scipy 1.18.1 · Windows-11-10.0.26200-SP0.
