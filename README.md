# Telemetry Regression Project

Proyecto de regresión polinómica sobre datos de telemetría de máquinas.
Responsable de este módulo: **N. Sebastián Ampudia** (Data Engineer / Tech Lead).

Repositorio: https://github.com/wytreep/PCRSCMMN.git

## Dataset

**Microsoft Azure Predictive Maintenance** (Kaggle, autor `arnabbiswas1`)
https://www.kaggle.com/datasets/arnabbiswas1/microsoft-azure-predictive-maintenance

Archivo relevante: `PdM_telemetry.csv`
- 100 máquinas monitoreadas durante 1 año, lecturas horarias.
- Columnas: `datetime`, `machineID`, `volt`, `rotate`, `pressure`, `vibration`.

### Cómo obtener el dataset real

```bash
py -3 -m pip install kaggle
# configura tu ~/.kaggle/kaggle.json con tu API token de Kaggle
kaggle datasets download -d arnabbiswas1/microsoft-azure-predictive-maintenance -p data/raw --unzip
```

Mientras tanto, este repo incluye `data/raw/sample_telemetry.csv`: un dataset
**sintético** con el mismo esquema, generado solo para poder correr y probar
el pipeline localmente sin depender de la descarga real.

## Estructura del repositorio

```
telemetry-project/
├── data/
│   ├── raw/                # datos crudos (no versionar el CSV real, ver .gitignore)
│   │   └── sample_telemetry.csv
│   └── processed/          # datos limpios generados por el pipeline
│       ├── dataset_limpio.csv
│       └── dataset_limpio_azure.csv   # generado local, no versionado (92 MB)
├── src/
│   ├── data_prep.py        # Corte 1: limpieza + construcción de matrices
│   ├── cholesky_solver.py  # Corte 2: Cholesky + comparativa LU vs Cholesky
│   ├── lu_solver.py        # Corte 2: LU en Python puro + benchmark
│   ├── newton_raphson.py   # Corte 3: umbral de saturación + validación vs scipy
│   ├── report_common.py    # Corte 3: formato, tablas, PDF y diagnósticos
│   ├── report_markdown.py  # Corte 3: render del reporte Markdown
│   ├── report_html.py      # Corte 3: render del reporte HTML
│   └── main_pipeline.py    # Corte 3: orquestador + métricas + CLI
├── outputs/
│   ├── matrices/           # X, X^T X, X^T y, y (.npy) por caso (no versionado)
│   ├── reporte_final.md    # reporte final (Markdown)
│   ├── reporte_final.html  # reporte final (HTML autocontenido)
│   ├── reporte_final.pdf   # reporte final (PDF A4, con --pdf)
│   └── resumen_*.csv       # métricas y coeficientes consolidados
├── notebooks/               # exploración (EDA), no código de producción
├── requirements.txt
├── .gitignore
└── README.md
```

## Uso

```bash
py -3 -m pip install -r requirements.txt

py -3 src/data_prep.py \
    --raw-path data/raw/sample_telemetry.csv \
    --machine-id 1 \
    --sensor volt \
    --degree 2
```

Esto genera:
- `data/processed/dataset_limpio.csv` — dataset completo, limpio (todas las máquinas).
- `outputs/matrices/X_m{id}_{sensor}_deg{n}.npy` — matriz de Vandermonde.
- `outputs/matrices/XtX_m{id}_{sensor}_deg{n}.npy` — `X^T X`.
- `outputs/matrices/Xty_m{id}_{sensor}_deg{n}.npy` — `X^T y`.
- `outputs/matrices/y_m{id}_{sensor}_deg{n}.npy` — vector objetivo.

Resolver el sistema de ecuaciones normales para obtener los coeficientes del
polinomio de ajuste:

```python
import numpy as np
XtX = np.load("outputs/matrices/XtX_m1_volt_deg2.npy")
Xty = np.load("outputs/matrices/Xty_m1_volt_deg2.npy")
beta = np.linalg.solve(XtX, Xty)
```

## Limpieza aplicada

1. Eliminación de duplicados exactos.
2. Manejo de nulos: interpolación por máquina en cada sensor.
3. Eliminación de outliers por máquina y por sensor usando el criterio de
   rango intercuartílico (IQR, `k=1.5`).
4. Normalización del eje temporal (`t_norm`) a `[0, 1]` por máquina, a partir
   de las horas transcurridas desde el primer registro de esa máquina.

## Corte 2 — Cholesky, LU y ajuste polinómico

Responsable de esta parte: **Yeison S. Montaño** (Backend Dev · Cholesky).
Módulo: `src/cholesky_solver.py`. Consume las matrices `X`, `X^T X`, `X^T y`
generadas en el Corte 1 (`src/data_prep.py`).

Implementa **desde cero** (sin `numpy.linalg.cholesky` ni `scipy`):
- Factorización de Cholesky (`A = L L^T`) para matrices simétricas definidas
  positivas como `X^T X`.
- Factorización LU con pivoteo parcial (`P A = L U`), usada como referencia
  comparativa.
- Sustitución hacia adelante y hacia atrás para resolver los sistemas
  triangulares resultantes.

### Uso

```bash
py -3 src/cholesky_solver.py \
    --matrices-dir outputs/matrices \
    --machine-id 1 --sensor volt --degree 2 \
    --repeats 200
```

Genera:
- `outputs/comparativa_lu_cholesky.csv` — tabla comparativa LU vs Cholesky.
- `outputs/ajuste_polinomio.png` — gráfica de `P(t)` ajustado sobre los datos
  reales de telemetría.

### Análisis comparativo LU vs Cholesky

| Métrica | Cholesky | LU (pivoteo parcial) |
|---|---|---|
| Costo teórico | ~n³/3 flops | ~2n³/3 flops (2× más caro) |
| Aplica a | solo matrices simétricas definidas positivas | cualquier matriz cuadrada no singular |
| Estabilidad numérica | muy buena en matrices SPD; no requiere pivoteo porque los pivotes siempre son positivos | requiere pivoteo parcial para ser estable; sin pivotear puede fallar con pivotes pequeños/cero |
| Número de condición `κ(X^T X)` | mismo valor para ambos métodos (depende de la matriz, no del solver); valores altos de `κ` amplifican el error numérico en la solución de `β`, independientemente del método usado |

En la corrida de ejemplo (machineID=1, sensor `volt`, grado 2) sobre datos
reales del pipeline, Cholesky resultó ~2× más rápido que LU y con menor
error residual — consistente con la teoría, ya que Cholesky explota la
simetría de `X^T X` y evita el trabajo redundante de LU genérico.

**Nota sobre condicionamiento:** si `κ(X^T X)` es muy grande (matriz mal
condicionada, por ejemplo con grados de polinomio altos o `t` sin normalizar),
ambos métodos amplifican el error numérico por igual, ya que `κ` es una
propiedad de la matriz, no del algoritmo de solución. Por eso normalizar `t`
a `[0, 1]` (hecho en el Corte 1) es importante: reduce el número de condición
de la matriz de Vandermonde.

## Corte 2 (parte 2) — LU en Python puro y benchmark

Responsable de esta parte: **Edwin A. Carabali** (Backend Dev · LU Decomposition).
Módulo: `src/lu_solver.py`. Consume `X^T X` y `X^T y` del Corte 1.

Implementa **en Python puro** (listas anidadas, sin `numpy.linalg` ni ninguna
función de álgebra lineal resuelta):
- Factorización LU con pivoteo parcial (`P A = L U`), validada tanto contra
  `numpy.linalg.solve` como con una matriz **no simétrica** (para confirmar
  que el pivoteo parcial es genuino y no depende de que la matriz sea SPD).
- Sustitución progresiva y regresiva, para obtener los coeficientes `β` del
  polinomio a partir de las ecuaciones normales.
- Un contador explícito de operaciones aritméticas (multiplicaciones/
  divisiones y sumas/restas) durante la factorización y las sustituciones.

numpy solo se usa para leer los `.npy` del Corte 1 y para ejecutar la
implementación de Cholesky (de `cholesky_solver.py`) dentro del benchmark
comparativo — el algoritmo de LU en sí no llama a ninguna función de numpy.

### Uso

```bash
py -3 src/lu_solver.py \
    --matrices-dir outputs/matrices \
    --machine-id 1 --sensor volt --degree 2 \
    --repeats 50
```

Genera:
- `outputs/coeficientes_lu.csv` — coeficientes `β` del polinomio (vía LU puro).
- `outputs/benchmark_lu_cholesky.csv` — tiempo de ejecución y conteo de
  operaciones, LU (Python puro) vs Cholesky (implementado).

### Resultado y una observación importante sobre el benchmark

Con los datos reales (machineID=1, sensor `volt`, grado 2 → sistema 3×3), los
coeficientes `β` obtenidos por LU puro coinciden (hasta el redondeo) con los
obtenidos por Cholesky en la Parte 1 de Yeison, lo cual es la validación
cruzada esperada entre ambos métodos.

Sin embargo, en tiempo de pared el LU en Python puro salió **más rápido**
que el Cholesky implementado (que usa numpy solo para los productos internos)
para este sistema tan pequeño (3×3).
Esto no contradice la teoría: se debe a que, para matrices muy chicas, el
overhead de invocar funciones de numpy (dispatch, chequeos, asignación de
arrays) pesa más que el cómputo mismo, mientras que un ciclo `for` en Python
puro sobre listas de 3 elementos es casi instantáneo. Repitiendo el mismo
experimento con matrices sintéticas de distintos tamaños se observa el
cruce esperado:

| n (tamaño de la matriz) | LU puro (ms) | Cholesky numpy (ms) | LU/Cholesky |
|---|---|---|---|
| 3   | 0.012 | 0.050 | 0.23 |
| 5   | 0.013 | 0.076 | 0.17 |
| 10  | 0.040 | 0.141 | 0.28 |
| 20  | 0.207 | 0.395 | 0.52 |
| 40  | 1.407 | 1.288 | 1.09 |

A partir de `n≈40` Cholesky empieza a ganar, y la ventaja crece
con `n` — consistente con que su costo teórico (`~n³/3`) es la mitad del de
LU (`~2n³/3`). El conteo de operaciones (columna `operaciones_contadas` de
`benchmark_lu_cholesky.csv`), que sí es independiente del lenguaje o de
overheads de librería, es la métrica más confiable para comparar el costo
algorítmico real de ambos métodos en este proyecto (matrices pequeñas, de
grado 1 o 2).

## Corte 3 — Umbral de saturación (`src/newton_raphson.py`)

Responsable: **Edwin A. Carabali** (Backend Dev · LU & Newton-Raphson).
Implementa **desde cero** el método de Newton-Raphson para localizar el tiempo
`t*` en que el polinomio ajustado `P(t)` alcanza un umbral de saturación
(por defecto `100`):

- Búsqueda automática de `t₀` por cambio de signo en `[0, 20]`.
- Iteración `tₙ₊₁ = tₙ − f(tₙ)/f′(tₙ)` con `f(t) = P(t) − umbral`.
- Historial de iteraciones, residual por paso y gráfica de convergencia.
- Validación cruzada contra `scipy.optimize.brentq` (referencia externa).

### Uso

```bash
py -3 src/newton_raphson.py \
    --coeffs-path outputs/coeficientes_lu.csv \
    --umbral 100
```

En Windows, si la consola no está en UTF-8, usa `py -3 -X utf8` para evitar
errores al imprimir `t₀`:

```powershell
py -3 -X utf8 src/newton_raphson.py --coeffs-path outputs/coeficientes_lu.csv --umbral 100
```

Genera:

- `outputs/umbral_saturacion.csv` — `t*`, iteraciones, residual y error vs scipy.
- `outputs/iteraciones_nr.csv` — historial de iteraciones.
- `outputs/convergencia_nr.png` — convergencia del residual y trayectoria de `t`.

### Resultado del caso base

Con `machineID=1`, sensor `volt`, grado 2:

- `t* = 12.285000703158` unidades de `t_norm`.
- Convergencia en **2 iteraciones**; residual del orden de `10⁻¹³`.
- Error frente a `scipy.optimize.brentq`: `1.05 × 10⁻¹³`.
- Equivalente temporal: `12.285 × 20.8 días ≈ 255 días (≈ 8.4 meses)`.

## Corte 3 — Orquestador final (`src/main_pipeline.py`)

Módulo 3. Conecta de punta a punta los módulos de los cortes anteriores y
genera el **reporte final** del proyecto:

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

Por cada configuración `(machineID, sensor, grado)` el orquestador:

1. Ejecuta `data_prep.run_pipeline` (o reutiliza matrices con `--skip-prep`).
2. Resuelve `XᵀX β = Xᵀy` con Cholesky y con LU (numpy) vía `cholesky_solver.py`.
3. Resuelve el mismo sistema con LU en Python puro vía `lu_solver.py`.
4. Calcula el umbral de saturación con `newton_raphson.py` y lo valida contra
   `scipy.optimize.brentq`.
5. Calcula R², RMSE, MAE, error absoluto máximo, rango de `X` y `κ(XᵀX)`.
6. Valida cruzadamente los coeficientes `β` de ambos métodos.
7. Escribe tablas resumen y el reporte final en Markdown y HTML.

### Uso

```bash
py -3 -m pip install -r requirements.txt

# Un caso (por defecto machineID=1, sensor volt, grado 2)
py -3 src/main_pipeline.py --repeats 100

# Varios casos en una sola corrida
py -3 src/main_pipeline.py \
    --configs "1:volt:2,2:vibration:1" \
    --repeats 100

# Reutilizar matrices ya generadas (no vuelve a limpiar el CSV crudo)
py -3 src/main_pipeline.py --configs "1:volt:2" --skip-prep

# Cambiar el umbral de saturación (por defecto 100)
py -3 src/main_pipeline.py --threshold 120

# Solo reporte Markdown (sin HTML)
py -3 src/main_pipeline.py --no-html

# Reporte Markdown + HTML + PDF (usa Edge/Chrome en modo headless)
py -3 src/main_pipeline.py --pdf
```

| Flag | Default | Descripción |
|---|---|---|
| `--raw-path` | `data/raw/sample_telemetry.csv` | CSV crudo de telemetría. |
| `--processed-path` | `data/processed/dataset_limpio.csv` | CSV limpio que escribe el Corte 1. |
| `--matrices-dir` | `outputs/matrices` | Directorio de matrices `.npy`. |
| `--outputs-dir` | `outputs` | Directorio de tablas, gráficas y reporte. |
| `--configs` | — | Casos separados por coma: `machineID:sensor:grado`. |
| `--machine-id` / `--sensor` / `--degree` | `1` / `volt` / `2` | Caso único si no se usa `--configs`. |
| `--repeats` | `100` | Repeticiones de los benchmarks de tiempo. |
| `--threshold` | `100` | Umbral de saturación que resuelve Newton-Raphson. |
| `--skip-prep` | desactivado | Reutiliza matrices existentes en vez de re-ejecutar `data_prep`. |
| `--report-out` | `outputs/reporte_final.md` | Ruta del reporte Markdown (el HTML usa el mismo nombre). |
| `--no-html` | desactivado | Genera solo el reporte Markdown. |
| `--pdf` | desactivado | Exporta además el reporte a PDF (requiere Edge o Chrome instalado). |

### Salidas

- `outputs/reporte_final.md` — reporte final en Markdown.
- `outputs/reporte_final.html` — reporte final en HTML autocontenido (gráficas
  embebidas, listo para imprimir o compartir).
- `outputs/reporte_final.pdf` — reporte final en PDF A4 (se genera con `--pdf`;
  usa Microsoft Edge o Google Chrome en modo headless).
- `outputs/resumen_metricas.csv` — una fila por caso con R², RMSE, MAE, κ,
  Δβ y tiempos.
- `outputs/resumen_coeficientes.csv` — β por grado, para Cholesky, LU numpy y
  LU Python puro.
- Por caso: `comparativa_lu_cholesky_<caso>.csv`,
  `benchmark_lu_cholesky_<caso>.csv`, `coeficientes_lu_<caso>.csv`,
  `umbral_saturacion_<caso>.csv`, `iteraciones_nr_<caso>.csv`,
  `convergencia_nr_<caso>.png` y `ajuste_polinomio_<caso>.png`. El primer caso
  además conserva los nombres canónicos sin sufijo (`comparativa_lu_cholesky.csv`,
  `umbral_saturacion.csv`, etc.) para no romper los comandos documentados de los
  módulos de los cortes 2 y 3.

### Contenido del reporte

1. Resumen ejecutivo con una tabla comparativa por caso.
2. Pipeline ejecutado y tiempo acumulado por etapa.
3. Calidad de datos: filas crudas, duplicados, nulos, outliers y filas limpias.
4. Detalle por caso: coeficientes β de los tres solvers, métricas de ajuste,
   comparación de tiempos/operaciones/residuales, umbral de saturación
   (Newton-Raphson) con su gráfica de convergencia, diagnósticos y gráfica.
5. Validación cruzada Cholesky ↔ LU (‖Δβ‖∞ y error relativo).
6. Umbral de saturación: t* por caso, iteraciones, residual, error vs scipy y
   extrapolación en días/meses.
7. Lectura de resultados (condicionamiento, bondad de ajuste, costo algorítmico).
8. Lista de artefactos generados.
9. Comando exacto de reproducción y versiones del entorno.

### Resultado de la corrida de ejemplo

Sobre `data/raw/sample_telemetry.csv` (dataset sintético, 3 máquinas):

| Caso | Obs. | R² | κ(XᵀX) | ‖Δβ‖∞ (Cholesky vs LU puro) | t* |
|---|---|---|---|---|---|
| m1_volt_deg2 | 482 | 0.0019 | 5.198e+02 | 4.6e-13 | 12.285001 |
| m2_vibration_deg1 | 484 | 0.0053 | 1.935e+01 | 7.1e-15 | — |

Los R² son cercanos a cero porque el sample sintético es esencialmente ruido
alrededor de una media constante: no tiene la tendencia real del dataset de
Azure. Sirve para validar que el pipeline corre de punta a punta, no para
interpretar el ajuste. Con `PdM_telemetry.csv` real los R² son otros; el
reporte se regenera automáticamente con los datos que se le pasen.

La diferencia entre Cholesky y LU puro es del orden del error de redondeo
(≤ 1e-12), que es la validación cruzada esperada entre ambos métodos. El umbral
de saturación se alcanza en `t* ≈ 12.285` unidades de `t_norm`; con 20.8 días
observados por unidad, equivale a `≈ 255 días (≈ 8.4 meses)` desde el inicio del
monitoreo.

## Validación con el dataset real de Azure

El pipeline también se ejecutó sobre `PdM_telemetry.csv` (Microsoft Azure
Predictive Maintenance: **876 100 filas**, 100 máquinas, lecturas horarias de
2015). El archivo se puede obtener desde Kaggle o desde el espejo público usado
para esta prueba:

```powershell
curl.exe -L --fail --output data/raw/PdM_telemetry.csv `
  "https://raw.githubusercontent.com/mado510/MicrosoftAzurePredictiveMaintenance/master/Data/PdM_telemetry.csv"
```

Para no sobrescribir el caso sintético, los resultados se dejan en
`outputs_azure/`:

```powershell
py -3 src/main_pipeline.py `
  --raw-path data/raw/PdM_telemetry.csv `
  --processed-path data/processed/dataset_limpio_azure.csv `
  --matrices-dir outputs_azure/matrices `
  --outputs-dir outputs_azure `
  --configs "1:volt:2,5:volt:2,6:volt:2,8:volt:2,9:volt:2,10:volt:2" `
  --repeats 50 --pdf
```

| Caso | Obs. | R² | RMSE (V) | t* | Días equiv. |
|---|---|---|---|---|---|
| m1_volt_deg2 | 8 334 | 0.0012 | 14.72 | — | — |
| m5_volt_deg2 | 8 327 | 0.0008 | 15.16 | 3.984819 | 1 450 |
| m6_volt_deg2 | 8 383 | 0.0003 | 14.90 | 13.656313 | 4 982 |
| m8_volt_deg2 | 8 349 | 0.0020 | 14.98 | 3.785864 | 1 382 |
| m9_volt_deg2 | 8 393 | 0.0001 | 15.14 | 6.785120 | 2 476 |
| m10_volt_deg2 | 8 340 | 0.0012 | 14.81 | 3.742733 | 1 366 |

**Hallazgo principal:** en la máquina 1 (caso base original) el polinomio
cuadrático tiene `β₂ = +4.9208` y un mínimo de ≈ 170.3 V, por lo que **nunca
alcanza el umbral de 100 V**; Newton-Raphson reporta correctamente "sin cambio
de signo". En las máquinas 5, 6, 8, 9 y 10 el coeficiente `β₂` es negativo y sí
hay cruce, pero con `R² ≈ 0.0001–0.002` el ajuste explica menos del 0.2 % de la
varianza: el `t*` obtenido es una extrapolación de 3.7–13.7 veces el período
observado (1 366–4 982 días), sin respaldo estadístico.

**Conclusión:** el orquestador y Newton-Raphson funcionan con datos reales
(3 iteraciones, residual ≈ 0, error vs `brentq` ≈ 0), pero el modelo cuadrático
de voltaje no es suficiente para predecir saturación con respaldo estadístico.
Antes de usar `t*` en producción hay que mejorar el modelo (otro grado, regresión
local/estacional o un sensor con tendencia más marcada) y validar con una ventana
temporal distinta.

## Estándares de commits (Conventional Commits)

Formato: `<tipo>(<alcance opcional>): <descripción corta>`

| Tipo       | Uso                                                              |
|------------|-------------------------------------------------------------------|
| `feat`     | nueva funcionalidad (ej. nuevo sensor soportado)                 |
| `fix`      | corrección de bug                                                |
| `data`     | cambios relacionados a datasets (limpieza, nuevas fuentes)       |
| `refactor` | cambio de código sin alterar comportamiento                     |
| `docs`     | cambios de documentación                                         |
| `test`     | pruebas nuevas o corregidas                                      |
| `chore`    | tareas de mantenimiento (deps, configuración)                    |

Ejemplos:
```
feat(data-prep): agregar soporte para grado 3 en Vandermonde
data(raw): agregar sample_telemetry sintético para pruebas locales
fix(clean): corregir pérdida de columna machineID en filtro IQR
```

## Organización de carpetas / convenciones

- Todo el código de producción vive en `src/`.
- Los notebooks (`notebooks/`) son solo para exploración, nunca se importan
  desde `src/`.
- Los datos crudos reales (`PdM_telemetry.csv` completo) **no se versionan**
  en Git (ver `.gitignore`); solo el sample sintético se sube al repo.
- Cortes del proyecto: **Corte 1** (este entregable: CSV limpio + `data_prep.py`
  + matrices) y **Corte 2** (siguiente etapa, ej. ajuste del modelo y
  evaluación).
