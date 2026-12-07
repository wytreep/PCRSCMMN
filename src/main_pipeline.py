"""
main_pipeline.py
================
Módulo 3 — Orquestador final del pipeline de telemetría.

Encadena de punta a punta los módulos de los cortes anteriores y produce el
reporte final del proyecto:

    data_prep.py            Corte 1  -> limpieza, t normalizado, X, X^T X, X^T y
        |
        v
    cholesky_solver.py      Corte 2  -> beta por Cholesky + comparativa vs LU numpy
        |
        v
    lu_solver.py            Corte 2  -> beta por LU en Python puro + benchmark
        |
        v
    newton_raphson.py       Corte 3  -> umbral de saturación t* + validación vs scipy
        |
        v
    main_pipeline.py        Corte 3  -> métricas, validación cruzada y reporte final

Los reportes se generan en ``report_markdown.py`` y ``report_html.py``; este
archivo se queda con la orquestación, las métricas y la CLI.

Uso (desde la raíz del repositorio):

    python src/main_pipeline.py --repeats 100

    python src/main_pipeline.py \
        --raw-path data/raw/sample_telemetry.csv \
        --configs "1:volt:2,2:vibration:1" \
        --repeats 100

    # Reutiliza matrices ya generadas (no vuelve a limpiar el CSV crudo)
    python src/main_pipeline.py --configs "1:volt:2" --skip-prep

Uso como librería:

    from main_pipeline import CaseConfig, run_case, collect_dataset_stats
    result = run_case(CaseConfig(1, "volt", 2), ...)
"""

from __future__ import annotations

import argparse
import platform
import shutil
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Imports locales: permiten ejecutar el archivo directamente
# (python src/main_pipeline.py) desde cualquier directorio de trabajo.
# ---------------------------------------------------------------------------

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import cholesky_solver  # noqa: E402
import data_prep  # noqa: E402
import lu_solver  # noqa: E402
import newton_raphson  # noqa: E402
from report_common import (  # noqa: E402
    _at,
    _fmt,
    _relative_to,
    build_diagnostics,
    export_pdf,
)
from report_html import render_html  # noqa: E402
from report_markdown import render_markdown  # noqa: E402


# ---------------------------------------------------------------------------
# Configuración / rutas por defecto
# ---------------------------------------------------------------------------

PROJECT_ROOT = SRC_DIR.parent

DEFAULT_RAW_PATH = PROJECT_ROOT / "data" / "raw" / "sample_telemetry.csv"
DEFAULT_PROCESSED_PATH = PROJECT_ROOT / "data" / "processed" / "dataset_limpio.csv"
DEFAULT_MATRICES_DIR = PROJECT_ROOT / "outputs" / "matrices"
DEFAULT_OUTPUTS_DIR = PROJECT_ROOT / "outputs"
DEFAULT_REPORT_PATH = DEFAULT_OUTPUTS_DIR / "reporte_final.md"

# Nombres canónicos que usan los módulos de los cortes anteriores (para que
# los comandos documentados en el README sigan funcionando).
CANONICAL_ARTIFACTS = {
    "comparativa": "comparativa_lu_cholesky.csv",
    "benchmark": "benchmark_lu_cholesky.csv",
    "coeficientes": "coeficientes_lu.csv",
    "plot": "ajuste_polinomio.png",
    "umbral": "umbral_saturacion.csv",
    "nr_history": "iteraciones_nr.csv",
    "nr_plot": "convergencia_nr.png",
}

SENSORS = tuple(data_prep.SENSOR_COLUMNS)


def _resolve_path(value: str | Path) -> Path:
    """Resuelve rutas relativas contra la raíz del proyecto (no contra el cwd)."""
    path = Path(value)
    return path if path.is_absolute() else (PROJECT_ROOT / path)


# ---------------------------------------------------------------------------
# Modelo de datos
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CaseConfig:
    """Configuración de un caso: máquina + sensor + grado del polinomio."""

    machine_id: int
    sensor: str
    degree: int

    @property
    def tag(self) -> str:
        """Identificador corto usado en nombres de archivo."""
        return f"m{self.machine_id}_{self.sensor}_deg{self.degree}"

    @property
    def label(self) -> str:
        return f"machineID={self.machine_id}, sensor={self.sensor}, grado={self.degree}"


@dataclass
class CaseResult:
    """Artefactos, métricas y diagnósticos de un caso ejecutado."""

    config: CaseConfig
    n_obs: int = 0
    n_params: int = 0
    rank: int = 0
    condition_number: float = float("nan")

    beta_cholesky: np.ndarray | None = None
    beta_lu_numpy: np.ndarray | None = None
    beta_lu_pure: np.ndarray | None = None

    metrics: dict[str, float] = field(default_factory=dict)
    comparison: pd.DataFrame | None = None
    timings: dict[str, float] = field(default_factory=dict)
    artifacts: dict[str, Path] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    error: str | None = None

    # -- Newton-Raphson (Corte 3) ---------------------------------------------
    threshold: float = 100.0
    observed_days: float = float("nan")
    nr: dict[str, object] | None = None

    # -- propiedades derivadas ------------------------------------------------

    @property
    def tag(self) -> str:
        return self.config.tag

    @property
    def beta_reference(self) -> np.ndarray | None:
        """Beta de referencia para las métricas de ajuste (Cholesky si existe)."""
        return self.beta_cholesky if self.beta_cholesky is not None else self.beta_lu_pure

    @property
    def beta_delta(self) -> float:
        """Diferencia máxima absoluta entre los beta de Cholesky y LU puro."""
        if self.beta_cholesky is None or self.beta_lu_pure is None:
            return float("nan")
        return float(np.max(np.abs(self.beta_cholesky - self.beta_lu_pure)))

    @property
    def beta_delta_rel(self) -> float:
        """Error relativo ||b_lu - b_chol||_2 / ||b_chol||_2."""
        if self.beta_cholesky is None or self.beta_lu_pure is None:
            return float("nan")
        norm = float(np.linalg.norm(self.beta_cholesky))
        if norm == 0.0:
            return float("nan")
        return float(np.linalg.norm(self.beta_lu_pure - self.beta_cholesky) / norm)

    @property
    def fastest_method(self) -> str:
        if self.comparison is None or self.comparison.empty:
            return "—"
        table = self.comparison.dropna(subset=["tiempo_ms"])
        if table.empty:
            return "—"
        row = table.loc[table["tiempo_ms"].idxmin()]
        return str(row["metodo"])

    # -- propiedades derivadas de Newton-Raphson ------------------------------

    @property
    def nr_t_star(self) -> float:
        if not self.nr:
            return float("nan")
        return float(self.nr["t_star"])

    @property
    def nr_iterations(self) -> int:
        if not self.nr:
            return 0
        return int(self.nr["iterations"])

    @property
    def nr_residual(self) -> float:
        if not self.nr:
            return float("nan")
        return float(self.nr["residual"])

    @property
    def nr_error_scipy(self) -> float:
        if not self.nr or self.nr.get("scipy_ref") is None:
            return float("nan")
        ref = self.nr["scipy_ref"]
        return abs(float(self.nr["t_star"]) - float(ref["t_star_referencia"]))

    @property
    def nr_t_star_days(self) -> float:
        if not np.isfinite(self.observed_days):
            return float("nan")
        return self.nr_t_star * self.observed_days



# ---------------------------------------------------------------------------
# 1. Preparación de datos (Corte 1)
# ---------------------------------------------------------------------------

def collect_dataset_stats(raw_path: str | Path) -> dict[str, object] | None:
    """Recorre las etapas de limpieza para reportar cuántas filas se descartan.

    No modifica el dataset limpio que genera `data_prep.run_pipeline`; solo
    replica las etapas para obtener los conteos intermedios.
    """
    raw_path = Path(raw_path)
    if not raw_path.exists():
        return None

    raw = data_prep.load_raw(raw_path)
    dedup = data_prep.remove_duplicates(raw)
    imputed = data_prep.handle_missing(dedup)
    clean = data_prep.remove_outliers_iqr(imputed)

    return {
        "n_raw": int(len(raw)),
        "n_duplicados": int(len(raw) - len(dedup)),
        "n_nulos_sensores": int(raw[list(SENSORS)].isna().sum().sum()),
        "n_tras_nulos": int(len(imputed)),
        "n_outliers": int(len(imputed) - len(clean)),
        "n_limpio": int(len(clean)),
        "n_maquinas": int(clean["machineID"].nunique()),
        "fecha_min": clean["datetime"].min(),
        "fecha_max": clean["datetime"].max(),
    }


def _load_matrices(matrices_dir: Path, cfg: CaseConfig) -> dict[str, np.ndarray]:
    """Carga X, X^T X, X^T y, y ya generadas por el Corte 1."""
    suffix = f"m{cfg.machine_id}_{cfg.sensor}_deg{cfg.degree}.npy"
    paths = {
        name: matrices_dir / f"{name}_{suffix}"
        for name in ("X", "XtX", "Xty", "y")
    }
    missing = [str(path) for path in paths.values() if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "No se encontraron las matrices del Corte 1 y se pidió --skip-prep:\n  "
            + "\n  ".join(missing)
            + "\nEjecuta sin --skip-prep o genera las matrices con src/data_prep.py."
        )
    return {name: np.load(path) for name, path in paths.items()}


# ---------------------------------------------------------------------------
# 2. Métricas y comparación de solvers
# ---------------------------------------------------------------------------

def regression_metrics(X: np.ndarray, y: np.ndarray, beta: np.ndarray) -> dict[str, float]:
    """Métricas de bondad de ajuste del polinomio P(t) = X beta."""
    y_hat = X @ beta
    residuals = y - y_hat
    sse = float(residuals @ residuals)
    y_mean = float(np.mean(y))
    sst = float(np.sum((y - y_mean) ** 2))

    n, p = X.shape
    return {
        "r2": float(1.0 - sse / sst) if sst > 0.0 else float("nan"),
        "rmse": float(np.sqrt(sse / n)),
        "mae": float(np.mean(np.abs(residuals))),
        "max_abs_error": float(np.max(np.abs(residuals))),
        "sse": sse,
        "dof": int(max(n - p, 0)),
    }


def _cell(table: pd.DataFrame, method: str, column: str):
    """Extrae una celda de las tablas generadas por los módulos del Corte 2."""
    row = table.loc[table["metodo"] == method]
    if row.empty or column not in row:
        return float("nan")
    return row[column].iloc[0]


def build_comparison(
    XtX: np.ndarray,
    Xty: np.ndarray,
    beta_cholesky: np.ndarray,
    beta_lu_numpy: np.ndarray,
    beta_lu_pure: np.ndarray,
    cholesky_table: pd.DataFrame,
    benchmark_table: pd.DataFrame,
) -> pd.DataFrame:
    """Unifica en una sola tabla las tres formas de resolver el sistema."""
    n = XtX.shape[0]
    entries = [
        {
            "metodo": "Cholesky (numpy vectorizado)",
            "beta": beta_cholesky,
            "tiempo_ms": _cell(cholesky_table, "Cholesky", "tiempo_ms"),
            "operaciones_contadas": None,
            "flops_teoricos": f"~n^3/3 ({n ** 3 // 3})",
        },
        {
            "metodo": "LU (numpy, pivoteo parcial)",
            "beta": beta_lu_numpy,
            "tiempo_ms": _cell(cholesky_table, "LU (pivoteo parcial)", "tiempo_ms"),
            "operaciones_contadas": None,
            "flops_teoricos": f"~2n^3/3 ({2 * n ** 3 // 3})",
        },
        {
            "metodo": "LU (Python puro, pivoteo parcial)",
            "beta": beta_lu_pure,
            "tiempo_ms": _cell(
                benchmark_table, "LU (Python puro, pivoteo parcial)", "tiempo_ms"
            ),
            "operaciones_contadas": _cell(
                benchmark_table, "LU (Python puro, pivoteo parcial)", "operaciones_contadas"
            ),
            "flops_teoricos": f"~2n^3/3 ({2 * n ** 3 // 3})",
        },
    ]

    rows = []
    for entry in entries:
        beta = entry["beta"]
        rows.append(
            {
                "metodo": entry["metodo"],
                "tiempo_ms": float(entry["tiempo_ms"]),
                "error_residual": float(np.linalg.norm(XtX @ beta - Xty)),
                "operaciones_contadas": entry["operaciones_contadas"],
                "flops_teoricos": entry["flops_teoricos"],
            }
        )
    return pd.DataFrame(rows)



# ---------------------------------------------------------------------------
# 3. Ejecución de un caso
# ---------------------------------------------------------------------------

def _artifact_paths(outputs_dir: Path, cfg: CaseConfig) -> dict[str, Path]:
    """Rutas de salida por caso (siempre con sufijo para no pisar otros casos)."""
    tag = cfg.tag
    return {
        "comparativa": outputs_dir / f"comparativa_lu_cholesky_{tag}.csv",
        "benchmark": outputs_dir / f"benchmark_lu_cholesky_{tag}.csv",
        "coeficientes": outputs_dir / f"coeficientes_lu_{tag}.csv",
        "plot": outputs_dir / f"ajuste_polinomio_{tag}.png",
        "umbral": outputs_dir / f"umbral_saturacion_{tag}.csv",
        "nr_history": outputs_dir / f"iteraciones_nr_{tag}.csv",
        "nr_plot": outputs_dir / f"convergencia_nr_{tag}.png",
    }


def _observed_days(processed_path: str | Path, machine_id: int) -> float:
    """Duración observada (en días) de la serie de una máquina."""
    try:
        df = pd.read_csv(processed_path, parse_dates=["datetime"])
        df = df[df["machineID"] == machine_id]
        if df.empty:
            return float("nan")
        span = df["datetime"].max() - df["datetime"].min()
        return float(span.total_seconds() / 86400.0)
    except Exception:  # noqa: BLE001 - la duración es informativa, no crítica
        return float("nan")


def run_case(
    cfg: CaseConfig,
    *,
    raw_path: str | Path = DEFAULT_RAW_PATH,
    processed_path: str | Path = DEFAULT_PROCESSED_PATH,
    matrices_dir: str | Path = DEFAULT_MATRICES_DIR,
    outputs_dir: str | Path = DEFAULT_OUTPUTS_DIR,
    repeats: int = 100,
    skip_prep: bool = False,
    primary: bool = False,
    threshold: float = 100.0,
) -> CaseResult:
    """Ejecuta el pipeline completo para una configuración y devuelve sus resultados."""
    matrices_dir = Path(matrices_dir)
    outputs_dir = Path(outputs_dir)
    result = CaseResult(config=cfg)
    paths = _artifact_paths(outputs_dir, cfg)
    result.artifacts.update(paths)

    try:
        # -- Etapa 1: preparación de datos (Corte 1) --------------------------
        if skip_prep:
            matrices = _load_matrices(matrices_dir, cfg)
            X, y = matrices["X"], matrices["y"]
            XtX, Xty = matrices["XtX"], matrices["Xty"]
        else:
            start = time.perf_counter()
            prep = data_prep.run_pipeline(
                raw_path=raw_path,
                machine_id=cfg.machine_id,
                sensor=cfg.sensor,
                degree=cfg.degree,
                processed_path=processed_path,
                matrices_dir=matrices_dir,
            )
            result.timings["prep"] = time.perf_counter() - start
            X, y, XtX, Xty = prep.X, prep.y, prep.XtX, prep.Xty

        result.n_obs, result.n_params = int(X.shape[0]), int(X.shape[1])
        result.rank = int(np.linalg.matrix_rank(X))
        result.condition_number = float(np.linalg.cond(XtX))

        # -- Etapa 2: Cholesky + comparativa vs LU numpy (Corte 2) -----------
        start = time.perf_counter()
        beta_cholesky, cholesky_table = cholesky_solver.run(
            matrices_dir=matrices_dir,
            machine_id=cfg.machine_id,
            sensor=cfg.sensor,
            degree=cfg.degree,
            repeats=repeats,
            table_out=paths["comparativa"],
            plot_out=paths["plot"],
        )
        result.timings["cholesky"] = time.perf_counter() - start
        result.beta_cholesky = beta_cholesky
        result.beta_lu_numpy = cholesky_solver.lu_solve(XtX, Xty)

        # -- Etapa 3: LU en Python puro + benchmark (Corte 2) ----------------
        start = time.perf_counter()
        beta_lu_pure, benchmark_table, _counter = lu_solver.run(
            matrices_dir=matrices_dir,
            machine_id=cfg.machine_id,
            sensor=cfg.sensor,
            degree=cfg.degree,
            repeats=repeats,
            coeffs_out=paths["coeficientes"],
            benchmark_out=paths["benchmark"],
        )
        result.timings["lu_puro"] = time.perf_counter() - start
        result.beta_lu_pure = np.asarray(beta_lu_pure, dtype=float)

        # -- Etapa 4: métricas, comparación y diagnósticos -------------------
        result.metrics = regression_metrics(X, y, result.beta_reference)
        result.comparison = build_comparison(
            XtX, Xty,
            result.beta_cholesky,
            result.beta_lu_numpy,
            result.beta_lu_pure,
            cholesky_table,
            benchmark_table,
        )
        result.notes = build_diagnostics(result)

        # -- Etapa 5: umbral de saturación con Newton-Raphson (Corte 3) ------
        result.threshold = float(threshold)
        result.observed_days = _observed_days(processed_path, cfg.machine_id)
        try:
            start = time.perf_counter()
            result.nr = newton_raphson.run(
                coeffs_path=paths["coeficientes"],
                umbral=float(threshold),
                auto_t0=True,
                result_out=paths["umbral"],
                plot_out=paths["nr_plot"],
                history_out=paths["nr_history"],
                verbose=False,
            )
            result.timings["newton"] = time.perf_counter() - start
        except Exception as exc:  # noqa: BLE001 - Newton no debe tumbar el caso
            result.notes.append(
                f"No se pudo calcular el umbral de saturación: {exc}"
            )

        # -- Nombres canónicos para el caso primario -------------------------
        if primary:
            for key, filename in CANONICAL_ARTIFACTS.items():
                source = paths[key]
                if source.exists():
                    shutil.copyfile(source, outputs_dir / filename)

    except Exception as exc:  # noqa: BLE001 - el reporte debe sobrevivir a un caso fallido
        result.error = f"{type(exc).__name__}: {exc}"

    return result


# ---------------------------------------------------------------------------
# 4. Tablas resumen
# ---------------------------------------------------------------------------

def summary_metrics_frame(cases: list[CaseResult]) -> pd.DataFrame:
    rows = []
    for case in cases:
        rows.append(
            {
                "caso": case.tag,
                "machine_id": case.config.machine_id,
                "sensor": case.config.sensor,
                "grado": case.config.degree,
                "n_obs": case.n_obs,
                "n_parametros": case.n_params,
                "r2": case.metrics.get("r2"),
                "rmse": case.metrics.get("rmse"),
                "mae": case.metrics.get("mae"),
                "max_error_abs": case.metrics.get("max_abs_error"),
                "condicion_kappa_XtX": case.condition_number,
                "delta_beta_max": case.beta_delta,
                "delta_beta_rel": case.beta_delta_rel,
                "tiempo_prep_s": case.timings.get("prep"),
                "tiempo_cholesky_s": case.timings.get("cholesky"),
                "tiempo_lu_puro_s": case.timings.get("lu_puro"),
                "metodo_mas_rapido": case.fastest_method,
                "umbral": case.threshold,
                "t_star": case.nr_t_star,
                "nr_iteraciones": case.nr_iterations,
                "nr_residual": case.nr_residual,
                "nr_error_scipy": case.nr_error_scipy,
                "t_star_dias": case.nr_t_star_days,
                "tiempo_newton_s": case.timings.get("newton"),
                "error": case.error,
            }
        )
    return pd.DataFrame(rows)


def summary_coefficients_frame(cases: list[CaseResult]) -> pd.DataFrame:
    rows = []
    for case in cases:
        if case.beta_reference is None:
            continue
        for degree, _ in enumerate(case.beta_reference):
            rows.append(
                {
                    "caso": case.tag,
                    "machine_id": case.config.machine_id,
                    "sensor": case.config.sensor,
                    "grado_polinomio": case.config.degree,
                    "grado_coeficiente": degree,
                    "beta_cholesky": _at(case.beta_cholesky, degree),
                    "beta_lu_numpy": _at(case.beta_lu_numpy, degree),
                    "beta_lu_puro": _at(case.beta_lu_pure, degree),
                }
            )
    return pd.DataFrame(rows)



# ---------------------------------------------------------------------------
# 5. CLI / orquestación global
# ---------------------------------------------------------------------------

def _make_config(machine_id, sensor, degree) -> CaseConfig:
    try:
        machine_id = int(machine_id)
        degree = int(degree)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"machineID y grado deben ser enteros: {exc}") from exc

    sensor = str(sensor).strip()
    if sensor not in SENSORS:
        raise ValueError(f"sensor debe ser uno de {list(SENSORS)}, recibido '{sensor}'")
    if machine_id <= 0:
        raise ValueError("machineID debe ser positivo.")
    if degree < 1:
        raise ValueError("degree debe ser >= 1.")
    return CaseConfig(machine_id=machine_id, sensor=sensor, degree=degree)


def parse_configs(args: argparse.Namespace) -> list[CaseConfig]:
    """Resuelve la lista de casos desde --configs o desde los flags individuales."""
    configs: list[CaseConfig] = []
    if args.configs:
        for chunk in str(args.configs).split(","):
            chunk = chunk.strip()
            if not chunk:
                continue
            parts = [part.strip() for part in chunk.split(":")]
            if len(parts) != 3:
                raise ValueError(
                    f"Configuración inválida '{chunk}'. "
                    "Formato esperado: machineID:sensor:grado"
                )
            configs.append(_make_config(*parts))
    else:
        configs.append(_make_config(args.machine_id, args.sensor, args.degree))

    if not configs:
        raise ValueError("No se especificó ninguna configuración para ejecutar.")

    # Eliminar duplicados preservando el orden
    unique: list[CaseConfig] = []
    for cfg in configs:
        if cfg not in unique:
            unique.append(cfg)
    return unique


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Módulo 3 — Orquestador final: data_prep → Cholesky/LU → Newton-Raphson "
            "→ métricas → reporte."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--raw-path", default="data/raw/sample_telemetry.csv",
                        help="CSV crudo de telemetría (relativo a la raíz del proyecto).")
    parser.add_argument("--processed-path", default="data/processed/dataset_limpio.csv",
                        help="Ruta del CSV limpio generado por el Corte 1.")
    parser.add_argument("--matrices-dir", default="outputs/matrices",
                        help="Directorio de matrices .npy del Corte 1.")
    parser.add_argument("--outputs-dir", default="outputs",
                        help="Directorio de tablas, gráficas y reporte.")
    parser.add_argument("--configs", default=None,
                        help="Casos separados por coma con formato machineID:sensor:grado. "
                             "Ejemplo: '1:volt:2,2:vibration:1'.")
    parser.add_argument("--machine-id", type=int, default=1,
                        help="machineID del caso único (si no se usa --configs).")
    parser.add_argument("--sensor", default="volt", choices=list(SENSORS),
                        help="Sensor del caso único (si no se usa --configs).")
    parser.add_argument("--degree", type=int, default=2,
                        help="Grado del polinomio del caso único (si no se usa --configs).")
    parser.add_argument("--repeats", type=int, default=100,
                        help="Repeticiones para los benchmarks de tiempo.")
    parser.add_argument("--threshold", type=float, default=100.0,
                        help="Umbral de saturación para Newton-Raphson.")
    parser.add_argument("--skip-prep", action="store_true",
                        help="Reutiliza las matrices existentes en lugar de re-ejecutar data_prep.")
    parser.add_argument("--report-out", default="outputs/reporte_final.md",
                        help="Ruta del reporte final en Markdown (el HTML usa el mismo nombre).")
    parser.add_argument("--no-html", action="store_true",
                        help="Genera solo el reporte Markdown.")
    parser.add_argument("--pdf", action="store_true",
                        help="Además del HTML, exporta el reporte a PDF con Edge/Chrome headless.")
    return parser.parse_args(argv)


def _build_command(args: argparse.Namespace, configs: list[CaseConfig]) -> str:
    """Reconstruye un comando reproducible con las opciones efectivas."""
    parts = ["python src/main_pipeline.py"]
    if args.configs:
        parts.append(f'--configs "{",".join(f"{c.machine_id}:{c.sensor}:{c.degree}" for c in configs)}"')
    else:
        parts += ["--machine-id", str(configs[0].machine_id),
                  "--sensor", configs[0].sensor,
                  "--degree", str(configs[0].degree)]
    parts += ["--repeats", str(args.repeats)]
    if float(args.threshold) != 100.0:
        parts += ["--threshold", str(args.threshold)]

    optional_paths = [
        ("--raw-path", args.raw_path, DEFAULT_RAW_PATH),
        ("--processed-path", args.processed_path, DEFAULT_PROCESSED_PATH),
        ("--matrices-dir", args.matrices_dir, DEFAULT_MATRICES_DIR),
        ("--outputs-dir", args.outputs_dir, DEFAULT_OUTPUTS_DIR),
        ("--report-out", args.report_out, DEFAULT_REPORT_PATH),
    ]
    for flag, value, default in optional_paths:
        if _resolve_path(value) != Path(default):
            parts += [flag, f'"{_resolve_path(value).as_posix()}"']

    if args.skip_prep:
        parts.append("--skip-prep")
    if args.no_html:
        parts.append("--no-html")
    if args.pdf:
        parts.append("--pdf")
    return " ".join(parts)


def main(argv: list[str] | None = None) -> int:
    try:  # consola Windows en cp1252: evita UnicodeEncodeError al imprimir β, κ, ²
        sys.stdout.reconfigure(encoding="utf-8")
    except (AttributeError, OSError):
        pass

    args = _parse_args(argv)

    if args.repeats < 1:
        print("ERROR: --repeats debe ser >= 1.", file=sys.stderr)
        return 2

    if args.pdf and args.no_html:
        print("ERROR: --pdf requiere el reporte HTML; quita --no-html.", file=sys.stderr)
        return 2

    try:
        configs = parse_configs(args)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    raw_path = _resolve_path(args.raw_path)
    processed_path = _resolve_path(args.processed_path)
    matrices_dir = _resolve_path(args.matrices_dir)
    outputs_dir = _resolve_path(args.outputs_dir)
    report_path = _resolve_path(args.report_out)
    outputs_dir.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    started = time.perf_counter()
    results: list[CaseResult] = []
    for index, cfg in enumerate(configs, start=1):
        print(f"[{index}/{len(configs)}] {cfg.label}")
        case = run_case(
            cfg,
            raw_path=raw_path,
            processed_path=processed_path,
            matrices_dir=matrices_dir,
            outputs_dir=outputs_dir,
            repeats=args.repeats,
            skip_prep=args.skip_prep,
            primary=(index == 1),
            threshold=args.threshold,
        )
        results.append(case)
        if case.error:
            print(f"  ✗ {case.error}")
        else:
            print(
                f"  ✓ n={case.n_obs}  R²={_fmt(case.metrics.get('r2'))}  "
                f"κ={_fmt(case.condition_number, sci=True)}  "
                f"Δβ={_fmt(case.beta_delta, sci=True)}  "
                f"t*={_fmt(case.nr_t_star, digits=6)}"
            )

    # Tablas resumen (formato máquina)
    metrics_frame = summary_metrics_frame(results)
    coeffs_frame = summary_coefficients_frame(results)
    metrics_csv = outputs_dir / "resumen_metricas.csv"
    coeffs_csv = outputs_dir / "resumen_coeficientes.csv"
    metrics_frame.to_csv(metrics_csv, index=False, encoding="utf-8")
    coeffs_frame.to_csv(coeffs_csv, index=False, encoding="utf-8")

    stats = collect_dataset_stats(raw_path) if raw_path.exists() else None

    try:
        import scipy  # noqa: PLC0415 - solo para reportar la versión usada
        scipy_version = scipy.__version__
    except ImportError:
        scipy_version = "no instalado"

    meta = {
        "raw_path": _relative_to(raw_path, PROJECT_ROOT),
        "processed_path": _relative_to(processed_path, PROJECT_ROOT),
        "matrices_dir": _relative_to(matrices_dir, PROJECT_ROOT),
        "outputs_dir": str(outputs_dir),
        "report_dir": str(report_path.parent),
        "report_md": report_path,
        "report_html": None if args.no_html else report_path.with_suffix(".html"),
        "repeats": args.repeats,
        "threshold": args.threshold,
        "skip_prep": bool(args.skip_prep),
        "elapsed_s": time.perf_counter() - started,
        "command": _build_command(args, configs),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": scipy_version,
        "platform": platform.platform(),
        "extra_artifacts": {
            "Resumen de métricas por caso (CSV)": metrics_csv,
            "Resumen de coeficientes β por caso (CSV)": coeffs_csv,
        },
    }

    markdown = render_markdown(results, stats, meta)
    report_path.write_text(markdown, encoding="utf-8")
    html_path: Path | None = None

    if not args.no_html:
        html_path = report_path.with_suffix(".html")
        html_path.write_text(render_html(results, stats, meta), encoding="utf-8")
    else:
        stale_html = report_path.with_suffix(".html")
        if stale_html.exists():
            stale_html.unlink()

    pdf_path: Path | None = None
    if args.pdf and html_path is not None:
        try:
            pdf_path = export_pdf(html_path, report_path.with_suffix(".pdf"))
        except Exception as exc:  # noqa: BLE001 - el PDF es un extra, no debe romper la corrida
            print(f"\nAVISO: no se pudo generar el PDF: {exc}", file=sys.stderr)

    print("")
    print(f"Reporte Markdown: {report_path}")
    if html_path is not None:
        print(f"Reporte HTML:     {html_path}")
    if pdf_path is not None:
        print(f"Reporte PDF:      {pdf_path}")
    print(f"Tablas resumen:   {metrics_csv}  |  {coeffs_csv}")

    failed = [case for case in results if case.error]
    if failed:
        print(f"\n{len(failed)} caso(s) fallaron; revisa el reporte para el detalle.",
              file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
