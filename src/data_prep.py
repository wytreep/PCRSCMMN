"""
data_prep.py
------------
Módulo de preparación de datos de telemetría (Corte 1).

Responsable: N. Sebastián Ampudia (Data Engineer / Tech Lead)

Dataset de referencia:
    Microsoft Azure Predictive Maintenance (Kaggle, autor: arnabbiswas1)
    https://www.kaggle.com/datasets/arnabbiswas1/microsoft-azure-predictive-maintenance
    Archivo relevante: PdM_telemetry.csv
    Columnas: datetime, machineID, volt, rotate, pressure, vibration

Este módulo:
    1. Recolecta y limpia el dataset de telemetría (nulos, duplicados, outliers).
    2. Normaliza el eje temporal a un rango [0, 1].
    3. Construye la matriz de Vandermonde X (regresión polinómica) para una
       máquina y un sensor específicos.
    4. Calcula X^T X y X^T y (ecuaciones normales para mínimos cuadrados).
    5. Persiste el CSV limpio y las matrices resultantes en disco.

Uso desde línea de comandos:
    python src/data_prep.py \
        --raw-path data/raw/sample_telemetry.csv \
        --machine-id 1 \
        --sensor volt \
        --degree 2

Uso como librería:
    from data_prep import run_pipeline
    result = run_pipeline("data/raw/sample_telemetry.csv", machine_id=1,
                           sensor="volt", degree=2)
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Configuración
# ---------------------------------------------------------------------------

RAW_COLUMNS = ["datetime", "machineID", "volt", "rotate", "pressure", "vibration"]
SENSOR_COLUMNS = ["volt", "rotate", "pressure", "vibration"]

DEFAULT_PROCESSED_PATH = Path("data/processed/dataset_limpio.csv")
DEFAULT_MATRICES_DIR = Path("outputs/matrices")


@dataclass
class PipelineResult:
    """Contenedor con todos los artefactos generados por el pipeline."""

    df_clean: pd.DataFrame          # dataset completo, limpio (todas las máquinas)
    df_series: pd.DataFrame         # serie de la máquina/sensor elegidos, con t_norm
    X: np.ndarray                   # matriz de Vandermonde (n_obs x (degree+1))
    y: np.ndarray                   # vector objetivo (lecturas del sensor)
    XtX: np.ndarray                 # X^T X
    Xty: np.ndarray                 # X^T y


# ---------------------------------------------------------------------------
# 1. Carga
# ---------------------------------------------------------------------------

def load_raw(path: str | Path) -> pd.DataFrame:
    """Carga el CSV crudo y valida el esquema esperado."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"No se encontró '{path}'. Descarga PdM_telemetry.csv desde Kaggle "
            "(ver README.md) o usa data/raw/sample_telemetry.csv para pruebas."
        )

    df = pd.read_csv(path)

    missing_cols = set(RAW_COLUMNS) - set(df.columns)
    if missing_cols:
        raise ValueError(f"Faltan columnas esperadas en el CSV: {missing_cols}")

    df["datetime"] = pd.to_datetime(df["datetime"])
    return df


# ---------------------------------------------------------------------------
# 2. Limpieza
# ---------------------------------------------------------------------------

def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    return df.drop_duplicates().reset_index(drop=True)


def handle_missing(df: pd.DataFrame, sensor_cols: list[str] = SENSOR_COLUMNS) -> pd.DataFrame:
    """Elimina filas sin timestamp/machineID; interpola nulos en sensores por máquina."""
    df = df.dropna(subset=["datetime", "machineID"]).copy()
    df = df.sort_values(["machineID", "datetime"])
    df[sensor_cols] = (
        df.groupby("machineID")[sensor_cols]
        .apply(lambda g: g.interpolate(limit_direction="both"))
        .reset_index(drop=True)
    )
    return df.reset_index(drop=True)


def remove_outliers_iqr(
    df: pd.DataFrame, sensor_cols: list[str] = SENSOR_COLUMNS, k: float = 1.5
) -> pd.DataFrame:
    """Elimina outliers por sensor y por máquina usando el criterio de rango
    intercuartílico (IQR): se descarta todo punto fuera de [Q1 - k*IQR, Q3 + k*IQR].
    """
    mask = pd.Series(True, index=df.index)
    grouped = df.groupby("machineID")
    for col in sensor_cols:
        q1 = grouped[col].transform(lambda s: s.quantile(0.25))
        q3 = grouped[col].transform(lambda s: s.quantile(0.75))
        iqr = q3 - q1
        lower, upper = q1 - k * iqr, q3 + k * iqr
        mask &= df[col].between(lower, upper)

    return df[mask].reset_index(drop=True)


def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Pipeline de limpieza completo: duplicados -> nulos -> outliers."""
    df = remove_duplicates(df)
    df = handle_missing(df)
    df = remove_outliers_iqr(df)
    return df


# ---------------------------------------------------------------------------
# 3. Normalización del eje temporal
# ---------------------------------------------------------------------------

def normalize_time(df: pd.DataFrame, group_col: str = "machineID") -> pd.DataFrame:
    """Agrega una columna `t_norm` en [0, 1] por grupo (máquina), a partir de
    las horas transcurridas desde el primer registro de esa máquina.
    """
    df = df.copy()

    def _norm(g: pd.DataFrame) -> pd.Series:
        elapsed = (g["datetime"] - g["datetime"].min()).dt.total_seconds() / 3600.0
        span = elapsed.max() if elapsed.max() > 0 else 1.0
        return elapsed / span

    df["t_norm"] = df.groupby(group_col, group_keys=False).apply(_norm)
    return df


# ---------------------------------------------------------------------------
# 4. Matriz de Vandermonde y ecuaciones normales
# ---------------------------------------------------------------------------

def build_vandermonde(t: np.ndarray, degree: int) -> np.ndarray:
    """Construye X = [1, t, t^2, ..., t^degree] (columnas en orden creciente)."""
    t = np.asarray(t, dtype=float)
    return np.vander(t, N=degree + 1, increasing=True)


def compute_normal_equations(X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Calcula X^T X y X^T y (para resolver luego X^T X beta = X^T y)."""
    XtX = X.T @ X
    Xty = X.T @ y
    return XtX, Xty


# ---------------------------------------------------------------------------
# 5. Orquestación
# ---------------------------------------------------------------------------

def run_pipeline(
    raw_path: str | Path,
    machine_id: int,
    sensor: str,
    degree: int = 2,
    processed_path: str | Path = DEFAULT_PROCESSED_PATH,
    matrices_dir: str | Path = DEFAULT_MATRICES_DIR,
) -> PipelineResult:
    """Ejecuta el pipeline completo y guarda los artefactos en disco."""
    if sensor not in SENSOR_COLUMNS:
        raise ValueError(f"sensor debe ser uno de {SENSOR_COLUMNS}, recibido '{sensor}'")

    df_raw = load_raw(raw_path)
    df_clean = clean_dataset(df_raw)
    df_clean = normalize_time(df_clean)

    df_series = (
        df_clean[df_clean["machineID"] == machine_id]
        .sort_values("t_norm")
        .reset_index(drop=True)
    )
    if df_series.empty:
        raise ValueError(f"No hay datos para machineID={machine_id} tras la limpieza.")

    t = df_series["t_norm"].to_numpy()
    y = df_series[sensor].to_numpy()

    X = build_vandermonde(t, degree)
    XtX, Xty = compute_normal_equations(X, y)

    # Persistir CSV limpio
    processed_path = Path(processed_path)
    processed_path.parent.mkdir(parents=True, exist_ok=True)
    df_clean.to_csv(processed_path, index=False)

    # Persistir matrices
    matrices_dir = Path(matrices_dir)
    matrices_dir.mkdir(parents=True, exist_ok=True)
    np.save(matrices_dir / f"X_m{machine_id}_{sensor}_deg{degree}.npy", X)
    np.save(matrices_dir / f"XtX_m{machine_id}_{sensor}_deg{degree}.npy", XtX)
    np.save(matrices_dir / f"Xty_m{machine_id}_{sensor}_deg{degree}.npy", Xty)
    np.save(matrices_dir / f"y_m{machine_id}_{sensor}_deg{degree}.npy", y)

    return PipelineResult(df_clean=df_clean, df_series=df_series, X=X, y=y, XtX=XtX, Xty=Xty)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Pipeline de preparación de telemetría.")
    parser.add_argument("--raw-path", default="data/raw/sample_telemetry.csv")
    parser.add_argument("--machine-id", type=int, default=1)
    parser.add_argument("--sensor", default="volt", choices=SENSOR_COLUMNS)
    parser.add_argument("--degree", type=int, default=2, choices=[1, 2])
    parser.add_argument("--processed-path", default=str(DEFAULT_PROCESSED_PATH))
    parser.add_argument("--matrices-dir", default=str(DEFAULT_MATRICES_DIR))
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    result = run_pipeline(
        raw_path=args.raw_path,
        machine_id=args.machine_id,
        sensor=args.sensor,
        degree=args.degree,
        processed_path=args.processed_path,
        matrices_dir=args.matrices_dir,
    )

    print(f"Dataset limpio: {result.df_clean.shape[0]} filas -> {args.processed_path}")
    print(f"Serie usada (machineID={args.machine_id}, sensor='{args.sensor}'): "
          f"{result.df_series.shape[0]} observaciones")
    print(f"X shape:   {result.X.shape}")
    print(f"X^T X shape: {result.XtX.shape}")
    print(f"X^T y shape: {result.Xty.shape}")
    print(f"Matrices guardadas en: {args.matrices_dir}")


if __name__ == "__main__":
    main()
