"""
cholesky_solver.py
-------------------
Responsable: Yeison S. Montaño (Backend Dev · Cholesky)

Contenido (Corte 2):
    1. Factorización de Cholesky (A = L L^T) implementada desde cero, para
       matrices simétricas definidas positivas como X^T X.
    2. Factorización LU con pivoteo parcial (P A = L U) implementada desde
       cero, usada como referencia para el análisis comparativo.
    3. Resolución de sistemas lineales por sustitución hacia adelante/atrás.
    4. Análisis comparativo LU vs Cholesky: tiempo de ejecución, error
       residual y número de condición kappa(X^T X).
    5. Graficación del polinomio ajustado P(t) sobre los datos de telemetría.

Este módulo consume los artefactos generados por `data_prep.py` (Corte 1):
    outputs/matrices/X_m{id}_{sensor}_deg{n}.npy
    outputs/matrices/XtX_m{id}_{sensor}_deg{n}.npy
    outputs/matrices/Xty_m{id}_{sensor}_deg{n}.npy
    outputs/matrices/y_m{id}_{sensor}_deg{n}.npy

Uso:
    python src/cholesky_solver.py \
        --matrices-dir outputs/matrices \
        --machine-id 1 --sensor volt --degree 2 \
        --repeats 200
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # sin display, para entornos headless
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# 1. Factorización de Cholesky (desde cero)
# ---------------------------------------------------------------------------

def cholesky_decomposition(A: np.ndarray, tol: float = 1e-10) -> np.ndarray:
    """Calcula L tal que A = L L^T, usando el algoritmo de Cholesky-Banachiewicz.

    A debe ser simétrica y definida positiva (como X^T X, cuando X tiene
    columnas linealmente independientes). Implementación desde cero, sin usar
    numpy.linalg.cholesky ni scipy.
    """
    A = np.asarray(A, dtype=float)
    n, m = A.shape
    if n != m:
        raise ValueError("La matriz debe ser cuadrada.")
    if not np.allclose(A, A.T, atol=1e-8):
        raise ValueError("La matriz debe ser simétrica para aplicar Cholesky.")

    L = np.zeros((n, n), dtype=float)
    for i in range(n):
        for j in range(i + 1):
            s = np.dot(L[i, :j], L[j, :j])
            if i == j:
                diag = A[i, i] - s
                if diag <= tol:
                    raise np.linalg.LinAlgError(
                        "La matriz no es definida positiva "
                        f"(pivote <= 0 en la posición {i}); Cholesky no aplica."
                    )
                L[i, j] = np.sqrt(diag)
            else:
                L[i, j] = (A[i, j] - s) / L[j, j]
    return L


def forward_substitution(L: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Resuelve L y = b, con L triangular inferior."""
    n = L.shape[0]
    y = np.zeros(n, dtype=float)
    for i in range(n):
        y[i] = (b[i] - np.dot(L[i, :i], y[:i])) / L[i, i]
    return y


def backward_substitution(U: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Resuelve U x = y, con U triangular superior."""
    n = U.shape[0]
    x = np.zeros(n, dtype=float)
    for i in range(n - 1, -1, -1):
        x[i] = (y[i] - np.dot(U[i, i + 1:], x[i + 1:])) / U[i, i]
    return x


def cholesky_solve(A: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Resuelve A x = b vía Cholesky: A = L L^T -> L y = b -> L^T x = y."""
    L = cholesky_decomposition(A)
    y = forward_substitution(L, b)
    x = backward_substitution(L.T, y)
    return x


# ---------------------------------------------------------------------------
# 2. Factorización LU con pivoteo parcial (desde cero, para comparación)
# ---------------------------------------------------------------------------

def lu_decomposition(A: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Calcula P, L, U tales que P A = L U, con pivoteo parcial por filas."""
    A = np.asarray(A, dtype=float)
    n = A.shape[0]
    U = A.copy()
    L = np.eye(n)
    P = np.eye(n)

    for k in range(n - 1):
        pivot = np.argmax(np.abs(U[k:, k])) + k
        if pivot != k:
            U[[k, pivot], :] = U[[pivot, k], :]
            P[[k, pivot], :] = P[[pivot, k], :]
            if k > 0:
                L[[k, pivot], :k] = L[[pivot, k], :k]

        if np.isclose(U[k, k], 0.0):
            raise np.linalg.LinAlgError("Pivote nulo; la matriz es singular.")

        for i in range(k + 1, n):
            factor = U[i, k] / U[k, k]
            L[i, k] = factor
            U[i, k:] -= factor * U[k, k:]

    return P, L, U


def lu_solve(A: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Resuelve A x = b vía LU con pivoteo parcial: P A = L U."""
    P, L, U = lu_decomposition(A)
    Pb = P @ b
    y = forward_substitution(L, Pb)
    x = backward_substitution(U, y)
    return x


# ---------------------------------------------------------------------------
# 3. Análisis comparativo LU vs Cholesky
# ---------------------------------------------------------------------------

def _time_solver(solver, A: np.ndarray, b: np.ndarray, repeats: int) -> float:
    """Tiempo promedio (ms) de `repeats` ejecuciones de `solver(A, b)`."""
    start = time.perf_counter()
    for _ in range(repeats):
        solver(A, b)
    elapsed = time.perf_counter() - start
    return (elapsed / repeats) * 1000.0  # ms


def compare_lu_cholesky(A: np.ndarray, b: np.ndarray, repeats: int = 100) -> pd.DataFrame:
    """Compara Cholesky vs LU sobre el mismo sistema A x = b (A = X^T X, b = X^T y).

    Métricas:
        - tiempo_ms: tiempo promedio de resolución.
        - error_residual: ||A x - b|| (norma 2), qué tan bien se cumple el sistema.
        - flops_teoricos: costo teórico de la factorización, en múltiplos de n^3.
        - condicion_kappa: numero de condición de A (mismo para ambos métodos,
          determina la sensibilidad del sistema a errores numéricos, no depende
          del método usado para resolverlo).
    """
    n = A.shape[0]
    kappa = np.linalg.cond(A)

    x_chol = cholesky_solve(A, b)
    t_chol = _time_solver(cholesky_solve, A, b, repeats)
    err_chol = np.linalg.norm(A @ x_chol - b)

    x_lu = lu_solve(A, b)
    t_lu = _time_solver(lu_solve, A, b, repeats)
    err_lu = np.linalg.norm(A @ x_lu - b)

    rows = [
        {
            "metodo": "Cholesky",
            "tiempo_ms": t_chol,
            "error_residual": err_chol,
            "flops_teoricos": f"~n^3/3 ({n**3 // 3})",
            "condicion_kappa(XtX)": kappa,
            "aplica_a": "solo matrices simetricas definidas positivas",
        },
        {
            "metodo": "LU (pivoteo parcial)",
            "tiempo_ms": t_lu,
            "error_residual": err_lu,
            "flops_teoricos": f"~2n^3/3 ({2 * n**3 // 3})",
            "condicion_kappa(XtX)": kappa,
            "aplica_a": "cualquier matriz cuadrada no singular",
        },
    ]
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 4. Evaluación del polinomio y graficación
# ---------------------------------------------------------------------------

def evaluate_polynomial(beta: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Evalúa P(t) = beta[0] + beta[1] t + beta[2] t^2 + ... (orden creciente,
    consistente con la matriz de Vandermonde `increasing=True` de data_prep.py).
    """
    t = np.asarray(t, dtype=float)
    powers = np.vstack([t ** k for k in range(len(beta))])
    return beta @ powers


def plot_fit(
    t: np.ndarray,
    y: np.ndarray,
    beta: np.ndarray,
    machine_id: int,
    sensor: str,
    save_path: str | Path,
) -> None:
    """Genera y guarda la gráfica: puntos de telemetría + P(t) ajustado."""
    t_dense = np.linspace(t.min(), t.max(), 300)
    y_fit = evaluate_polynomial(beta, t_dense)
    degree = len(beta) - 1

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(t, y, s=12, alpha=0.5, color="#4C72B0", label="Datos de telemetría")
    ax.plot(t_dense, y_fit, color="#DD8452", linewidth=2,
            label=f"P(t) grado {degree} (Cholesky)")
    ax.set_xlabel("t normalizado [0, 1]")
    ax.set_ylabel(sensor)
    ax.set_title(f"Ajuste polinómico — machineID={machine_id}, sensor={sensor}")
    ax.legend()
    fig.tight_layout()

    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 5. Orquestación / CLI
# ---------------------------------------------------------------------------

def _load_matrices(matrices_dir: Path, machine_id: int, sensor: str, degree: int):
    suffix = f"m{machine_id}_{sensor}_deg{degree}.npy"
    X = np.load(matrices_dir / f"X_{suffix}")
    XtX = np.load(matrices_dir / f"XtX_{suffix}")
    Xty = np.load(matrices_dir / f"Xty_{suffix}")
    y = np.load(matrices_dir / f"y_{suffix}")
    return X, XtX, Xty, y


def run(
    matrices_dir: str | Path,
    machine_id: int,
    sensor: str,
    degree: int,
    repeats: int = 100,
    table_out: str | Path = "outputs/comparativa_lu_cholesky.csv",
    plot_out: str | Path = "outputs/ajuste_polinomio.png",
) -> tuple[np.ndarray, pd.DataFrame]:
    matrices_dir = Path(matrices_dir)
    X, XtX, Xty, y = _load_matrices(matrices_dir, machine_id, sensor, degree)
    t = X[:, 1] if X.shape[1] > 1 else X[:, 0]  # columna t^1 de la Vandermonde

    beta = cholesky_solve(XtX, Xty)
    table = compare_lu_cholesky(XtX, Xty, repeats=repeats)

    table_out = Path(table_out)
    table_out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(table_out, index=False)

    plot_fit(t, y, beta, machine_id, sensor, plot_out)

    return beta, table


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Cholesky/LU solver + comparativa + gráfica de ajuste."
    )
    parser.add_argument("--matrices-dir", default="outputs/matrices")
    parser.add_argument("--machine-id", type=int, default=1)
    parser.add_argument("--sensor", default="volt")
    parser.add_argument("--degree", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=100)
    parser.add_argument("--table-out", default="outputs/comparativa_lu_cholesky.csv")
    parser.add_argument("--plot-out", default="outputs/ajuste_polinomio.png")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    beta, table = run(
        matrices_dir=args.matrices_dir,
        machine_id=args.machine_id,
        sensor=args.sensor,
        degree=args.degree,
        repeats=args.repeats,
        table_out=args.table_out,
        plot_out=args.plot_out,
    )

    print(f"Coeficientes beta (P(t), orden creciente): {beta}")
    print("\nComparativa LU vs Cholesky:")
    print(table.to_string(index=False))
    print(f"\nTabla guardada en: {args.table_out}")
    print(f"Gráfica guardada en: {args.plot_out}")


if __name__ == "__main__":
    main()
