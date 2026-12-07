"""
lu_solver.py
------------
Responsable: Edwin A. Carabali (Backend Dev · LU Decomposition)

Implementa desde cero, en **Python puro** (listas anidadas, sin
`numpy.linalg` ni ninguna otra función de álgebra lineal ya resuelta):
    1. Factorización LU con pivoteo parcial: P A = L U.
    2. Sustitución progresiva (forward) y regresiva (backward) para resolver
       el sistema de ecuaciones normales y obtener los coeficientes beta del
       polinomio P(t).
    3. Conteo explícito de operaciones aritméticas (sumas/restas,
       multiplicaciones, divisiones) realizadas durante la factorización y
       las sustituciones.
    4. Benchmark de tiempo de ejecución: LU (Python puro, este módulo) vs.
       Cholesky (implementación vectorizada con numpy, de
       `cholesky_solver.py`, responsable Yeison S. Montaño).

numpy se usa **únicamente** para:
    - leer los archivos `.npy` generados en el Corte 1 (E/S de datos), y
    - ejecutar la implementación de Cholesky de referencia dentro del
      benchmark comparativo.
El algoritmo de LU y las sustituciones en sí (la parte que pide esta tarjeta)
no llaman a ninguna función de numpy: todo se calcula con `for` y aritmética
escalar de Python sobre listas.

Consume los artefactos del Corte 1 (`data_prep.py`):
    outputs/matrices/XtX_m{id}_{sensor}_deg{n}.npy
    outputs/matrices/Xty_m{id}_{sensor}_deg{n}.npy

Uso:
    python src/lu_solver.py \
        --matrices-dir outputs/matrices \
        --machine-id 1 --sensor volt --degree 2 \
        --repeats 50
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np  # solo para I/O de .npy y para correr Cholesky en el benchmark
import pandas as pd

try:
    from cholesky_solver import cholesky_solve  # implementación de Yeison
except ImportError:  # permite correr el script desde otra ubicación
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from cholesky_solver import cholesky_solve


# ---------------------------------------------------------------------------
# Utilidades de conversión (numpy <-> Python puro)
# ---------------------------------------------------------------------------

def to_python_matrix(A: np.ndarray) -> list[list[float]]:
    return [[float(v) for v in row] for row in A]


def to_python_vector(b: np.ndarray) -> list[float]:
    return [float(v) for v in b]


# ---------------------------------------------------------------------------
# Contador de operaciones
# ---------------------------------------------------------------------------

class OpCounter:
    """Cuenta operaciones aritméticas escalares (sumas/restas, multiplicaciones
    y divisiones) para poder comparar el costo real de LU frente al costo
    teórico (~2n^3/3) y frente a Cholesky (~n^3/3).
    """

    def __init__(self) -> None:
        self.mult_div = 0
        self.add_sub = 0

    def add_mult_div(self, n: int = 1) -> None:
        self.mult_div += n

    def add_add_sub(self, n: int = 1) -> None:
        self.add_sub += n

    @property
    def total(self) -> int:
        return self.mult_div + self.add_sub

    def reset(self) -> None:
        self.mult_div = 0
        self.add_sub = 0


# ---------------------------------------------------------------------------
# 1. Factorización LU con pivoteo parcial (Python puro)
# ---------------------------------------------------------------------------

def lu_decompose_pure(
    A: list[list[float]], counter: OpCounter | None = None
) -> tuple[list[int], list[list[float]], list[list[float]]]:
    """Calcula P (como vector de permutación), L y U tales que, reordenando
    las filas de A según P, se cumple A[P] = L @ U.

    Implementado con listas de Python puro y ciclos `for` explícitos (sin
    numpy ni numpy.linalg).
    """
    n = len(A)
    U = [row[:] for row in A]
    L = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    P = list(range(n))  # P[i] = índice de la fila original que quedó en la posición i

    for k in range(n - 1):
        # --- pivoteo parcial: buscar el mayor |U[i][k]| para i >= k ---
        pivot_row = k
        max_val = abs(U[k][k])
        for i in range(k + 1, n):
            if abs(U[i][k]) > max_val:
                max_val = abs(U[i][k])
                pivot_row = i

        if pivot_row != k:
            U[k], U[pivot_row] = U[pivot_row], U[k]
            P[k], P[pivot_row] = P[pivot_row], P[k]
            for j in range(k):
                L[k][j], L[pivot_row][j] = L[pivot_row][j], L[k][j]

        if abs(U[k][k]) < 1e-12:
            raise ValueError(
                f"Pivote nulo (o casi nulo) en la columna {k}; "
                "la matriz es singular o mal condicionada."
            )

        # --- eliminación gaussiana de la columna k ---
        for i in range(k + 1, n):
            factor = U[i][k] / U[k][k]
            if counter:
                counter.add_mult_div(1)  # la división del factor
            L[i][k] = factor
            for j in range(k, n):
                U[i][j] = U[i][j] - factor * U[k][j]
                if counter:
                    counter.add_mult_div(1)  # factor * U[k][j]
                    counter.add_add_sub(1)   # la resta

    return P, L, U


# ---------------------------------------------------------------------------
# 2. Sustitución progresiva y regresiva (Python puro)
# ---------------------------------------------------------------------------

def forward_substitution_pure(
    L: list[list[float]], b: list[float], counter: OpCounter | None = None
) -> list[float]:
    """Resuelve L y = b (L triangular inferior con diagonal unitaria o no)."""
    n = len(b)
    y = [0.0] * n
    for i in range(n):
        s = 0.0
        for j in range(i):
            s += L[i][j] * y[j]
            if counter:
                counter.add_mult_div(1)
                counter.add_add_sub(1)
        y[i] = (b[i] - s) / L[i][i]
        if counter:
            counter.add_add_sub(1)  # b[i] - s
            counter.add_mult_div(1)  # division
    return y


def backward_substitution_pure(
    U: list[list[float]], y: list[float], counter: OpCounter | None = None
) -> list[float]:
    """Resuelve U x = y (U triangular superior)."""
    n = len(y)
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        s = 0.0
        for j in range(i + 1, n):
            s += U[i][j] * x[j]
            if counter:
                counter.add_mult_div(1)
                counter.add_add_sub(1)
        x[i] = (y[i] - s) / U[i][i]
        if counter:
            counter.add_add_sub(1)
            counter.add_mult_div(1)
    return x


def lu_solve_pure(
    A: list[list[float]], b: list[float], counter: OpCounter | None = None
) -> list[float]:
    """Resuelve A x = b vía LU con pivoteo parcial, 100% en Python puro."""
    n = len(b)
    P, L, U = lu_decompose_pure(A, counter)
    Pb = [b[P[i]] for i in range(n)]
    y = forward_substitution_pure(L, Pb, counter)
    x = backward_substitution_pure(U, y, counter)
    return x


# ---------------------------------------------------------------------------
# 3. Benchmark: LU (Python puro) vs Cholesky (implementado; NumPy solo para arreglos)
# ---------------------------------------------------------------------------

def _time_pure_lu(A_list, b_list, repeats: int) -> float:
    start = time.perf_counter()
    for _ in range(repeats):
        lu_solve_pure(A_list, b_list)
    elapsed = time.perf_counter() - start
    return (elapsed / repeats) * 1000.0  # ms


def _time_cholesky(A_np: np.ndarray, b_np: np.ndarray, repeats: int) -> float:
    start = time.perf_counter()
    for _ in range(repeats):
        cholesky_solve(A_np, b_np)
    elapsed = time.perf_counter() - start
    return (elapsed / repeats) * 1000.0  # ms


def benchmark_lu_vs_cholesky(
    XtX: np.ndarray, Xty: np.ndarray, repeats: int = 50
) -> tuple[pd.DataFrame, list[float], OpCounter]:
    """Compara LU (Python puro, este módulo) vs Cholesky (implementado en cholesky_solver.py)
    en operaciones contadas y en tiempo de pared (wall-clock).
    """
    n = XtX.shape[0]
    A_list = to_python_matrix(XtX)
    b_list = to_python_vector(Xty)

    counter = OpCounter()
    beta_lu = lu_solve_pure(A_list, b_list, counter)

    t_lu_ms = _time_pure_lu(A_list, b_list, repeats)
    t_chol_ms = _time_cholesky(XtX, Xty, repeats)

    rows = [
        {
            "metodo": "LU (Python puro, pivoteo parcial)",
            "tiempo_ms": t_lu_ms,
            "operaciones_contadas": counter.total,
            "mult_div_contadas": counter.mult_div,
            "add_sub_contadas": counter.add_sub,
            "flops_teoricos": f"~2n^3/3 ({2 * n**3 // 3})",
        },
        {
            "metodo": "Cholesky (implementado)",
            "tiempo_ms": t_chol_ms,
            "operaciones_contadas": None,
            "mult_div_contadas": None,
            "add_sub_contadas": None,
            "flops_teoricos": f"~n^3/3 ({n**3 // 3})",
        },
    ]
    table = pd.DataFrame(rows)
    return table, beta_lu, counter


# ---------------------------------------------------------------------------
# 4. Orquestación / CLI
# ---------------------------------------------------------------------------

def _load_matrices(matrices_dir: Path, machine_id: int, sensor: str, degree: int):
    suffix = f"m{machine_id}_{sensor}_deg{degree}.npy"
    XtX = np.load(matrices_dir / f"XtX_{suffix}")
    Xty = np.load(matrices_dir / f"Xty_{suffix}")
    return XtX, Xty


def run(
    matrices_dir: str | Path,
    machine_id: int,
    sensor: str,
    degree: int,
    repeats: int = 50,
    coeffs_out: str | Path = "outputs/coeficientes_lu.csv",
    benchmark_out: str | Path = "outputs/benchmark_lu_cholesky.csv",
):
    matrices_dir = Path(matrices_dir)
    XtX, Xty = _load_matrices(matrices_dir, machine_id, sensor, degree)

    table, beta_lu, counter = benchmark_lu_vs_cholesky(XtX, Xty, repeats=repeats)

    coeffs_out = Path(coeffs_out)
    coeffs_out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {"grado": list(range(len(beta_lu))), "coeficiente_beta": beta_lu}
    ).to_csv(coeffs_out, index=False)

    benchmark_out = Path(benchmark_out)
    benchmark_out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(benchmark_out, index=False)

    return beta_lu, table, counter


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="LU (Python puro) + sustitución + benchmark vs Cholesky."
    )
    parser.add_argument("--matrices-dir", default="outputs/matrices")
    parser.add_argument("--machine-id", type=int, default=1)
    parser.add_argument("--sensor", default="volt")
    parser.add_argument("--degree", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=50)
    parser.add_argument("--coeffs-out", default="outputs/coeficientes_lu.csv")
    parser.add_argument("--benchmark-out", default="outputs/benchmark_lu_cholesky.csv")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    beta_lu, table, counter = run(
        matrices_dir=args.matrices_dir,
        machine_id=args.machine_id,
        sensor=args.sensor,
        degree=args.degree,
        repeats=args.repeats,
        coeffs_out=args.coeffs_out,
        benchmark_out=args.benchmark_out,
    )

    print(f"Coeficientes beta (P(t), orden creciente), vía LU puro: {beta_lu}")
    print(f"Operaciones contadas -> mult/div: {counter.mult_div}, "
          f"add/sub: {counter.add_sub}, total: {counter.total}")
    print("\nBenchmark LU (Python puro) vs Cholesky (implementado):")
    print(table.to_string(index=False))
    print(f"\nCoeficientes guardados en: {args.coeffs_out}")
    print(f"Benchmark guardado en: {args.benchmark_out}")


if __name__ == "__main__":
    main()
