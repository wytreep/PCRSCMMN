"""
newton_raphson.py
-----------------
Responsable: Edwin A. Carabali (Backend Dev · LU Decomposition)

Corte 3 — Módulo de optimización numérica.

Implementa desde cero, en Python puro (sin scipy.optimize ni numpy para el
núcleo del algoritmo):
    1. Newton-Raphson para localizar la raíz de f(t) = P(t) - umbral = 0,
       donde P(t) es el polinomio de ajuste calculado en el Corte 2.
    2. Búsqueda automática de un punto inicial mediante escaneo de signos en
       un intervalo dado (evita que el usuario tenga que adivinar t₀).
    3. Contador explícito de iteraciones y residual en cada paso.
    4. Validación cruzada contra scipy.optimize.brentq (referencia externa).
    5. Gráfica de convergencia: f(t) vs iteración, y trayectoria en la curva.

El polinomio de ajuste tiene la forma:
    P(t) = β₀ + β₁·t + β₂·t² + ... + βₙ·tⁿ
donde los coeficientes β se leen del CSV generado por lu_solver.py en el
Corte 2 (outputs/coeficientes_lu.csv).

El "umbral de saturación" es el nivel de consumo a partir del cual el servidor
entra en zona de riesgo. Por defecto se usa 100 (unidades del sensor).

Contexto numérico del dataset:
    - t_norm ∈ [0, 1] es el eje temporal normalizado sobre el período de
      observación (≈ 20.8 días / 482 lecturas horarias, machineID=1, sensor
      volt). El dataset limpio completo tiene 1 447 filas en 3 máquinas.
    - P(t) ≈ 170 para t ∈ [0, 1], superando el umbral 100 durante todo el
      período observado.
    - Extrapolando más allá de t_norm=1, P(t) desciende (el coeficiente
      cuadrático β₂ < 0) y cruza umbral=100 en t* ≈ 12.285 unidades de
      t_norm, equivalente a ≈ 12.285 veces el período de observación.
    - Newton-Raphson converge a t* en 2 iteraciones desde t₀=12.285.

Consumo de Corte 2:
    outputs/coeficientes_lu.csv   → columnas: grado, coeficiente_beta

Genera:
    outputs/umbral_saturacion.csv       → t*, iteraciones, residual final
    outputs/convergencia_nr.png         → gráfica de convergencia

Uso:
    python src/newton_raphson.py \\
        --coeffs-path outputs/coeficientes_lu.csv \\
        --umbral 100 \\
        --t0 12.0 \\
        --tol 1e-10 \\
        --max-iter 50

    # Búsqueda automática de t₀ (escaneo de signo en [0, 20]):
    python src/newton_raphson.py --auto-t0 --scan-range 0 20
"""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# 1. Polinomio y su derivada (Python puro, sin numpy para evaluación)
# ---------------------------------------------------------------------------

class Polynomial:
    """Polinomio P(t) = Σ βₖ · tᵏ definido por sus coeficientes.

    Los coeficientes se almacenan en orden creciente de grado:
        coeffs[0] = β₀,  coeffs[1] = β₁,  ...  coeffs[n] = βₙ

    La evaluación usa el esquema de Horner para mínimo número de operaciones:
        P(t) = β₀ + t·(β₁ + t·(β₂ + ... + t·βₙ))
    reduciendo el costo de n² sumas/multiplicaciones a solo n de cada una.
    """

    def __init__(self, coeffs: list[float]) -> None:
        if not coeffs:
            raise ValueError("Se necesita al menos un coeficiente.")
        self.coeffs = [float(c) for c in coeffs]
        self.degree = len(coeffs) - 1

    # ------------------------------------------------------------------
    # Evaluación por esquema de Horner (Python puro)
    # ------------------------------------------------------------------

    def evaluate(self, t: float) -> float:
        """Evalúa P(t) usando el esquema de Horner — O(n) operaciones."""
        result = self.coeffs[-1]            # empieza en βₙ
        for k in range(self.degree - 1, -1, -1):
            result = result * t + self.coeffs[k]
        return result

    def derivative_evaluate(self, t: float) -> float:
        """Evalúa P'(t) = Σ k·βₖ·t^(k-1) usando Horner sobre los coeficientes
        derivados.  P'(t) tiene grado n-1 con coeficientes [β₁, 2β₂, ..., nβₙ].
        """
        if self.degree == 0:
            return 0.0
        deriv_coeffs = [k * self.coeffs[k] for k in range(1, self.degree + 1)]
        result = deriv_coeffs[-1]
        for k in range(len(deriv_coeffs) - 2, -1, -1):
            result = result * t + deriv_coeffs[k]
        return result

    # Alias cortos para el solver
    def __call__(self, t: float) -> float:
        return self.evaluate(t)

    @classmethod
    def from_csv(cls, path: str | Path) -> "Polynomial":
        """Carga los coeficientes β desde el CSV generado por lu_solver.py.

        El CSV debe tener columnas 'grado' y 'coeficiente_beta', ordenadas
        por grado ascendente (como lo escribe lu_solver.run()).
        """
        df = pd.read_csv(path)
        df = df.sort_values("grado").reset_index(drop=True)
        coeffs = df["coeficiente_beta"].tolist()
        return cls(coeffs)

    def __repr__(self) -> str:
        terms = []
        for k, c in enumerate(self.coeffs):
            if k == 0:
                terms.append(f"{c:.6f}")
            elif k == 1:
                terms.append(f"{c:+.6f}·t")
            else:
                terms.append(f"{c:+.6f}·t^{k}")
        return "P(t) = " + " ".join(terms)


# ---------------------------------------------------------------------------
# 2. Búsqueda automática de t₀ por escaneo de cambio de signo
# ---------------------------------------------------------------------------

def find_bracket(
    poly: Polynomial,
    umbral: float,
    t_start: float,
    t_end: float,
    n_scan: int = 1000,
) -> Optional[tuple[float, float]]:
    """Escanea el intervalo [t_start, t_end] en n_scan puntos y devuelve
    (a, b) tal que f(a)·f(b) < 0 (cambio de signo → raíz garantizada por
    el Teorema del Valor Intermedio, si f es continua).

    Retorna None si no se detecta cambio de signo en el rango dado.
    """
    step = (t_end - t_start) / n_scan
    t_prev = t_start
    f_prev = poly(t_prev) - umbral

    for i in range(1, n_scan + 1):
        t_curr = t_start + i * step
        f_curr = poly(t_curr) - umbral
        if f_prev * f_curr < 0:          # cambio de signo
            return (t_prev, t_curr)
        t_prev, f_prev = t_curr, f_curr

    return None


def midpoint_of_bracket(bracket: tuple[float, float]) -> float:
    """Devuelve el punto medio del intervalo [a, b] como t₀ inicial."""
    return (bracket[0] + bracket[1]) / 2.0


# ---------------------------------------------------------------------------
# 3. Newton-Raphson (Python puro)
# ---------------------------------------------------------------------------

class NRResult:
    """Contenedor con todos los resultados de la corrida de Newton-Raphson."""

    def __init__(self) -> None:
        self.t_star: float = float("nan")
        self.converged: bool = False
        self.iterations: int = 0
        self.residual_final: float = float("nan")
        self.history: list[dict] = []          # lista de dicts por iteración
        self.wall_time_ms: float = 0.0
        self.t0: float = float("nan")
        self.umbral: float = float("nan")

    def to_dict(self) -> dict:
        return {
            "t_star": self.t_star,
            "converged": self.converged,
            "iterations": self.iterations,
            "residual_final": self.residual_final,
            "wall_time_ms": self.wall_time_ms,
            "t0": self.t0,
            "umbral": self.umbral,
        }


def newton_raphson(
    poly: Polynomial,
    umbral: float,
    t0: float,
    tol: float = 1e-10,
    max_iter: int = 50,
) -> NRResult:
    """Localiza t* tal que P(t*) = umbral usando el método de Newton-Raphson.

    Método (Python puro):
        Dado f(t) = P(t) - umbral
        Iteración: tₙ₊₁ = tₙ - f(tₙ) / f'(tₙ)

    Criterio de parada (el primero que se cumpla):
        |tₙ₊₁ - tₙ| < tol     (convergencia en la variable)
        |f(tₙ)| < tol          (residual menor que tolerancia)
        n ≥ max_iter            (límite de iteraciones)

    Lanza ValueError si:
        - f'(t₀) = 0 exactamente en la primera evaluación (no hay dirección).
        - Se detecta derivada cero en alguna iteración intermedia.

    Parámetros
    ----------
    poly     : Polynomial — el polinomio ajustado P(t).
    umbral   : float — nivel de saturación (umbral = 100 por defecto).
    t0       : float — punto inicial de la iteración.
    tol      : float — tolerancia de convergencia (default 1e-10).
    max_iter : int   — máximo de iteraciones permitidas.

    Retorna
    -------
    NRResult con t*, historial de iteraciones, convergencia y tiempo.
    """
    result = NRResult()
    result.t0 = t0
    result.umbral = umbral

    t = t0
    t_start = time.perf_counter()

    for n in range(max_iter):
        f_val  = poly(t) - umbral          # f(tₙ)
        df_val = poly.derivative_evaluate(t)   # f'(tₙ) = P'(tₙ)

        # Registrar iteración actual
        result.history.append({
            "iteracion": n,
            "t_n":       t,
            "f_tn":      f_val,
            "df_tn":     df_val,
            "delta_t":   None,             # se rellena al final del paso
        })

        # Verificar derivada nula
        if abs(df_val) < 1e-15:
            raise ValueError(
                f"Newton-Raphson falló: derivada nula (f'(t) ≈ 0) en t={t:.8f}, "
                "iteración {n}. Elige otro punto inicial t₀."
            )

        # Paso de Newton
        delta_t = f_val / df_val           # corrección
        t_new   = t - delta_t

        result.history[-1]["delta_t"] = delta_t

        # Verificar convergencia
        if abs(delta_t) < tol or abs(f_val) < tol:
            t = t_new
            result.converged = True
            result.iterations = n + 1
            break

        t = t_new
    else:
        # Se agotaron las iteraciones sin convergir
        result.converged = False
        result.iterations = max_iter

    result.wall_time_ms = (time.perf_counter() - t_start) * 1000.0
    result.t_star = t
    result.residual_final = abs(poly(t) - umbral)

    return result


# ---------------------------------------------------------------------------
# 4. Validación cruzada contra scipy.optimize.brentq
# ---------------------------------------------------------------------------

def validate_with_scipy(
    poly: Polynomial,
    umbral: float,
    bracket: tuple[float, float],
    tol: float = 1e-12,
) -> dict:
    """Resuelve f(t)=0 con scipy.optimize.brentq y retorna la solución de
    referencia, para comparar contra el resultado propio de Newton-Raphson.
    """
    from scipy.optimize import brentq

    def f(t):
        return poly(t) - umbral

    t_brent = brentq(f, bracket[0], bracket[1], xtol=tol, rtol=tol)
    return {
        "metodo_referencia": "scipy.optimize.brentq",
        "t_star_referencia": t_brent,
        "residual_referencia": abs(poly(t_brent) - umbral),
    }


# ---------------------------------------------------------------------------
# 5. Gráficas
# ---------------------------------------------------------------------------

def _plot_convergence(result: NRResult, poly: Polynomial, out_path: Path) -> None:
    """Genera dos subplots:
        (a) |f(tₙ)| vs número de iteración — muestra velocidad de convergencia.
        (b) Curva f(t) = P(t) - umbral con los puntos tₙ marcados — trayectoria
            geométrica del método.
    """
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle(
        "Newton-Raphson — Umbral de saturación\n"
        f"P(t) = umbral={result.umbral:.1f} → t* = {result.t_star:.8f}",
        fontsize=13, fontweight="bold"
    )

    # --- subplot izquierdo: convergencia del residual ---
    ax1 = axes[0]
    residuals = [abs(h["f_tn"]) for h in result.history]
    iters = [h["iteracion"] for h in result.history]

    ax1.semilogy(iters, residuals, marker="o", color="#1f77b4",
                 linewidth=2, markersize=7, label="|f(tₙ)| = |P(tₙ) − umbral|")
    ax1.axhline(y=1e-10, color="red", linestyle="--", alpha=0.7,
                label="Tolerancia (1e-10)")
    ax1.set_xlabel("Iteración n", fontsize=11)
    ax1.set_ylabel("|f(tₙ)|  [escala log]", fontsize=11)
    ax1.set_title("Convergencia del residual", fontsize=11)
    ax1.legend(fontsize=9)
    ax1.grid(True, which="both", alpha=0.4)
    ax1.set_xticks(iters)

    # Anotar los valores en cada punto
    for i, r in zip(iters, residuals):
        ax1.annotate(f"{r:.2e}", (i, r),
                     textcoords="offset points", xytext=(4, 4),
                     fontsize=7.5, color="#333333")

    # --- subplot derecho: trayectoria geométrica ---
    ax2 = axes[1]
    t_arr = np.linspace(result.t0 - 1.5, result.t_star + 1.5, 600)
    f_arr = np.array([poly(t) - result.umbral for t in t_arr])

    ax2.plot(t_arr, f_arr, color="#2ca02c", linewidth=2, label="f(t) = P(t) − umbral")
    ax2.axhline(0, color="black", linewidth=0.8, alpha=0.5)
    ax2.axvline(result.t_star, color="red", linestyle="--", alpha=0.7,
                label=f"t* = {result.t_star:.6f}")

    # Trazar los puntos iterados
    t_points = [h["t_n"] for h in result.history]
    f_points = [h["f_tn"] for h in result.history]
    ax2.scatter(t_points, f_points, color="#ff7f0e", zorder=5, s=60,
                label="Iterados tₙ")

    # Flechas de trayectoria Newton (tangente → eje)
    for h in result.history:
        t_n  = h["t_n"]
        f_n  = h["f_tn"]
        df_n = h["df_tn"]
        if df_n and abs(df_n) > 1e-15:
            t_next = t_n - f_n / df_n
            # línea tangente en (t_n, f_n) hasta cruzar y=0
            ax2.annotate(
                "", xy=(t_next, 0), xytext=(t_n, f_n),
                arrowprops=dict(arrowstyle="->", color="#ff7f0e", lw=1.2)
            )

    ax2.set_xlabel("t  (unidades t_norm)", fontsize=11)
    ax2.set_ylabel("f(t) = P(t) − umbral", fontsize=11)
    ax2.set_title("Trayectoria geométrica", fontsize=11)
    ax2.legend(fontsize=9)
    ax2.grid(True, alpha=0.4)

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 6. Orquestación / CLI
# ---------------------------------------------------------------------------

def run(
    coeffs_path:     str | Path = "outputs/coeficientes_lu.csv",
    umbral:          float = 100.0,
    t0:              Optional[float] = None,
    auto_t0:         bool = False,
    scan_start:      float = 0.0,
    scan_end:        float = 20.0,
    tol:             float = 1e-10,
    max_iter:        int = 50,
    result_out:      str | Path = "outputs/umbral_saturacion.csv",
    plot_out:        str | Path = "outputs/convergencia_nr.png",
    history_out:     str | Path | None = None,
    verbose:         bool = True,
) -> dict:
    """Pipeline principal del módulo Newton-Raphson.

    Pasos:
        1. Carga coeficientes β del CSV del Corte 2.
        2. Encuentra t₀ automáticamente (si auto_t0=True) o usa el t₀ dado.
        3. Ejecuta Newton-Raphson.
        4. Valida contra scipy.optimize.brentq.
        5. Escribe CSV de resultados y gráfica PNG.
        6. Retorna dict con todos los resultados para uso por otros módulos.

    Retorna
    -------
    dict con claves: t_star, converged, iterations, residual_final,
                     poly, bracket, scipy_ref, result_obj.
    """
    coeffs_path = Path(coeffs_path)
    result_out  = Path(result_out)
    plot_out    = Path(plot_out)

    # 1. Cargar polinomio
    poly = Polynomial.from_csv(coeffs_path)
    if verbose:
        print(f"\n{'='*60}")
        print("  Módulo: Newton-Raphson — Umbral de saturación")
        print(f"{'='*60}")
        print(f"  {poly}")
        print(f"  Umbral objetivo: {umbral}")
        print(f"  Tolerancia:      {tol}")
        print(f"  Máx. iteraciones:{max_iter}")

    # 2. Localizar t₀
    bracket = find_bracket(poly, umbral, scan_start, scan_end, n_scan=2000)
    if bracket is None:
        raise RuntimeError(
            f"No se encontró cambio de signo en [{scan_start}, {scan_end}]. "
            "Verifica el umbral o amplía el rango de escaneo con --scan-range."
        )

    if auto_t0 or t0 is None:
        t0_used = midpoint_of_bracket(bracket)
        if verbose:
            print(f"\n  Escaneo automático de t₀:")
            print(f"    Cambio de signo detectado en [{bracket[0]:.4f}, {bracket[1]:.4f}]")
            print(f"    t₀ elegido (punto medio): {t0_used:.6f}")
    else:
        t0_used = float(t0)
        if verbose:
            print(f"  t₀ (manual): {t0_used}")

    # 3. Newton-Raphson (Python puro)
    if verbose:
        print(f"\n  {'─'*50}")
        print("  Iteraciones Newton-Raphson:")
        print(f"  {'─'*50}")
        header = f"  {'Iter':>5}  {'t_n':>18}  {'f(t_n)':>16}  {'|Δt|':>14}"
        print(header)
        print(f"  {'─'*50}")

    nr_result = newton_raphson(poly, umbral, t0_used, tol=tol, max_iter=max_iter)

    if verbose:
        for h in nr_result.history:
            delta = abs(h["delta_t"]) if h["delta_t"] is not None else float("nan")
            print(f"  {h['iteracion']:>5}  {h['t_n']:>18.10f}  "
                  f"{h['f_tn']:>16.6e}  {delta:>14.6e}")
        print(f"  {'─'*50}")
        status = "✓ CONVERGIÓ" if nr_result.converged else "✗ NO CONVERGIÓ"
        print(f"\n  {status} en {nr_result.iterations} iteraciones")
        print(f"  t* = {nr_result.t_star:.12f}")
        print(f"  Residual final |P(t*) − umbral| = {nr_result.residual_final:.4e}")
        print(f"  Tiempo de cómputo: {nr_result.wall_time_ms:.4f} ms")

    # 4. Validación scipy (opcional: no debe romper el pipeline si falta scipy)
    scipy_ref = None
    error_vs_scipy = float("nan")
    try:
        scipy_ref = validate_with_scipy(poly, umbral, bracket)
        error_vs_scipy = abs(nr_result.t_star - scipy_ref["t_star_referencia"])
    except ImportError:
        if verbose:
            print("\n  Validación cruzada: scipy no está instalado, se omite.")
    if verbose and scipy_ref is not None:
        print(f"\n  Validación cruzada (scipy.optimize.brentq):")
        print(f"    t* scipy   = {scipy_ref['t_star_referencia']:.12f}")
        print(f"    t* propio  = {nr_result.t_star:.12f}")
        print(f"    |error|    = {error_vs_scipy:.4e}")

    # 5. Guardar resultados en CSV
    rows = [{
        "metodo":           "Newton-Raphson (Python puro)",
        "t0":               t0_used,
        "t_star":           nr_result.t_star,
        "umbral":           umbral,
        "converged":        nr_result.converged,
        "iteraciones":      nr_result.iterations,
        "residual_final":   nr_result.residual_final,
        "wall_time_ms":     nr_result.wall_time_ms,
        "t_star_scipy":     scipy_ref["t_star_referencia"] if scipy_ref else None,
        "error_vs_scipy":   error_vs_scipy,
    }]
    result_out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(result_out, index=False)

    # Guardar historial de iteraciones en CSV aparte
    hist_out = (
        Path(history_out) if history_out is not None
        else result_out.parent / "iteraciones_nr.csv"
    )
    pd.DataFrame(nr_result.history).to_csv(hist_out, index=False)

    # 6. Gráfica
    _plot_convergence(nr_result, poly, plot_out)

    if verbose:
        print(f"\n  Archivos generados:")
        print(f"    {result_out}")
        print(f"    {hist_out}")
        print(f"    {plot_out}")
        print(f"{'='*60}\n")

    return {
        "t_star":        nr_result.t_star,
        "converged":     nr_result.converged,
        "iterations":    nr_result.iterations,
        "residual":      nr_result.residual_final,
        "poly":          poly,
        "bracket":       bracket,
        "scipy_ref":     scipy_ref,
        "result_obj":    nr_result,
    }


# ---------------------------------------------------------------------------
# 7. CLI
# ---------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Newton-Raphson — umbral de saturación del polinomio P(t).",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    p.add_argument(
        "--coeffs-path", default="outputs/coeficientes_lu.csv",
        help="Ruta al CSV de coeficientes β (generado por lu_solver.py)."
    )
    p.add_argument(
        "--umbral", type=float, default=100.0,
        help="Nivel de saturación a detectar. Default: 100."
    )
    p.add_argument(
        "--t0", type=float, default=None,
        help="Punto inicial manual para Newton-Raphson."
    )
    p.add_argument(
        "--auto-t0", action="store_true",
        help="Detectar t₀ automáticamente por cambio de signo (ignora --t0)."
    )
    p.add_argument(
        "--scan-range", type=float, nargs=2, default=[0.0, 20.0],
        metavar=("INICIO", "FIN"),
        help="Rango [inicio, fin] para buscar cambio de signo. Default: 0 20."
    )
    p.add_argument("--tol",      type=float, default=1e-10)
    p.add_argument("--max-iter", type=int,   default=50)
    p.add_argument(
        "--result-out", default="outputs/umbral_saturacion.csv",
        help="Ruta de salida del CSV de resultados."
    )
    p.add_argument(
        "--plot-out", default="outputs/convergencia_nr.png",
        help="Ruta de salida de la gráfica PNG."
    )
    p.add_argument(
        "--quiet", action="store_true",
        help="Suprimir salida por consola."
    )
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    run(
        coeffs_path=args.coeffs_path,
        umbral=args.umbral,
        t0=args.t0,
        auto_t0=args.auto_t0,
        scan_start=args.scan_range[0],
        scan_end=args.scan_range[1],
        tol=args.tol,
        max_iter=args.max_iter,
        result_out=args.result_out,
        plot_out=args.plot_out,
        verbose=not args.quiet,
    )


if __name__ == "__main__":
    main()
