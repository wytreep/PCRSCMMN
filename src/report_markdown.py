"""
report_markdown.py
==================
Render del reporte final en Markdown.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from report_common import (
    _at,
    _fmt,
    _fmt_sci_short,
    _md_table,
    _poly_equation,
    _relative_to,
    _short_method,
    build_diagnostics,
)


def render_markdown(
    cases: list[CaseResult],
    stats: dict[str, object] | None,
    meta: dict[str, object],
) -> str:
    """Construye el reporte final en Markdown."""
    out: list[str] = []
    add = out.append
    ok_cases = [c for c in cases if c.error is None]

    add("# Reporte final — Regresión polinómica sobre telemetría")
    add("")
    add("**Versión:** Corte 3 — Entrega final  ")
    add("**Módulo:** 3 — Orquestador final (`src/main_pipeline.py`)  ")
    add(f"**Dataset crudo:** `{meta['raw_path']}`  ")
    add(f"**Repeticiones por benchmark:** {meta['repeats']}  ")
    add("")

    # -- 1. Resumen ejecutivo -------------------------------------------------
    add("## 1. Resumen ejecutivo")
    add("")
    add(
        f"Se ejecutó el pipeline completo (limpieza → matrices → Cholesky → LU → "
        f"Newton-Raphson → evaluación) sobre **{len(cases)} caso(s)**, de los cuales "
        f"**{len(ok_cases)}** terminaron sin errores."
    )
    add("")

    if ok_cases:
        headers = ["Caso", "Obs.", "Parám.", "R²", "RMSE", "κ(XᵀX)", "Δβ máx.", "Método más rápido"]
        rows = []
        for case in ok_cases:
            rows.append([
                case.tag,
                str(case.n_obs),
                str(case.n_params),
                _fmt(case.metrics.get("r2")),
                _fmt(case.metrics.get("rmse"), sci=True),
                _fmt_sci_short(case.condition_number),
                _fmt_sci_short(case.beta_delta),
                _short_method(case.fastest_method),
            ])
        add(_md_table(headers, rows, ["---", "---:", "---:", "---:", "---:", "---:", "---:", "---"]))
        add("")
        add(
            "El ajuste se evalúa con el β de referencia (Cholesky); Δβ máx. es la "
            "mayor diferencia absoluta entre los coeficientes de Cholesky y los de "
            "LU en Python puro."
        )
        add("")

    # -- 2. Pipeline ejecutado ------------------------------------------------
    add("## 2. Pipeline ejecutado")
    add("")
    add("```")
    add("data_prep.py       →  dataset limpio + X, XᵀX, Xᵀy, y  (.npy)")
    add("      ↓")
    add("cholesky_solver.py →  β (Cholesky) + comparativa vs LU numpy + gráfica")
    add("      ↓")
    add("lu_solver.py       →  β (LU Python puro) + benchmark de operaciones")
    add("      ↓")
    add("newton_raphson.py  →  umbral de saturación t* + validación vs scipy")
    add("      ↓")
    add("main_pipeline.py   →  métricas, validación cruzada y reporte final")
    add("```")
    add("")
    stage_labels = {
        "prep": "Preparación de datos (Corte 1)",
        "cholesky": "Cholesky + comparativa (Corte 2)",
        "lu_puro": "LU Python puro + benchmark (Corte 2)",
        "newton": "Newton-Raphson + validación (Corte 3)",
    }
    rows = []
    for key, label in stage_labels.items():
        if key == "prep" and meta.get("skip_prep"):
            rows.append([f"{label} — omitido con `--skip-prep`", "—"])
            continue
        total = sum(c.timings.get(key, 0.0) for c in cases)
        rows.append([label, f"{total:.4f} s"])
    rows.append(["Generación de reporte y tablas resumen", "—"])
    rows.append(["**Tiempo total del orquestador**", f"**{float(meta['elapsed_s']):.4f} s**"])
    add(_md_table(["Etapa", "Tiempo acumulado"], rows, ["---", "---:"]))
    add("")

    # -- 3. Calidad de datos --------------------------------------------------
    add("## 3. Calidad de datos (Corte 1)")
    add("")
    if stats:
        rows = [
            ["Filas crudas", f"{stats['n_raw']:,}"],
            ["Duplicados exactos eliminados", f"{stats['n_duplicados']:,}"],
            ["Valores nulos en sensores", f"{stats['n_nulos_sensores']:,}"],
            ["Filas tras imputación por máquina", f"{stats['n_tras_nulos']:,}"],
            ["Outliers IQR eliminados", f"{stats['n_outliers']:,}"],
            ["**Filas limpias finales**", f"**{stats['n_limpio']:,}**"],
            ["Máquinas en el dataset limpio", f"{stats['n_maquinas']:,}"],
            ["Rango temporal", f"{stats['fecha_min']} → {stats['fecha_max']}"],
        ]
        add(_md_table(["Métrica", "Valor"], rows, ["---", "---:"]))
        add("")
        add(
            "Limpieza aplicada: eliminación de duplicados, imputación de nulos por "
            "máquina, filtro de outliers por IQR (k = 1.5) y normalización del eje "
            "temporal `t_norm` a [0, 1] por máquina."
        )
    else:
        add("_No se pudo analizar el CSV crudo (archivo no encontrado); se usaron las matrices existentes._")
    add("")

    # -- 4. Detalle por caso --------------------------------------------------
    add("## 4. Detalle por caso")
    add("")
    if not cases:
        add("_No se ejecutó ningún caso._")
        add("")

    for index, case in enumerate(cases, start=1):
        add(f"### 4.{index} {case.config.label}")
        add("")
        if case.error:
            message = " ".join(str(case.error).split())
            add(f"> **Error:** `{message}`")
            add("")
            continue

        add(
            f"- Observaciones: **{case.n_obs}** · Parámetros: **{case.n_params}** · "
            f"Rango de X: **{case.rank}**"
        )
        add(f"- Número de condición: **κ(XᵀX) = {_fmt(case.condition_number, sci=True)}**")
        add(f"- Ecuación ajustada: `{_poly_equation(case.beta_reference)}`")
        add("")

        add("**Coeficientes β (orden creciente de grado)**")
        add("")
        rows = []
        for degree, _ in enumerate(case.beta_reference):
            chol = _at(case.beta_cholesky, degree)
            lu_np = _at(case.beta_lu_numpy, degree)
            lu_py = _at(case.beta_lu_pure, degree)
            diff = abs(chol - lu_py) if chol is not None and lu_py is not None else None
            rows.append([
                str(degree),
                _fmt(chol, digits=10),
                _fmt(lu_np, digits=10),
                _fmt(lu_py, digits=10),
                _fmt(diff, sci=True),
            ])
        add(_md_table(
            ["Grado", "β Cholesky", "β LU numpy", "β LU Python puro", "Diferencia abs."],
            rows,
            ["---:", "---:", "---:", "---:", "---:"],
        ))
        add("")

        add("**Métricas de ajuste (β de referencia)**")
        add("")
        metrics = case.metrics
        rows = [
            ["R²", _fmt(metrics.get("r2"))],
            ["RMSE", _fmt(metrics.get("rmse"), sci=True)],
            ["MAE", _fmt(metrics.get("mae"), sci=True)],
            ["Error absoluto máximo", _fmt(metrics.get("max_abs_error"), sci=True)],
            ["Suma de cuadrados residual (SSE)", _fmt(metrics.get("sse"), sci=True)],
            ["Grados de libertad (n − p)", str(metrics.get("dof", "—"))],
        ]
        add(_md_table(["Métrica", "Valor"], rows, ["---", "---:"]))
        add("")

        add("**Comparación de solvers sobre XᵀX β = Xᵀy**")
        add("")
        rows = []
        for _, row in case.comparison.iterrows():
            ops = row["operaciones_contadas"]
            rows.append([
                str(row["metodo"]),
                _fmt(row["tiempo_ms"]),
                _fmt(row["error_residual"], sci=True),
                "—" if ops is None or (isinstance(ops, float) and not np.isfinite(ops)) else f"{int(ops)}",
                str(row["flops_teoricos"]),
            ])
        add(_md_table(
            ["Método", "Tiempo (ms)", "‖XᵀXβ − Xᵀy‖", "Operaciones contadas", "Costo teórico"],
            rows,
            ["---", "---:", "---:", "---:", "---:"],
        ))
        add("")

        add("**Umbral de saturación (Newton-Raphson)**")
        add("")
        if case.nr:
            t0 = getattr(case.nr.get("result_obj"), "t0", float("nan"))
            days_txt = (
                f"{_fmt(case.nr_t_star_days)} días"
                if np.isfinite(case.nr_t_star_days) else "—"
            )
            rows = [
                ["Umbral objetivo", _fmt(case.threshold)],
                ["t₀ (punto medio del cambio de signo)", _fmt(t0, digits=6)],
                ["t* (raíz)", _fmt(case.nr_t_star, digits=12)],
                ["Iteraciones", str(case.nr_iterations)],
                ["¿Convergió?", "Sí" if case.nr.get("converged") else "No"],
                ["Residual |P(t*) − umbral|", _fmt(case.nr_residual, sci=True)],
                ["Error vs scipy.brentq", _fmt(case.nr_error_scipy, sci=True)],
                ["Equivalente en días", days_txt],
            ]
            add(_md_table(["Métrica", "Valor"], rows, ["---", "---:"]))
            add("")
            add(
                f"El umbral se alcanza en t* = {_fmt(case.nr_t_star, digits=6)} unidades "
                f"de t_norm. Como una unidad equivale a {_fmt(case.observed_days)} días "
                f"observados, la extrapolación es de aproximadamente {days_txt}."
            )
            add("")
            nr_plot = case.artifacts.get("nr_plot")
            if nr_plot and Path(nr_plot).exists():
                rel = _relative_to(nr_plot, Path(meta["report_dir"]))
                add(f"![Convergencia Newton-Raphson {case.config.label}]({rel})")
                add("")
                add(f"_Gráfica: `{rel}`_")
                add("")
        else:
            add("_No se pudo calcular el umbral para este caso._")
            add("")

        add("**Diagnóstico**")
        add("")
        for note in case.notes:
            add(f"- {note}")
        add("")

        plot_path = case.artifacts.get("plot")
        if plot_path and Path(plot_path).exists():
            rel = _relative_to(plot_path, Path(meta["report_dir"]))
            add(f"![Ajuste {case.config.label}]({rel})")
            add("")
            add(f"_Gráfica: `{rel}`_")
            add("")

    # -- 5. Validación cruzada ------------------------------------------------
    add("## 5. Validación cruzada Cholesky ↔ LU")
    add("")
    if ok_cases:
        rows = []
        for case in ok_cases:
            coincides = (
                np.isfinite(case.beta_delta_rel) and case.beta_delta_rel <= 1e-8
            )
            rows.append([
                case.tag,
                _fmt(case.beta_delta, sci=True),
                _fmt(case.beta_delta_rel, sci=True),
                "Sí" if coincides else "No",
            ])
        add(_md_table(
            ["Caso", "‖Δβ‖∞", "‖Δβ‖₂ / ‖β_chol‖₂", "¿Coinciden (≤ 1e-8)?"],
            rows,
            ["---", "---:", "---:", "---"],
        ))
        add("")
        add(
            "Ambos métodos resuelven el mismo sistema de ecuaciones normales, por lo "
            "que deben entregar los mismos coeficientes salvo error de redondeo. "
            "Una diferencia mayor a la tolerancia indicaría un problema de "
            "condicionamiento o un error de implementación."
        )
    else:
        add("_No hay casos exitosos para validar._")
    add("")

    # -- 6. Umbral de saturación ----------------------------------------------
    add("## 6. Umbral de saturación (Newton-Raphson)")
    add("")
    nr_cases = [c for c in ok_cases if c.nr]
    if nr_cases:
        rows = []
        for case in nr_cases:
            days_txt = (
                _fmt(case.nr_t_star_days)
                if np.isfinite(case.nr_t_star_days) else "—"
            )
            rows.append([
                case.tag,
                _fmt(case.threshold),
                _fmt(case.nr_t_star, digits=6),
                str(case.nr_iterations),
                "Sí" if case.nr.get("converged") else "No",
                _fmt(case.nr_residual, sci=True),
                _fmt(case.nr_error_scipy, sci=True),
                days_txt,
            ])
        add(_md_table(
            ["Caso", "Umbral", "t*", "Iter.", "¿Convergió?", "Residual",
             "Error vs scipy", "Días equiv."],
            rows,
            ["---", "---:", "---:", "---:", "---", "---:", "---:", "---:"],
        ))
        add("")
        add(
            "Newton-Raphson resuelve f(t) = P(t) − umbral = 0. El t₀ se obtiene por "
            "cambio de signo en [0, 20] y el resultado se valida contra "
            "`scipy.optimize.brentq`. La extrapolación en días multiplica t* por la "
            "duración observada de la serie de cada máquina."
        )
        add("")
        for case in nr_cases:
            if np.isfinite(case.nr_t_star_days):
                add(
                    f"- **{case.tag}:** t* = {_fmt(case.nr_t_star, digits=6)} → "
                    f"≈ {_fmt(case.nr_t_star_days)} días "
                    f"(≈ {_fmt(case.nr_t_star_days / 30.44)} meses) desde el inicio "
                    f"del monitoreo."
                )
        add("")
    else:
        add("_No hay casos con umbral calculado._")
        add("")

    # -- 7. Lectura de los resultados -----------------------------------------
    add("## 7. Lectura de los resultados")
    add("")
    if ok_cases:
        kappas = [c.condition_number for c in ok_cases if np.isfinite(c.condition_number)]
        r2s = [c.metrics.get("r2", float("nan")) for c in ok_cases]
        r2s = [r for r in r2s if np.isfinite(r)]
        if kappas:
            add(
                f"- Condicionamiento: κ(XᵀX) va de **{_fmt(min(kappas), sci=True)}** a "
                f"**{_fmt(max(kappas), sci=True)}**. La normalización de t a [0, 1] "
                "mantiene el sistema manejable para grados 1 y 2."
            )
        if r2s:
            add(
                f"- Bondad de ajuste: R² entre **{_fmt(min(r2s))}** y **{_fmt(max(r2s))}** "
                "según el sensor y la máquina; el modelo es descriptivo de la tendencia, "
                "no un predictor de fallas."
            )
        add(
            "- Costo algorítmico: el conteo de operaciones (independiente del lenguaje) "
            "confirma que Cholesky requiere aproximadamente la mitad de flops que LU; "
            "en sistemas 3×3 el tiempo de pared está dominado por el overhead de "
            "numpy, por lo que el benchmark de operaciones es la métrica más confiable."
        )
        add(
            "- Trazabilidad: cada caso deja sus matrices, coeficientes, tablas y gráfica "
            "en `outputs/`, y este reporte se regenera con un solo comando."
        )
    else:
        add("_Sin casos exitosos: revisa los errores de la sección 4._")
    add("")

    # -- 7. Artefactos --------------------------------------------------------
    add("## 8. Artefactos generados")
    add("")
    rows = []
    for key, path in sorted(meta["extra_artifacts"].items()):
        rows.append([f"`{_relative_to(path, Path(meta['report_dir']))}`", key])
    if meta.get("report_html"):
        rows.append([
            f"`{_relative_to(meta['report_html'], Path(meta['report_dir']))}`",
            "Reporte final en HTML (autocontenido, gráficas embebidas)",
        ])
    rows.append([
        f"`{_relative_to(meta['report_md'], Path(meta['report_dir']))}`",
        "Reporte final en Markdown (este archivo)",
    ])
    add(_md_table(["Archivo", "Contenido"], rows, ["---", "---"]))
    add("")
    add("Además, cada caso genera en `outputs/`:")
    add("")
    add("- `comparativa_lu_cholesky_<caso>.csv` — Cholesky vs LU (numpy): tiempo, residual, κ.")
    add("- `benchmark_lu_cholesky_<caso>.csv` — LU Python puro vs Cholesky: tiempo y operaciones.")
    add("- `coeficientes_lu_<caso>.csv` — β obtenidos por LU en Python puro.")
    add("- `ajuste_polinomio_<caso>.png` — datos de telemetría y P(t) ajustado.")
    add("- `umbral_saturacion_<caso>.csv` — t*, iteraciones, residual y error vs scipy.")
    add("- `iteraciones_nr_<caso>.csv` — historial de iteraciones de Newton-Raphson.")
    add("- `convergencia_nr_<caso>.png` — convergencia del residual y trayectoria de t.")
    add("")
    add(
        "El primer caso además escribe los nombres canónicos "
        "(`comparativa_lu_cholesky.csv`, `benchmark_lu_cholesky.csv`, "
        "`coeficientes_lu.csv`, `ajuste_polinomio.png`, `umbral_saturacion.csv`, "
        "`iteraciones_nr.csv`, `convergencia_nr.png`) para no romper los comandos "
        "documentados de los módulos de los cortes 2 y 3."
    )
    add("")

    # -- 8. Reproducibilidad --------------------------------------------------
    add("## 9. Reproducibilidad")
    add("")
    add("```bash")
    add(meta["command"])
    add("```")
    add("")
    add(
        f"Entorno: Python {meta['python']} · numpy {meta['numpy']} · "
        f"pandas {meta['pandas']} · scipy {meta['scipy']} · {meta['platform']}."
    )
    add("")
    return "\n".join(out)
