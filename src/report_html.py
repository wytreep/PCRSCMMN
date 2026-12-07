"""
report_html.py
==============
Render del reporte final en HTML autocontenido (CSS y gráficas embebidas).
"""

from __future__ import annotations

import html
from pathlib import Path

import numpy as np

from report_common import (
    _at,
    _data_uri,
    _fmt,
    _fmt_sci_short,
    _html_table,
    _poly_equation,
    _relative_to,
    _short_method,
    build_diagnostics,
)


_HTML_CSS = """
:root { color-scheme: light; }
* { box-sizing: border-box; }
body { font-family: -apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
       margin: 0; padding: 32px 20px 64px; background: #f6f7f9; color: #1f2328; }
main { max-width: 1080px; margin: 0 auto; background: #fff; padding: 40px 44px;
       border-radius: 14px; box-shadow: 0 1px 3px rgba(0,0,0,.08); }
h1 { font-size: 1.9rem; margin: 0 0 6px; }
h2 { font-size: 1.3rem; margin: 38px 0 12px; padding-bottom: 6px; border-bottom: 1px solid #e4e7eb; }
h3 { font-size: 1.08rem; margin: 26px 0 10px; }
h4 { font-size: .96rem; margin: 18px 0 8px; }
p, li { line-height: 1.6; }
code, pre { font-family: "Cascadia Mono", Consolas, monospace; font-size: .9em; }
pre { background: #f3f4f6; padding: 16px 18px; border-radius: 8px; overflow-x: auto; }
code { background: #f3f4f6; padding: 1px 5px; border-radius: 4px; }
pre code { background: none; padding: 0; }
table { border-collapse: collapse; width: 100%; margin: 12px 0 18px; font-size: .92rem; }
th, td { padding: 7px 10px; border-bottom: 1px solid #e4e7eb; text-align: left; }
th { background: #fafbfc; font-weight: 600; }
td.num { text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }
tbody tr:hover { background: #fafbfc; }
.meta { color: #57606a; font-size: .92rem; margin: 0 0 4px; }
.badge { display: inline-block; padding: 2px 9px; border-radius: 999px; font-size: .78rem;
         font-weight: 600; background: #ddf4e4; color: #116329; }
.badge.err { background: #ffe9e9; color: #a40e26; }
img { max-width: 100%; border: 1px solid #e4e7eb; border-radius: 10px; margin: 8px 0; }
.note { background: #fff8e6; border-left: 4px solid #d4a72c; padding: 10px 14px;
        border-radius: 6px; margin: 8px 0; }
footer { margin-top: 44px; padding-top: 14px; border-top: 1px solid #e4e7eb;
         color: #6e7781; font-size: .85rem; }

@page { size: A4; margin: 16mm 14mm; }
@media print {
  body { background: #fff; padding: 0; }
  main { max-width: none; padding: 0; border-radius: 0; box-shadow: none; }
  h2, h3, h4 { break-after: avoid-page; }
  img, pre { break-inside: avoid; }
  tr { break-inside: avoid; }
  thead { display: table-header-group; }
  tbody tr:hover { background: none; }
  a { color: inherit; text-decoration: none; }
}
"""


def render_html(
    cases: list[CaseResult],
    stats: dict[str, object] | None,
    meta: dict[str, object],
) -> str:
    """Construye el reporte final en HTML, con las gráficas embebidas."""
    ok_cases = [c for c in cases if c.error is None]
    body: list[str] = []

    body.append("<h1>Reporte final — Regresión polinómica sobre telemetría</h1>")
    body.append('<p class="meta"><strong>Versión:</strong> Corte 3 — Entrega final</p>')
    body.append('<p class="meta"><strong>Módulo:</strong> 3 — Orquestador final (<code>src/main_pipeline.py</code>)</p>')
    body.append(f'<p class="meta"><strong>Dataset crudo:</strong> <code>{html.escape(str(meta["raw_path"]))}</code></p>')
    body.append(f'<p class="meta"><strong>Repeticiones por benchmark:</strong> {meta["repeats"]}</p>')

    # 1. Resumen ejecutivo
    body.append("<h2>1. Resumen ejecutivo</h2>")
    body.append(
        f"<p>Se ejecutó el pipeline completo (limpieza → matrices → Cholesky → LU → "
        f"Newton-Raphson → evaluación) sobre <strong>{len(cases)} caso(s)</strong>, de los cuales "
        f"<strong>{len(ok_cases)}</strong> terminaron sin errores.</p>"
    )
    if ok_cases:
        headers = ["Caso", "Obs.", "Parám.", "R²", "RMSE", "κ(XᵀX)", "Δβ máx.", "Método más rápido"]
        rows = [
            [
                case.tag, str(case.n_obs), str(case.n_params),
                _fmt(case.metrics.get("r2")),
                _fmt(case.metrics.get("rmse"), sci=True),
                _fmt_sci_short(case.condition_number),
                _fmt_sci_short(case.beta_delta),
                _short_method(case.fastest_method),
            ]
            for case in ok_cases
        ]
        body.append(_html_table(headers, rows))
        body.append(
            "<p>El ajuste se evalúa con el β de referencia (Cholesky); Δβ máx. es la "
            "mayor diferencia absoluta entre los coeficientes de Cholesky y los de "
            "LU en Python puro.</p>"
        )

    # 2. Pipeline
    body.append("<h2>2. Pipeline ejecutado</h2>")
    body.append(
        "<pre><code>data_prep.py       →  dataset limpio + X, XᵀX, Xᵀy, y  (.npy)\n"
        "      ↓\n"
        "cholesky_solver.py →  β (Cholesky) + comparativa vs LU numpy + gráfica\n"
        "      ↓\n"
        "lu_solver.py       →  β (LU Python puro) + benchmark de operaciones\n"
        "      ↓\n"
        "newton_raphson.py  →  umbral de saturación t* + validación vs scipy\n"
        "      ↓\n"
        "main_pipeline.py   →  métricas, validación cruzada y reporte final</code></pre>"
    )
    stage_labels = {
        "prep": "Preparación de datos (Corte 1)",
        "cholesky": "Cholesky + comparativa (Corte 2)",
        "lu_puro": "LU Python puro + benchmark (Corte 2)",
        "newton": "Newton-Raphson + validación (Corte 3)",
    }
    rows = []
    for key, label in stage_labels.items():
        if key == "prep" and meta.get("skip_prep"):
            rows.append([f"{label} — omitido con --skip-prep", "—"])
            continue
        rows.append([label, f"{sum(c.timings.get(key, 0.0) for c in cases):.4f} s"])
    rows.append(["Generación de reporte y tablas resumen", "—"])
    rows.append(["Tiempo total del orquestador", f"{float(meta['elapsed_s']):.4f} s"])
    body.append(_html_table(["Etapa", "Tiempo acumulado"], rows))

    # 3. Calidad de datos
    body.append("<h2>3. Calidad de datos (Corte 1)</h2>")
    if stats:
        rows = [
            ["Filas crudas", f"{stats['n_raw']:,}"],
            ["Duplicados exactos eliminados", f"{stats['n_duplicados']:,}"],
            ["Valores nulos en sensores", f"{stats['n_nulos_sensores']:,}"],
            ["Filas tras imputación por máquina", f"{stats['n_tras_nulos']:,}"],
            ["Outliers IQR eliminados", f"{stats['n_outliers']:,}"],
            ["Filas limpias finales", f"{stats['n_limpio']:,}"],
            ["Máquinas en el dataset limpio", f"{stats['n_maquinas']:,}"],
            ["Rango temporal", f"{stats['fecha_min']} → {stats['fecha_max']}"],
        ]
        body.append(_html_table(["Métrica", "Valor"], rows))
        body.append(
            "<p>Limpieza aplicada: eliminación de duplicados, imputación de nulos por "
            "máquina, filtro de outliers por IQR (k = 1.5) y normalización del eje "
            "temporal <code>t_norm</code> a [0, 1] por máquina.</p>"
        )
    else:
        body.append("<p><em>No se pudo analizar el CSV crudo (archivo no encontrado).</em></p>")

    # 4. Casos
    body.append("<h2>4. Detalle por caso</h2>")
    for index, case in enumerate(cases, start=1):
        body.append(f"<h3>4.{index} {html.escape(case.config.label)}</h3>")
        if case.error:
            body.append(f'<p><span class="badge err">Error</span> <code>{html.escape(case.error)}</code></p>')
            continue

        body.append(
            f"<p>Observaciones: <strong>{case.n_obs}</strong> · "
            f"Parámetros: <strong>{case.n_params}</strong> · "
            f"Rango de X: <strong>{case.rank}</strong> · "
            f"κ(XᵀX): <strong>{_fmt(case.condition_number, sci=True)}</strong></p>"
        )
        body.append(
            f"<p>Ecuación ajustada: <code>{html.escape(_poly_equation(case.beta_reference))}</code></p>"
        )

        body.append("<h4>Coeficientes β (orden creciente de grado)</h4>")
        rows = []
        for degree, _ in enumerate(case.beta_reference):
            chol = _at(case.beta_cholesky, degree)
            lu_np = _at(case.beta_lu_numpy, degree)
            lu_py = _at(case.beta_lu_pure, degree)
            diff = abs(chol - lu_py) if chol is not None and lu_py is not None else None
            rows.append([
                str(degree), _fmt(chol, digits=10), _fmt(lu_np, digits=10),
                _fmt(lu_py, digits=10), _fmt(diff, sci=True),
            ])
        body.append(_html_table(
            ["Grado", "β Cholesky", "β LU numpy", "β LU Python puro", "Diferencia abs."], rows
        ))

        body.append("<h4>Métricas de ajuste (β de referencia)</h4>")
        metrics = case.metrics
        rows = [
            ["R²", _fmt(metrics.get("r2"))],
            ["RMSE", _fmt(metrics.get("rmse"), sci=True)],
            ["MAE", _fmt(metrics.get("mae"), sci=True)],
            ["Error absoluto máximo", _fmt(metrics.get("max_abs_error"), sci=True)],
            ["Suma de cuadrados residual (SSE)", _fmt(metrics.get("sse"), sci=True)],
            ["Grados de libertad (n − p)", str(metrics.get("dof", "—"))],
        ]
        body.append(_html_table(["Métrica", "Valor"], rows))

        body.append("<h4>Comparación de solvers sobre XᵀX β = Xᵀy</h4>")
        rows = []
        for _, row in case.comparison.iterrows():
            ops = row["operaciones_contadas"]
            ops_txt = (
                "—"
                if ops is None or (isinstance(ops, float) and not np.isfinite(ops))
                else f"{int(ops)}"
            )
            rows.append([
                str(row["metodo"]),
                _fmt(row["tiempo_ms"]),
                _fmt(row["error_residual"], sci=True),
                ops_txt,
                str(row["flops_teoricos"]),
            ])
        body.append(_html_table(
            ["Método", "Tiempo (ms)", "‖XᵀXβ − Xᵀy‖", "Operaciones contadas", "Costo teórico"],
            rows,
        ))

        body.append("<h4>Umbral de saturación (Newton-Raphson)</h4>")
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
            body.append(_html_table(["Métrica", "Valor"], rows))
            body.append(
                f"<p>El umbral se alcanza en <strong>t* = {_fmt(case.nr_t_star, digits=6)}</strong> "
                f"unidades de t_norm; con {_fmt(case.observed_days)} días observados, "
                f"equivale a aproximadamente <strong>{days_txt}</strong>.</p>"
            )
            nr_plot = case.artifacts.get("nr_plot")
            if nr_plot and Path(nr_plot).exists():
                body.append(
                    f'<img alt="Convergencia Newton-Raphson {html.escape(case.config.label)}" '
                    f'src="{_data_uri(Path(nr_plot))}">'
                )
        else:
            body.append("<p><em>No se pudo calcular el umbral para este caso.</em></p>")

        body.append("<h4>Diagnóstico</h4><ul>")
        for note in case.notes:
            body.append(f"<li>{html.escape(note).replace('**', '')}</li>")
        body.append("</ul>")

        plot_path = case.artifacts.get("plot")
        if plot_path and Path(plot_path).exists():
            body.append(
                f'<img alt="Ajuste {html.escape(case.config.label)}" '
                f'src="{_data_uri(Path(plot_path))}">'
            )

    # 5. Validación cruzada
    body.append("<h2>5. Validación cruzada Cholesky ↔ LU</h2>")
    if ok_cases:
        rows = []
        for case in ok_cases:
            coincides = np.isfinite(case.beta_delta_rel) and case.beta_delta_rel <= 1e-8
            rows.append([
                case.tag,
                _fmt(case.beta_delta, sci=True),
                _fmt(case.beta_delta_rel, sci=True),
                "Sí" if coincides else "No",
            ])
        body.append(_html_table(
            ["Caso", "‖Δβ‖∞", "‖Δβ‖₂ / ‖β_chol‖₂", "¿Coinciden (≤ 1e-8)?"], rows
        ))
        body.append(
            "<p>Ambos métodos resuelven el mismo sistema de ecuaciones normales, por lo "
            "que deben entregar los mismos coeficientes salvo error de redondeo.</p>"
        )
    else:
        body.append("<p><em>No hay casos exitosos para validar.</em></p>")

    # 6. Umbral de saturación
    body.append("<h2>6. Umbral de saturación (Newton-Raphson)</h2>")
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
        body.append(_html_table(
            ["Caso", "Umbral", "t*", "Iter.", "¿Convergió?", "Residual",
             "Error vs scipy", "Días equiv."],
            rows,
        ))
        body.append(
            "<p>Newton-Raphson resuelve f(t) = P(t) − umbral = 0. El t₀ se obtiene por "
            "cambio de signo en [0, 20] y el resultado se valida contra "
            "<code>scipy.optimize.brentq</code>. La extrapolación en días multiplica t* "
            "por la duración observada de la serie de cada máquina.</p>"
        )
        body.append("<ul>")
        for case in nr_cases:
            if np.isfinite(case.nr_t_star_days):
                body.append(
                    f"<li><strong>{case.tag}:</strong> t* = "
                    f"{_fmt(case.nr_t_star, digits=6)} → ≈ "
                    f"{_fmt(case.nr_t_star_days)} días "
                    f"(≈ {_fmt(case.nr_t_star_days / 30.44)} meses) desde el inicio "
                    f"del monitoreo.</li>"
                )
        body.append("</ul>")
    else:
        body.append("<p><em>No hay casos con umbral calculado.</em></p>")

    # 7. Lectura
    body.append("<h2>7. Lectura de los resultados</h2>")
    if ok_cases:
        kappas = [c.condition_number for c in ok_cases if np.isfinite(c.condition_number)]
        r2s = [c.metrics.get("r2", float("nan")) for c in ok_cases]
        r2s = [r for r in r2s if np.isfinite(r)]
        body.append("<ul>")
        if kappas:
            body.append(
                f"<li>Condicionamiento: κ(XᵀX) va de <strong>{_fmt(min(kappas), sci=True)}</strong> a "
                f"<strong>{_fmt(max(kappas), sci=True)}</strong>. La normalización de t a [0, 1] "
                "mantiene el sistema manejable para grados 1 y 2.</li>"
            )
        if r2s:
            body.append(
                f"<li>Bondad de ajuste: R² entre <strong>{_fmt(min(r2s))}</strong> y "
                f"<strong>{_fmt(max(r2s))}</strong> según sensor y máquina; el modelo describe "
                "la tendencia, no es un predictor de fallas.</li>"
            )
        body.append(
            "<li>Costo algorítmico: el conteo de operaciones confirma que Cholesky requiere "
            "aproximadamente la mitad de flops que LU; en sistemas 3×3 el tiempo de pared está "
            "dominado por el overhead de numpy.</li>"
        )
        body.append(
            "<li>Trazabilidad: cada caso deja matrices, coeficientes, tablas y gráfica en "
            "<code>outputs/</code>, y este reporte se regenera con un solo comando.</li>"
        )
        body.append("</ul>")
    else:
        body.append("<p><em>Sin casos exitosos: revisa la sección 4.</em></p>")

    # 7. Artefactos
    body.append("<h2>8. Artefactos generados</h2>")
    rows = [
        [f"<code>{html.escape(_relative_to(path, Path(meta['report_dir'])))}</code>", key]
        for key, path in sorted(meta["extra_artifacts"].items())
    ]
    if meta.get("report_html"):
        rows.append([
            f"<code>{html.escape(_relative_to(meta['report_html'], Path(meta['report_dir'])))}</code>",
            "Reporte final en HTML (este archivo)",
        ])
    rows.append([
        f"<code>{html.escape(_relative_to(meta['report_md'], Path(meta['report_dir'])))}</code>",
        "Reporte final en Markdown",
    ])
    body.append(_html_table(["Archivo", "Contenido"], rows))
    body.append(
        "<p>Cada caso genera además <code>comparativa_lu_cholesky_&lt;caso&gt;.csv</code>, "
        "<code>benchmark_lu_cholesky_&lt;caso&gt;.csv</code>, "
        "<code>coeficientes_lu_&lt;caso&gt;.csv</code>, "
        "<code>ajuste_polinomio_&lt;caso&gt;.png</code>, "
        "<code>umbral_saturacion_&lt;caso&gt;.csv</code>, "
        "<code>iteraciones_nr_&lt;caso&gt;.csv</code> y "
        "<code>convergencia_nr_&lt;caso&gt;.png</code> en <code>outputs/</code>. "
        "El primer caso conserva además los nombres canónicos de los módulos de los "
        "cortes 2 y 3.</p>"
    )

    # 8. Reproducibilidad
    body.append("<h2>9. Reproducibilidad</h2>")
    body.append(f"<pre><code>{html.escape(str(meta['command']))}</code></pre>")
    body.append(
        f'<p class="meta">Entorno: Python {html.escape(str(meta["python"]))} · '
        f'numpy {html.escape(str(meta["numpy"]))} · pandas {html.escape(str(meta["pandas"]))} · '
        f'scipy {html.escape(str(meta["scipy"]))} · '
        f'{html.escape(str(meta["platform"]))}</p>'
    )
    body.append(
        '<footer>Reporte generado automáticamente por <code>src/main_pipeline.py</code> '
        "(Módulo 3 — Orquestador final).</footer>"
    )

    return (
        "<!DOCTYPE html>\n<html lang=\"es\">\n<head>\n<meta charset=\"utf-8\">\n"
        "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\n"
        "<title>Reporte final — Regresión polinómica sobre telemetría</title>\n"
        f"<style>{_HTML_CSS}</style>\n</head>\n<body>\n<main>\n"
        + "\n".join(body)
        + "\n</main>\n</body>\n</html>\n"
    )
