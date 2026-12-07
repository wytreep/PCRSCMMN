"""
report_common.py
================
Utilidades compartidas por los reportes Markdown y HTML: formato de números,
tablas, imágenes embebidas, exportación a PDF y diagnósticos automáticos.
"""

from __future__ import annotations

import base64
import html
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np


def _fmt(value, digits: int = 4, sci: bool = False) -> str:
    """Formatea números para las tablas del reporte."""
    if value is None:
        return "—"
    try:
        x = float(value)
    except (TypeError, ValueError):
        return str(value)
    if not np.isfinite(x):
        return "—"
    if sci or (x != 0.0 and (abs(x) < 1e-3 or abs(x) >= 1e6)):
        return f"{x:.3e}"
    return f"{x:.{digits}f}"


def _fmt_sci_short(value, digits: int = 1) -> str:
    """Notación científica compacta (p. ej. 4.6e-13) para tablas estrechas."""
    if value is None:
        return "—"
    try:
        x = float(value)
    except (TypeError, ValueError):
        return str(value)
    if not np.isfinite(x):
        return "—"
    return f"{x:.{digits}e}"


def _short_method(name: str) -> str:
    """Nombre corto del solver para la tabla del resumen ejecutivo."""
    return {
        "Cholesky (numpy vectorizado)": "Cholesky numpy",
        "LU (numpy, pivoteo parcial)": "LU numpy",
        "LU (Python puro, pivoteo parcial)": "LU Python puro",
    }.get(str(name), str(name))


def _relative_to(path: Path, base: Path) -> str:
    """Devuelve `path` relativo a `base` cuando sea posible (rutas legibles)."""
    try:
        return Path(path).resolve().relative_to(Path(base).resolve()).as_posix()
    except ValueError:
        return Path(path).as_posix()




def _poly_equation(beta: np.ndarray | None) -> str:
    """Escribe P(t) = b0 + b1·t + b2·t^2 ... con el signo correcto."""
    if beta is None:
        return "—"
    terms: list[str] = []
    for k, coef in enumerate(beta):
        coef = float(coef)
        if k == 0:
            terms.append(f"{coef:.6g}")
            continue
        var = "t" if k == 1 else f"t^{k}"
        sign = "+" if coef >= 0 else "-"
        terms.append(f"{sign} {abs(coef):.6g}·{var}")
    return "P(t) = " + " ".join(terms)


def _md_table(headers: list[str], rows: list[list[str]], align: list[str] | None = None) -> str:
    """Tabla Markdown sin depender de `tabulate`."""
    align = align or ["---"] * len(headers)
    lines = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join(align) + "|",
    ]
    lines += ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]
    return "\n".join(lines)


def _html_table(
    headers: list[str],
    rows: list[list[str]],
    numeric_from: int = 1,
    escape_cells: bool = True,
) -> str:
    """Tabla HTML con alineación numérica a la derecha."""
    head = "".join(f"<th>{html.escape(str(h))}</th>" for h in headers)
    body = []
    for row in rows:
        cells = []
        for i, cell in enumerate(row):
            css = ' class="num"' if i >= numeric_from else ""
            text = html.escape(str(cell)) if escape_cells else str(cell)
            cells.append(f"<td{css}>{text}</td>")
        body.append("<tr>" + "".join(cells) + "</tr>")
    return (
        "<table><thead><tr>" + head + "</tr></thead><tbody>"
        + "".join(body)
        + "</tbody></table>"
    )


def _data_uri(path: Path) -> str:
    """Convierte un PNG en data-URI para un reporte HTML autocontenido."""
    payload = base64.b64encode(Path(path).read_bytes()).decode("ascii")
    return f"data:image/png;base64,{payload}"



def _find_browser() -> Path | None:
    """Busca Microsoft Edge o Google Chrome en las rutas típicas de Windows/PATH."""
    candidates: list[Path] = []
    for env_var in ("ProgramFiles(x86)", "ProgramFiles", "LOCALAPPDATA"):
        base = os.environ.get(env_var)
        if not base:
            continue
        candidates += [
            Path(base) / "Microsoft" / "Edge" / "Application" / "msedge.exe",
            Path(base) / "Google" / "Chrome" / "Application" / "chrome.exe",
        ]
    for name in ("msedge", "chrome"):
        found = shutil.which(name)
        if found:
            candidates.append(Path(found))
    return next((path for path in candidates if path.exists()), None)


def export_pdf(html_path: str | Path, pdf_path: str | Path, timeout: int = 120) -> Path:
    """Convierte el reporte HTML a PDF con Edge/Chrome en modo headless."""
    html_path = Path(html_path)
    pdf_path = Path(pdf_path)
    if not html_path.exists():
        raise FileNotFoundError(f"No existe el reporte HTML: {html_path}")

    browser = _find_browser()
    if browser is None:
        raise RuntimeError(
            "No se encontró Microsoft Edge ni Google Chrome para exportar el PDF. "
            "Instala uno de ellos o abre outputs/reporte_final.html y usa "
            "'Imprimir → Guardar como PDF'."
        )

    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    command = [
        str(browser),
        "--headless=new",
        "--disable-gpu",
        "--no-pdf-header-footer",
        "--run-all-compositor-stages-before-draw",
        "--virtual-time-budget=3000",
        f"--print-to-pdf={pdf_path.resolve()}",
        html_path.resolve().as_uri(),
    ]
    completed = subprocess.run(
        command, capture_output=True, text=True, timeout=timeout
    )
    if not pdf_path.exists():
        detail = (completed.stderr or completed.stdout or "").strip()[:500]
        raise RuntimeError(
            f"La exportación a PDF falló (código {completed.returncode}). {detail}"
        )
    return pdf_path


def build_diagnostics(result: CaseResult) -> list[str]:
    """Genera observaciones legibles a partir de las métricas del caso."""
    notes: list[str] = []
    kappa = result.condition_number

    if np.isfinite(kappa):
        if kappa > 1e6:
            notes.append(
                f"κ(XᵀX) = {_fmt(kappa, sci=True)}: sistema **muy mal condicionado**. "
                "Los coeficientes pueden ser muy sensibles a cambios mínimos en los datos; "
                "conviene bajar el grado del polinomio o revisar la normalización de t."
            )
        elif kappa > 1e4:
            notes.append(
                f"κ(XᵀX) = {_fmt(kappa, sci=True)}: condicionamiento moderadamente alto. "
                "Mantener t normalizado en [0, 1] y grados bajos ayuda a controlar el error."
            )
        else:
            notes.append(
                f"κ(XᵀX) = {_fmt(kappa, sci=True)}: sistema bien condicionado; "
                "el error numérico amplificado por la matriz es pequeño."
            )

    if result.rank and result.n_params and result.rank < result.n_params:
        notes.append(
            f"X tiene rango deficiente ({result.rank} < {result.n_params}): "
            "XᵀX es singular y los coeficientes no son únicos. Reduce el grado del polinomio."
        )

    delta_rel = result.beta_delta_rel
    if np.isfinite(delta_rel):
        if delta_rel <= 1e-8:
            notes.append(
                "Validación cruzada correcta: Cholesky y LU coinciden con un error "
                f"relativo de {_fmt(delta_rel, sci=True)} en los coeficientes β."
            )
        else:
            notes.append(
                "Cholesky y LU difieren en los coeficientes β "
                f"(error relativo {_fmt(delta_rel, sci=True)}, máximo {_fmt(result.beta_delta, sci=True)}). "
                "Revisar condicionamiento y tolerancias si la diferencia no es de redondeo."
            )

    r2 = result.metrics.get("r2", float("nan"))
    if np.isfinite(r2):
        if r2 < 0.3:
            notes.append(
                f"R² = {_fmt(r2)}: el polinomio explica poca varianza del sensor; "
                "considera otro grado o revisa si el sensor tiene tendencia polinómica."
            )
        elif r2 < 0.7:
            notes.append(
                f"R² = {_fmt(r2)}: ajuste moderado; el modelo captura la tendencia "
                "principal pero deja variabilidad sin explicar."
            )

    return notes



def _at(array: np.ndarray | None, index: int):
    if array is None or index >= len(array):
        return None
    return float(array[index])

