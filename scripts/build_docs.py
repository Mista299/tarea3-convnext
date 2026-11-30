#!/usr/bin/env python3
"""
Genera las versiones PDF de los documentos del proyecto (informe y guion).

markdown -> HTML (pandoc) -> PDF (weasyprint)

Uso:
    python scripts/build_docs.py
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"
CSS = DOCS / "style.css"

TEMPLATE = """<!DOCTYPE html>
<html lang="es"><head><meta charset="utf-8">
<title>{title}</title>
<style>{css}</style>
</head><body>
{body}
</body></html>
"""


def build(md_file: Path, pdf_file: Path) -> bool:
    html_body = subprocess.run(
        ["pandoc", "-f", "gfm", "-t", "html5", "--standalone", str(md_file)],
        capture_output=True, text=True, check=True).stdout

    # se reescribe con la hoja de estilos propia
    start = html_body.find("<body>")
    end = html_body.find("</body>")
    body = html_body[start + 6:end]

    html = TEMPLATE.format(title=md_file.stem, css=CSS.read_text(encoding="utf-8"), body=body)
    tmp_html = pdf_file.with_suffix(".html")
    tmp_html.write_text(html, encoding="utf-8")

    result = subprocess.run(["weasyprint", str(tmp_html), str(pdf_file)],
                            capture_output=True, text=True)
    tmp_html.unlink(missing_ok=True)
    if result.returncode != 0:
        print(result.stderr[-800:], file=sys.stderr)
        return False
    print(f"  [ok] {pdf_file}")
    return True


def main() -> None:
    jobs = [
        (DOCS / "informe_capas.md", DOCS / "informe_capas.pdf"),
        (DOCS / "guion_presentacion.md", DOCS / "guion_presentacion.pdf"),
    ]
    print("Generando documentos PDF...")
    ok = True
    for md, pdf in jobs:
        if md.exists():
            ok &= build(md, pdf)
        else:
            print(f"  [skip] {md} no existe")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
