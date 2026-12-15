#!/usr/bin/env python3
"""Post-render SEO: agrega <link rel="canonical"> y hreflang a las páginas del libro.

Quarto no genera etiquetas canonical ni hreflang para libros. Este script se
ejecuta como `post-render` de los proyectos español (_quarto.yml) e inglés
(en/_quarto.yml) y procesa ambos idiomas a partir de sus sitemaps:

- canonical: URL absoluta de cada página; `index.html` se reduce a la carpeta
  (`.../`), que es la URL que se enlaza desde fuera.
- hreflang: une cada capítulo español `ruta.html` con su par inglés
  `en/ruta.html` cuando ambos existen; `x-default` apunta al español.
- sitemap.xml: reescribe `.../index.html` como `.../` para que coincida con
  el canonical.

Es idempotente: el bloque insertado va entre marcadores y se reemplaza en cada
ejecución. Solo usa la biblioteca estándar.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

BASE = "https://diego-villalba.com/almacenamienes-y-mineria-de-datos/"
DOCS = Path(__file__).resolve().parent.parent / "docs"
START, END = "<!-- seo:start -->", "<!-- seo:end -->"
BLOCK_RE = re.compile(re.escape(START) + r".*?" + re.escape(END) + r"\n?", re.S)
LOC_RE = re.compile(r"<loc>([^<]+)</loc>")


def page_url(rel: str) -> str:
    """URL pública de una ruta relativa a docs/ (index.html -> carpeta)."""
    if rel == "index.html":
        rel = ""
    elif rel.endswith("/index.html"):
        rel = rel[: -len("index.html")]
    return BASE + rel


def sitemap_pages(sitemap: Path) -> list[str]:
    """Rutas relativas a docs/ de las páginas listadas en un sitemap."""
    if not sitemap.exists():
        return []
    rels = []
    for loc in LOC_RE.findall(sitemap.read_text(encoding="utf-8")):
        if not loc.startswith(BASE):
            continue
        rel = loc[len(BASE):]
        if rel == "" or rel.endswith("/"):
            rel += "index.html"
        rels.append(rel)
    return rels


def fix_sitemap(sitemap: Path) -> None:
    if not sitemap.exists():
        return
    text = sitemap.read_text(encoding="utf-8")
    new = re.sub(r"<loc>([^<]*/)index\.html</loc>", r"<loc>\1</loc>", text)
    if new != text:
        sitemap.write_text(new, encoding="utf-8")


def head_block(rel: str) -> str:
    if rel.startswith("en/"):
        es_rel, en_rel = rel[3:], rel
    else:
        es_rel, en_rel = rel, "en/" + rel
    lines = [f'<link rel="canonical" href="{page_url(rel)}">']
    if (DOCS / es_rel).exists() and (DOCS / en_rel).exists():
        es_url, en_url = page_url(es_rel), page_url(en_rel)
        lines += [
            f'<link rel="alternate" hreflang="es" href="{es_url}">',
            f'<link rel="alternate" hreflang="en" href="{en_url}">',
            f'<link rel="alternate" hreflang="x-default" href="{es_url}">',
        ]
    return START + "\n" + "\n".join(lines) + "\n" + END + "\n"


def process(rel: str) -> bool:
    path = DOCS / rel
    if not path.exists():
        return False
    html = path.read_text(encoding="utf-8")
    html = BLOCK_RE.sub("", html)
    idx = html.find("</head>")
    if idx < 0:
        return False
    html = html[:idx] + head_block(rel) + html[idx:]
    path.write_text(html, encoding="utf-8")
    return True


def main() -> int:
    # Las <loc> del sitemap inglés ya incluyen el prefijo en/ (su site-url).
    rels = sitemap_pages(DOCS / "sitemap.xml") + sitemap_pages(
        DOCS / "en" / "sitemap.xml"
    )
    done = sum(process(r) for r in dict.fromkeys(rels))
    fix_sitemap(DOCS / "sitemap.xml")
    fix_sitemap(DOCS / "en" / "sitemap.xml")
    print(f"seo_postrender: canonical/hreflang en {done} páginas")
    return 0


if __name__ == "__main__":
    sys.exit(main())
