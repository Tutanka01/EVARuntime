"""
La console d'administration doit fonctionner sans sortie Internet (SEC-001),
avec une CSP stricte (sans 'unsafe-inline') et une protection anti-path-traversal.
"""
from __future__ import annotations

import re
from pathlib import Path

from fastapi.testclient import TestClient

import main

REPO_ROOT = Path(__file__).resolve().parents[2]
ADMIN_DIST = Path(__file__).resolve().parents[1] / "static" / "admin"
FRONTEND_SRC = REPO_ROOT / "frontend" / "src"

# Constantes statiques non réseau présentes dans React/DOM (espaces de noms XML
# W3C pour createElementNS et chaîne d'aide d'erreur de production React — jamais
# chargées par le navigateur).
_ALLOWED_STATIC_URIS = (
    "http://www.w3.org/2000/svg",
    "http://www.w3.org/1998/Math/MathML",
    "http://www.w3.org/1999/xlink",
    "http://www.w3.org/XML/1998/namespace",
    "https://react.dev/errors/",
)

_URL_RE = re.compile(r"(?:https?://|//cdn\.)[^\s\"'`<>\\)]+", re.IGNORECASE)


def _find_forbidden_urls(text: str) -> list[str]:
    found: list[str] = []
    for match in _URL_RE.findall(text):
        if any(match.startswith(allowed) for allowed in _ALLOWED_STATIC_URIS):
            continue
        found.append(match)
    return found


def test_dashboard_is_self_contained_and_has_a_strict_csp():
    client = TestClient(main.app)
    response = client.get("/admin/dashboard")

    assert response.status_code == 200
    assert "/admin/ui/assets/" in response.text
    assert "cdn.jsdelivr.net" not in response.text
    assert "fonts.googleapis.com" not in response.text
    assert "fonts.gstatic.com" not in response.text
    # Aucun script inline ni attribut style inline dans le HTML servi
    assert not re.search(r"<script(?![^>]*\bsrc=)[^>]*>", response.text, re.IGNORECASE)
    assert 'style="' not in response.text

    csp = response.headers["content-security-policy"]
    assert "default-src 'none'" in csp
    assert "connect-src 'self'" in csp
    assert "frame-ancestors 'none'" in csp
    assert "script-src 'self'" in csp
    assert "style-src 'self'" in csp
    assert "'unsafe-inline'" not in csp
    assert "'unsafe-eval'" not in csp
    assert "https:" not in csp
    assert response.headers["x-content-type-options"] == "nosniff"
    assert response.headers["x-frame-options"] == "DENY"
    assert response.headers["referrer-policy"] == "no-referrer"


def test_dashboard_compiled_assets_are_served_and_traversal_blocked():
    client = TestClient(main.app)
    html = client.get("/admin/dashboard").text

    refs = re.findall(r'(?:src|href)="(/admin/ui/[^"]+)"', html)
    # Contrôle positif : le HTML référence bien des bundles JS et CSS
    assert any(r.endswith(".js") for r in refs), f"aucun JS référencé dans {refs!r}"
    assert any(r.endswith(".css") for r in refs), f"aucun CSS référencé dans {refs!r}"

    for ref in refs:
        resp = client.get(ref)
        assert resp.status_code == 200, f"asset introuvable : {ref}"
        assert resp.headers["x-content-type-options"] == "nosniff"
        if "/assets/" in ref:
            assert "immutable" in resp.headers["cache-control"]

    # Traversée de répertoire strictement refusée
    for bad in (
        "/admin/ui/../main.py",
        "/admin/ui/%2e%2e/main.py",
        "/admin/ui/assets/../../main.py",
        "/admin/ui/nonexistent.js",
    ):
        assert client.get(bad).status_code == 404


def test_dashboard_bundle_and_sources_contain_no_remote_resource_reference():
    # Contrôle positif prouvant que le scanner détecte réellement une URL externe
    assert _find_forbidden_urls('fetch("https://cdn.example.com/app.js")') == [
        "https://cdn.example.com/app.js"
    ]

    # 1. HTML + CSS + JS compilés dans gateway/static/admin/
    dist_files = [p for p in ADMIN_DIST.rglob("*") if p.is_file()]
    assert dist_files, "bundle gateway/static/admin/ introuvable"
    for fpath in dist_files:
        text = fpath.read_text(encoding="utf-8", errors="ignore")
        bad = _find_forbidden_urls(text)
        assert not bad, f"URL distante trouvée dans {fpath.name} : {bad}"

    # 2. Code source frontend/src/ : zéro URL distante, zéro style inline JSX, zéro dangerouslySetInnerHTML
    src_files = [p for p in FRONTEND_SRC.rglob("*") if p.is_file() and p.suffix in {".ts", ".tsx", ".css"}]
    assert src_files, "sources frontend/src/ introuvables"
    for fpath in src_files:
        text = fpath.read_text(encoding="utf-8")
        bad = _find_forbidden_urls(text)
        assert not bad, f"URL distante trouvée dans {fpath} : {bad}"
        assert "dangerouslySetInnerHTML" not in text, f"dangerouslySetInnerHTML interdit dans {fpath}"
        assert "style={" not in text, f"style inline JSX interdit (CSP style-src 'self') dans {fpath}"
