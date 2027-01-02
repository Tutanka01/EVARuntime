"""
Page de discussion `/chat/` et route `GET /v1/me`.

La page affiche la réponse d'un modèle, donc du contenu non fiable, dans un
onglet qui détient une clé API : la CSP et l'absence d'injection HTML sont des
garanties de sécurité, pas des détails d'affichage.
"""
from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

import database as db
import main
import rate_limiter
from proxy import _model_object

CHAT = Path(main.__file__).parent / "static" / "chat"
HTML_SINKS = re.compile(r"innerHTML|outerHTML|insertAdjacentHTML|document\.write|\beval\(|new Function")
REMOTE = re.compile(r"""(?:src|href)=["']https?:|url\(["']?https?:|(?:fetch|import)\(?\s*["']https?:""")


def test_page_is_served_with_strict_csp_and_revalidation(client):
    response = client.get("/chat/")

    assert response.status_code == 200
    csp = response.headers["content-security-policy"]
    assert "script-src 'self'" in csp and "connect-src 'self'" in csp
    assert "unsafe" not in csp
    assert response.headers["cache-control"] == "no-cache"
    assert not re.search(r"<script(?![^>]*\bsrc=)|\bstyle=|\bon\w+=", response.text)

    refs = re.findall(r'(?:src|href)="([^"#]+)"', response.text)
    assert {"chat.css", "chat.js"} <= set(refs)
    for ref in refs:
        asset = client.get(f"/chat/{ref}")
        assert asset.status_code == 200, ref
        assert asset.headers["content-security-policy"] == csp
    etag = client.get("/chat/chat.js").headers["etag"]
    assert client.get("/chat/chat.js", headers={"If-None-Match": etag}).status_code == 304


@pytest.mark.parametrize("path", ["/chat/../main.py", "/chat/%2e%2e/main.py", "/chat/%2e%2e/admin/index.html"])
def test_page_does_not_serve_other_files(client, path):
    assert client.get(path).status_code == 404


def test_page_sources_have_no_html_sink_nor_remote_resource():
    # Contrôle positif : les motifs voient bien ce qu'ils interdisent.
    assert HTML_SINKS.search("node.innerHTML = text")
    assert REMOTE.search('fetch("https://cdn.example.com/a.js")')

    sources = [p for p in CHAT.iterdir() if p.suffix in {".js", ".css", ".html"}]
    assert len(sources) >= 4
    for source in sources:
        text = source.read_text(encoding="utf-8")
        assert not HTML_SINKS.search(text), source.name
        assert not REMOTE.search(text), source.name


@pytest.mark.skipif(shutil.which("node") is None, reason="node absent")
@pytest.mark.parametrize("script", ["chat_markdown.test.mjs", "chat_stats.test.mjs"])
def test_page_modules(script):
    result = subprocess.run(
        ["node", "--test", str(Path(__file__).parent / script)],
        capture_output=True, text=True, timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_me_requires_a_key(client):
    assert client.get("/v1/me").status_code == 401


@pytest.mark.anyio
async def test_me_returns_only_the_callers_account(temp_db):
    db.reset_quota_cache()
    await db.init_db()
    me = await db.create_user("camille", email="c@example.com", monthly_token_limit=1000)
    raw, key = await db.create_api_key(me["id"])
    other = await db.create_user("autre")
    _, other_key = await db.create_api_key(other["id"])
    await db.log_usage(me["id"], key["id"], "m", 100, 20, 1, 200, "r0")
    await db.log_usage(other["id"], other_key["id"], "m", 999, 0, 1, 200, "r1")
    rate_limiter._add_in_flight(me["id"], 5)

    try:
        response = TestClient(main.app).get("/v1/me", headers={"Authorization": f"Bearer {raw}"})
    finally:
        rate_limiter.reset_in_flight_quotas()
        db.reset_quota_cache()

    # Égalité stricte : ni e-mail, ni clé, ni identifiant interne.
    assert response.json() == {
        "object": "account",
        "username": "camille",
        "rpm_limit": me["rpm_limit"],
        "monthly_token_limit": 1000,
        "used_30d": 125,
    }


def test_model_object_exposes_capabilities():
    """La page s'en sert pour ne pas proposer un modèle d'embeddings."""
    model = SimpleNamespace(id="m", description="", capabilities=["embeddings"])
    assert _model_object(model)["capabilities"] == ["embeddings"]
