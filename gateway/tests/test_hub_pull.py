"""
Modèles Hugging Face depuis la console : estimation par quantisation, puis job de téléchargement.

Aucun réseau : `FakeHub` (tests.test_bootstrap_hub) répond à la place de
huggingface.co, sert l'API publique ET les fichiers. Ce qui est tenu ici :

- le calcul « quel quant pour ce budget » : coût KV lu sur l'en-tête GGUF
  distant, contexte max, plus fidèle qui tient, jamais F16/BF16 d'office ;
- la sonde d'en-tête ne suit que des redirections HTTPS publiques et retombe
  sur l'estimation grossière sans erreur ;
- `/admin/hub/*` : refus AVANT tout octet téléchargé (révision changée, budget,
  licence non acceptée, répertoire non inscriptible, mode cluster), puis un job
  qui télécharge sous `<modèles>/hub`, vérifie, et enregistre `enabled: false` ;
- l'annulation conserve le partiel.
"""
from __future__ import annotations

import asyncio
import hashlib
import os
from pathlib import Path

import httpx
import pytest

import admin
import hub_pull
import main
from bootstrap import gguf_meta, hub
from bootstrap import quickstart as qs
from config import settings
from model_registry import ModelRegistry
from tests.test_bootstrap_hub import (
    BASE,
    GGML,
    Q4,
    REVISION,
    FakeHub,
    FakeResponse,
    gguf_bytes,
    mmproj_bytes,
    repo,
    seer,
    sibling,
    tiny_hub,
)

_GIB = 1024 ** 3
_REAL_OUTBOUND_TRANSPORT = hub_pull.outbound_transport
SECRET = "A" * 40
HEADERS = {"Authorization": f"Bearer {SECRET}"}
# Tiny-1B (gguf_bytes) : 24 couches × 2 têtes KV × 64 de dimension × (2 + 2) octets f16.
KV_PER_TOKEN = 24 * 2 * (896 // 14) * 4


def variant(label: str, size: int) -> hub.Variant:
    from bootstrap import catalog as catalog_mod
    name = f"M-{label}.gguf"
    return hub.Variant(label, (catalog_mod.CatalogFile(name=name, role="weights", sha256="0" * 64, size_bytes=size),))


# ── Calcul : mémoire, contexte max, quantisation conseillée ───────────────────

def test_estimate_counts_weights_kv_and_overhead_with_margin():
    sizing = hub.Sizing(kv_bytes_per_token=KV_PER_TOKEN, context_length=32768)
    weights = 4 * _GIB
    expected = (weights + KV_PER_TOKEN * 8192 + _GIB) * 1.2 / _GIB
    assert sizing.estimate_gb(weights, 8192) == pytest.approx(expected, abs=0.1)
    assert sizing.estimate_gb(weights, 8192) >= expected            # arrondi vers le haut
    assert sizing.estimate_gb(weights, 16384) > sizing.estimate_gb(weights, 8192)
    assert sizing.basis == hub.ESTIMATION_HEADER


def test_without_header_the_estimate_is_the_rough_one_and_ignores_context():
    sizing = hub.Sizing()
    assert sizing.basis == hub.ESTIMATION_ROUGH
    assert sizing.estimate_gb(4 * _GIB, 8192) == hub.rough_estimate_gb(4 * _GIB)
    assert sizing.estimate_gb(4 * _GIB, 65536) == hub.rough_estimate_gb(4 * _GIB)
    assert sizing.max_ctx_size(4 * _GIB, 24.0) is None


def test_max_ctx_size_is_the_largest_step_that_fits():
    sizing = hub.Sizing(kv_bytes_per_token=128 * 1024, context_length=None)    # 128 Kio par token
    weights, budget = 4 * _GIB, 12.0
    best = sizing.max_ctx_size(weights, budget)
    assert best and best % hub.CTX_STEP == 0
    assert sizing.estimate_gb(weights, best) <= budget
    assert sizing.estimate_gb(weights, best + hub.CTX_STEP) > budget
    # Borné par le contexte déclaré du modèle…
    assert hub.Sizing(kv_bytes_per_token=1, context_length=4096).max_ctx_size(weights, budget) == 4096
    # …et 0 quand même le plancher ne tient pas.
    assert sizing.max_ctx_size(weights, 5.0) == 0


def test_recommendation_is_the_most_faithful_quant_that_fits():
    sizing = hub.Sizing(kv_bytes_per_token=KV_PER_TOKEN, context_length=32768)
    variants = [
        variant("BF16", 16 * _GIB), variant("Q8_0", 8 * _GIB),
        variant("Q4_K_M", 5 * _GIB), variant("Q2_K", 3 * _GIB),
    ]
    assert hub.recommend_variant(variants, sizing, 40.0, 8192).label == "Q8_0"     # jamais BF16 d'office
    assert hub.recommend_variant(variants, sizing, 9.0, 8192).label == "Q4_K_M"
    assert hub.recommend_variant(variants, sizing, 1.0, 8192) is None
    # Un contexte plus long peut faire basculer vers une quantisation plus petite.
    assert hub.recommend_variant(variants, sizing, 11.0, 8192).label == "Q8_0"
    assert hub.recommend_variant(variants, sizing, 11.0, 32768).label == "Q4_K_M"
    # Un dépôt qui ne publie que des poids non quantisés : ils restent proposables.
    assert hub.recommend_variant([variant("F16", 2 * _GIB)], sizing, 40.0, 8192).label == "F16"
    assert hub.degraded("Q2_K") and hub.degraded("IQ1_S") and not hub.degraded("Q4_K_M")


# ── En-tête GGUF lu à distance ────────────────────────────────────────────────

def test_parse_header_prefix_needs_the_metadata_but_not_the_tensor_table():
    data = gguf_bytes(4096)
    header = gguf_meta.parse_header_prefix(data, 10 * _GIB, "x.gguf")
    assert (header.block_count, header.head_count_kv, header.context_length) == (24, 2, 32768)
    assert header.file_size == 10 * _GIB
    with pytest.raises(gguf_meta.GgufError):
        gguf_meta.parse_header_prefix(data[:60], 10 * _GIB, "x.gguf")    # métadonnées tronquées


def probe(transport) -> gguf_meta.GgufHeader | None:
    source = hub.parse_model_info({
        **{k: v for k, v in GGML.items()},
        "siblings": [{k: v for k, v in s.items() if k != "_body"} for s in GGML["siblings"]],
    })
    target = next(v for v in source.variants if v.label == "Q4_0")
    return asyncio.run(hub.probe_header(source, target, transport=transport))


def test_probe_reads_the_header_of_the_remote_file_without_a_token():
    fake = tiny_hub()
    header = probe(fake)
    assert header is not None and header.block_count == 24
    url, headers = fake.requests[-1]
    assert url.endswith(f"/ggml-org/Tiny-1B-GGUF/resolve/{REVISION}/Tiny-1B-Q4_0.gguf")
    assert headers["Range"].startswith("bytes=0-") and "Authorization" not in headers
    assert all(r.closed for r in fake.responses)


@pytest.mark.parametrize("location", [
    "http://cdn.example/file.gguf",          # pas HTTPS
    "https://127.0.0.1/file.gguf",           # destination locale
    "https://user:pw@cdn.example/f.gguf",    # identifiants dans l'URL
])
def test_probe_refuses_unsafe_redirects_and_falls_back(location):
    fake = tiny_hub()
    url = f"https://huggingface.co/ggml-org/Tiny-1B-GGUF/resolve/{REVISION}/Tiny-1B-Q4_0.gguf"
    fake.overrides[url] = FakeResponse(302, headers={"Location": location})
    assert probe(fake) is None
    assert [u for u in fake.urls() if "127.0.0.1" in u or u.startswith("http://")] == []


def test_probe_falls_back_when_the_connection_drops_mid_read():
    class Dropping(FakeResponse):
        async def chunks(self):
            yield b"GGUF"
            raise ConnectionResetError("coupure")

    fake = tiny_hub()
    url = f"https://huggingface.co/ggml-org/Tiny-1B-GGUF/resolve/{REVISION}/Tiny-1B-Q4_0.gguf"
    fake.overrides[url] = Dropping(200)
    assert probe(fake) is None
    assert fake.overrides[url].closed


def test_probe_returns_none_for_a_file_that_is_not_gguf():
    fake = tiny_hub()
    url = f"https://huggingface.co/ggml-org/Tiny-1B-GGUF/resolve/{REVISION}/Tiny-1B-Q4_0.gguf"
    fake.overrides[url] = FakeResponse(200, b"<html>not a gguf</html>" * 10)
    assert probe(fake) is None


# ── Routes /admin/hub/* ───────────────────────────────────────────────────────

@pytest.fixture
def gateway(tmp_path: Path, monkeypatch):
    """Gateway locale : registre réel dans tmp, Hub simulé, budget fixe."""
    models = tmp_path / "models"
    models.mkdir()
    cfg = tmp_path / "models.yaml"
    cfg.write_text("models: []\n", encoding="utf-8")
    registry = ModelRegistry(config_path=cfg, allowed_model_dirs=[str(models)])

    class _FakeMM:
        def __init__(self) -> None:
            self.registry = registry

    fake = tiny_hub()
    monkeypatch.setattr(settings, "admin_secret", SECRET)
    monkeypatch.setattr(settings, "cluster_mode", "local")
    monkeypatch.setattr(settings, "allowed_model_dirs", [str(models)])
    monkeypatch.setattr(admin, "model_manager", _FakeMM())
    monkeypatch.setattr(admin, "_max_model_capacity_gb", lambda: 12.0)
    monkeypatch.setattr(hub_pull, "outbound_transport", lambda *a, **k: fake)
    hub_pull.sizing_cache.clear()
    hub_pull.hub_pull_runner.reset()

    class _Gateway:
        pass
    g = _Gateway()
    g.hub, g.registry, g.models, g.hub_dir = fake, registry, models, models / hub_pull.HUB_SUBDIR
    yield g
    hub_pull.hub_pull_runner.reset()


def run(scenario):
    """Une seule boucle pour la requête ET le job de fond qu'elle lance."""
    async def wrapper():
        transport = httpx.ASGITransport(app=main.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://gateway", headers=HEADERS) as client:
            return await scenario(client)
    return asyncio.run(wrapper())


async def wait_for(client: httpx.AsyncClient, job_id: str, done=("completed", "failed", "cancelled")) -> dict:
    for _ in range(500):
        job = (await client.get(f"/admin/hub/pulls/{job_id}")).json()
        if job["status"] in done:
            return job
        await asyncio.sleep(0.01)
    raise AssertionError(f"job {job_id} bloqué : {job}")


def test_resolve_estimates_every_quantisation_and_recommends_one(gateway):
    async def scenario(client):
        return await client.post("/admin/hub/resolve", json={"reference": "Qwen/Tiny-1B"})
    response = run(scenario)

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["repo_id"] == "ggml-org/Tiny-1B-GGUF" and body["converted"] is True
    assert body["repo_url"] == "https://huggingface.co/ggml-org/Tiny-1B-GGUF"
    assert body["revision"] == REVISION and body["estimation_basis"] == "gguf_header"
    assert body["kv_bytes_per_token"] == KV_PER_TOKEN and body["context_length"] == 32768
    assert body["ctx_size"] == 8192 and body["budget_gb"] == 12.0
    by_label = {v["label"]: v for v in body["variants"]}
    assert set(by_label) == {"BF16", "Q4_0", "Q8_0"}                 # mmproj écarté
    assert body["recommended"] == "Q8_0"                             # BF16 jamais d'office
    assert by_label["Q8_0"]["fits"] and by_label["Q8_0"]["max_ctx_size"] == 32768
    assert by_label["BF16"]["unquantized"] and not by_label["Q4_0"]["registered"]
    assert body["license"]["acceptance_required"] and body["license"]["permissive"]
    assert body["download_dir"] == str(gateway.hub_dir) and body["download_problem"] is None
    assert body["outbound_proxy"] is None                            # FakeHub : connexion directe
    assert not gateway.hub_dir.exists(), "l'estimation n'écrit rien"


def test_resolve_goes_through_the_service_proxy_and_shows_it(gateway, monkeypatch):
    """`DOWNLOAD_PROXY` du service → transport de la route → affiché par la console ; sinon « direct »."""
    proxies = []

    def model_transport(proxy, *, timeout=None):
        proxies.append(proxy)
        gateway.hub.proxy = proxy
        return gateway.hub
    monkeypatch.setattr(hub_pull, "outbound_transport", _REAL_OUTBOUND_TRANSPORT)
    monkeypatch.setattr(qs, "model_transport", model_transport)
    for name in qs.PROXY_ENV_VARS:
        monkeypatch.delenv(name, raising=False)

    async def scenario(client):
        return await client.post("/admin/hub/resolve", json={"reference": "Qwen/Tiny-1B"})

    monkeypatch.setattr(settings, "download_proxy", "http://proxy.example.test:3128")
    through = run(scenario)
    assert through.status_code == 200, through.text
    assert through.json()["outbound_proxy"] == "http://proxy.example.test:3128"
    assert str(proxies[-1]) == "http://proxy.example.test:3128"

    monkeypatch.setattr(settings, "download_proxy", "")
    direct = run(scenario)
    assert direct.status_code == 200, direct.text
    assert direct.json()["outbound_proxy"] is None and proxies[-1] is None


def test_resolve_lists_third_party_conversions_without_picking_one(gateway):
    gateway.hub.repos["acme/solo"] = repo("acme/solo")
    gateway.hub.search = [{"id": "someone/solo-GGUF", "tags": ["gguf"], "gated": False, "private": False}]

    async def scenario(client):
        return await client.post("/admin/hub/resolve", json={"reference": "acme/solo"})
    response = run(scenario)
    assert response.status_code == 422
    assert response.json()["candidates"] == ["someone/solo-GGUF"]


def test_resolve_and_pull_are_refused_in_cluster_mode(gateway, monkeypatch):
    monkeypatch.setattr(settings, "cluster_mode", "cluster")

    async def scenario(client):
        return (
            await client.post("/admin/hub/resolve", json={"reference": "Qwen/Tiny-1B"}),
            await client.post("/admin/hub/pulls", json={
                "reference": "ggml-org/Tiny-1B-GGUF:Q4_0", "revision": REVISION, "ctx_size": 8192,
            }),
        )
    for response in run(scenario):
        assert response.status_code == 501
    assert gateway.hub.requests == []


def pull_body(**overrides) -> dict:
    body = {
        "reference": "ggml-org/Tiny-1B-GGUF:Q4_0", "revision": REVISION,
        "ctx_size": 8192, "accept_license": True,
    }
    body.update(overrides)
    return body


@pytest.mark.parametrize("overrides, status, words", [
    ({"accept_license": False}, 422, "doit être acceptée"),
    ({"revision": "f" * 40}, 409, "a changé depuis l'estimation"),
    ({"ctx_size": 65536}, 422, "supérieur à celui du modèle"),
    ({"reference": "ggml-org/Tiny-1B-GGUF"}, 422, "Précisez la quantisation"),
    ({"reference": "ggml-org/Tiny-1B-GGUF:Q3_K"}, 422, "n'existe pas"),
])
def test_pull_refusals_happen_before_any_byte_is_written(gateway, overrides, status, words):
    async def scenario(client):
        return await client.post("/admin/hub/pulls", json=pull_body(**overrides))
    response = run(scenario)
    assert response.status_code == status, response.text
    assert words in response.json()["detail"]
    assert not gateway.hub_dir.exists()
    assert hub_pull.hub_pull_runner.list_jobs() == []


def test_pull_is_refused_when_the_estimate_exceeds_the_budget(gateway, monkeypatch):
    monkeypatch.setattr(admin, "_max_model_capacity_gb", lambda: 1.0)

    async def scenario(client):
        return await client.post("/admin/hub/pulls", json=pull_body())
    response = run(scenario)
    assert response.status_code == 422 and "au-delà du budget" in response.json()["detail"]
    assert not gateway.hub_dir.exists()


@pytest.mark.skipif(os.name != "posix" or os.geteuid() == 0, reason="root écrit partout")
def test_pull_is_refused_when_the_service_cannot_write(gateway):
    gateway.models.chmod(0o555)
    try:
        async def scenario(client):
            resolved = await client.post("/admin/hub/resolve", json={"reference": "Qwen/Tiny-1B"})
            pulled = await client.post("/admin/hub/pulls", json=pull_body())
            return resolved, pulled
        resolved, pulled = run(scenario)
    finally:
        gateway.models.chmod(0o755)
    assert "sudo evaruntime update" in resolved.json()["download_problem"]
    assert pulled.status_code == 409 and "ne peut pas écrire" in pulled.json()["detail"]


def test_pull_downloads_verifies_and_registers_the_model_disabled(gateway):
    async def scenario(client):
        started = await client.post("/admin/hub/pulls", json=pull_body())
        assert started.status_code == 202, started.text
        job = await wait_for(client, started.json()["job_id"])
        again = await client.post("/admin/hub/pulls", json=pull_body())
        listed = (await client.get("/admin/hub/pulls")).json()
        return started.json(), job, again, listed
    started, job, again, listed = run(scenario)

    assert started["model_id"] == "tiny-1b-q4_0" and started["phase"] in ("queued", "license", "downloading")
    assert job["status"] == "completed", job
    assert job["phase"] == "done" and job["downloaded_bytes"] == job["total_bytes"] == 4096
    assert job["estimation_basis"] == "gguf_header" and job["vram_gb"] > 0
    weights = gateway.hub_dir / "Tiny-1B-Q4_0.gguf"
    assert weights.is_file() and not list(gateway.hub_dir.glob("*.part"))
    # Licence acceptée au nom de la console, jamais d'une personne.
    acceptance = next(gateway.hub_dir.glob("tiny-1b-q4_0*accept*"))
    assert hub_pull.LICENSE_REFERENCE in acceptance.read_text(encoding="utf-8")

    model = gateway.registry.get("tiny-1b-q4_0")
    assert model is not None and model.enabled is False
    assert Path(model.path) == weights and model.sha256
    assert model.llama_params.ctx_size == 8192
    # Le même modèle une seconde fois : refusé, rien à télécharger.
    assert again.status_code == 409 and "déjà enregistré" in again.json()["detail"]
    assert [j["job_id"] for j in listed] == [job["job_id"]]


@pytest.mark.parametrize("source", ["EVA_HF_TOKEN", "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "token_file"])
def test_pull_never_sends_a_token_even_when_hf_token_is_set(gateway, monkeypatch, tmp_path, source):
    home = tmp_path / "home"
    monkeypatch.setenv("HOME", str(home))
    for name in ("EVA_HF_TOKEN", "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        monkeypatch.delenv(name, raising=False)
    if source == "token_file":
        token_file = home / ".cache" / "huggingface" / "token"
        token_file.parent.mkdir(parents=True)
        token_file.write_text("hf_dummy_secret", encoding="utf-8")
    else:
        monkeypatch.setenv(source, "hf_dummy_secret")

    async def scenario(client):
        started = await client.post("/admin/hub/pulls", json=pull_body())
        assert started.status_code == 202, started.text
        return await wait_for(client, started.json()["job_id"])
    job = run(scenario)

    assert job["status"] == "completed", job
    weights = gateway.hub_dir / "Tiny-1B-Q4_0.gguf"
    assert hashlib.sha256(weights.read_bytes()).hexdigest() == Q4["lfs"]["sha256"]
    assert gateway.hub.requests, "contrôle positif : le téléchargement a bien émis de requêtes"
    assert all("authorization" not in {k.lower() for k in headers} for _, headers in gateway.hub.requests)


def test_pull_as_draft_keeps_the_file_out_of_the_registry(gateway):
    async def scenario(client):
        started = await client.post("/admin/hub/pulls", json=pull_body(purpose="draft", ctx_size=4096))
        assert started.status_code == 202, started.text
        return started.json(), await wait_for(client, started.json()["job_id"])
    started, job = run(scenario)

    assert started["purpose"] == "draft" and started["artifact_path"] is None
    assert job["status"] == "completed", job
    weights = gateway.hub_dir / "Tiny-1B-Q4_0.gguf"
    assert job["artifact_path"] == str(weights) and weights.is_file()
    # Un draft n'est pas un modèle servable : rien n'entre au registre.
    assert gateway.registry.get("tiny-1b-q4_0") is None


def test_only_one_pull_at_a_time_and_cancel_keeps_the_partial(gateway, monkeypatch):
    big = sibling("Tiny-1B-Q6_K.gguf", gguf_bytes(512 * 1024))
    gateway.hub.repos["ggml-org/tiny-1b-gguf"] = {
        **GGML, "siblings": [*GGML["siblings"], big],
    }

    class SlowHub(FakeHub):
        """Sert les poids par petits blocs, lentement : le temps d'annuler."""

        def _answer(self, url):
            response = super()._answer(url)
            if url.endswith("Tiny-1B-Q6_K.gguf") and "Range" not in self.requests[-1][1]:
                body = response._body

                class Slow(FakeResponse):
                    async def chunks(self):
                        for index in range(0, len(body), 8192):
                            await asyncio.sleep(0.005)
                            yield body[index:index + 8192]
                return Slow(200, body)
            return response

    slow = SlowHub(BASE, gateway.hub.repos["ggml-org/tiny-1b-gguf"])
    monkeypatch.setattr(hub_pull, "outbound_transport", lambda *a, **k: slow)

    async def scenario(client):
        started = await client.post("/admin/hub/pulls", json=pull_body(reference="ggml-org/Tiny-1B-GGUF:Q6_K"))
        assert started.status_code == 202, started.text
        job_id = started.json()["job_id"]
        for _ in range(500):
            job = (await client.get(f"/admin/hub/pulls/{job_id}")).json()
            if job["downloaded_bytes"] > 0:
                break
            await asyncio.sleep(0.01)
        busy = await client.post("/admin/hub/pulls", json=pull_body())
        cancelled = await client.delete(f"/admin/hub/pulls/{job_id}")
        final = await wait_for(client, job_id)
        return busy, cancelled.json(), final
    busy, cancelled, final = run(scenario)

    assert busy.status_code == 409 and "déjà en cours" in busy.json()["detail"]
    assert cancelled["cancel_requested"] is True
    assert final["status"] == "cancelled" and "partiel est conservé" in final["error"]
    assert list(gateway.hub_dir.glob("Tiny-1B-Q6_K.gguf.part"))
    assert not (gateway.hub_dir / "Tiny-1B-Q6_K.gguf").exists()
    assert gateway.registry.get("tiny-1b-q6_k") is None


def test_unknown_job_is_a_404(gateway):
    async def scenario(client):
        return await client.get("/admin/hub/pulls/pull-nope"), await client.delete("/admin/hub/pulls/pull-nope")
    for response in run(scenario):
        assert response.status_code == 404


def test_hub_routes_require_the_admin_secret(gateway):
    async def scenario(client):
        return await client.post(
            "/admin/hub/resolve", json={"reference": "Qwen/Tiny-1B"}, headers={"Authorization": "Bearer nope"},
        )
    assert run(scenario).status_code in (401, 403)
    assert gateway.hub.requests == []


# ── Vision : projecteur multimodal proposé, vérifié, téléchargé ──────────────

# F16 produit 2 048 dimensions pour un modèle texte de 896 : refusé. BF16 convient.
SEER_F16_BAD = sibling("mmproj-F16.gguf", mmproj_bytes(2048, projection_dim=2048))
SEER_BF16 = sibling("mmproj-BF16.gguf", mmproj_bytes(2048))


def with_seer(gateway) -> None:
    gateway.hub.repos["acme/seer-4b-gguf"] = seer(SEER_F16_BAD, SEER_BF16)
    gateway.hub.repos["acme/plain-gguf"] = repo("acme/Plain-GGUF", [sibling("Plain-Q4_K_M.gguf", gguf_bytes(4096))])


def test_resolve_offers_vision_with_projectors_checked_on_their_remote_header(gateway):
    with_seer(gateway)

    async def scenario(client):
        return (
            await client.post("/admin/hub/resolve", json={"reference": "acme/Seer-4B-GGUF"}),
            await client.post("/admin/hub/resolve", json={"reference": "Qwen/Tiny-1B"}),
            await client.post("/admin/hub/resolve", json={"reference": "acme/Plain-GGUF"}),
        )
    seer_answer, tiny_answer, plain_answer = run(scenario)

    vision = seer_answer.json()["vision"]
    assert vision["available"] and vision["default_enabled"] and vision["task"] == "image-text-to-text"
    by_label = {p["label"]: p for p in vision["projectors"]}
    assert by_label["F16"]["compat"] == "incompatible" and "2048" in by_label["F16"]["detail"]
    assert by_label["BF16"]["compat"] == "compatible" and by_label["BF16"]["size_bytes"] == 2048
    assert vision["recommended"] == "BF16", "un projecteur incompatible n'est jamais conseillé"
    assert by_label["BF16"]["file_name"] == "mmproj-BF16.gguf"
    # Tiny publie un « mmproj » qui n'est pas un projecteur : rien à proposer.
    tiny = tiny_answer.json()["vision"]
    assert not tiny["available"] and tiny["projectors"][0]["compat"] == "incompatible"
    plain = plain_answer.json()["vision"]
    assert plain == {"available": False, "default_enabled": False, "recommended": None,
                     "task": "text-generation", "projectors": []}
    assert not gateway.hub_dir.exists(), "l'estimation n'écrit rien"


def test_pull_with_vision_downloads_the_projector_and_registers_vision(gateway):
    with_seer(gateway)

    async def scenario(client):
        started = await client.post("/admin/hub/pulls", json=pull_body(
            reference="acme/Seer-4B-GGUF:Q4_K_M", vision=True,
        ))
        assert started.status_code == 202, started.text
        return started.json(), await wait_for(client, started.json()["job_id"])
    started, job = run(scenario)

    assert started["vision"] is True and started["projector"] == "BF16"
    assert job["status"] == "completed", job
    assert job["total_bytes"] == SEER_BF16["size"] + len(seer()["siblings"][1]["_body"])
    projector = gateway.hub_dir / "acme-seer-4b-gguf-mmproj-BF16.gguf"
    assert projector.read_bytes() == SEER_BF16["_body"]
    assert not (gateway.hub_dir / "acme-seer-4b-gguf-mmproj-F16.gguf").exists()
    model = gateway.registry.get("seer-4b-q4_k_m")
    assert model is not None and model.enabled is False
    assert "vision" in model.capabilities
    assert Path(model.mmproj_path) == projector and model.mmproj_sha256 == SEER_BF16["lfs"]["sha256"]


def test_pull_without_vision_keeps_a_vision_repo_text_only(gateway):
    with_seer(gateway)

    async def scenario(client):
        started = await client.post("/admin/hub/pulls", json=pull_body(reference="acme/Seer-4B-GGUF:Q4_K_M"))
        assert started.status_code == 202, started.text
        return await wait_for(client, started.json()["job_id"])
    job = run(scenario)

    assert job["status"] == "completed" and job["vision"] is False and job["projector"] is None
    model = gateway.registry.get("seer-4b-q4_k_m")
    assert "vision" not in model.capabilities and model.mmproj_path is None
    assert not list(gateway.hub_dir.glob("*mmproj*"))


@pytest.mark.parametrize("overrides, words", [
    ({"reference": "acme/Seer-4B-GGUF:Q4_K_M", "vision": True, "projector": "F16"}, "refusé"),
    ({"reference": "acme/Seer-4B-GGUF:Q4_K_M", "vision": True, "projector": "Q2_K"}, "absent"),
    ({"reference": "acme/Seer-4B-GGUF:Q4_K_M", "projector": "BF16"}, "n'a de sens"),
    ({"reference": "acme/Seer-4B-GGUF:Q4_K_M", "vision": True, "purpose": "draft"}, "texte seul"),
    ({"reference": "acme/Plain-GGUF:Q4_K_M", "vision": True}, "aucun projecteur"),
    ({"vision": True}, "refusé"),                     # Tiny : son « mmproj » n'est pas un projecteur
])
def test_vision_refusals_happen_before_any_byte_is_written(gateway, overrides, words):
    with_seer(gateway)

    async def scenario(client):
        return await client.post("/admin/hub/pulls", json=pull_body(**overrides))
    response = run(scenario)
    assert response.status_code == 422, response.text
    assert words in response.json()["detail"]
    assert not gateway.hub_dir.exists()
    assert hub_pull.hub_pull_runner.list_jobs() == []


def test_the_projector_counts_in_the_budget(gateway, monkeypatch):
    """Le projecteur est chargé en mémoire GPU avec les poids : un budget juste pour le texte ne suffit plus."""
    gateway.hub.repos["acme/seer-4b-gguf"] = seer(sibling("mmproj-BF16.gguf", mmproj_bytes(2048), size=2 * _GIB))
    text_only = hub.Sizing(kv_bytes_per_token=KV_PER_TOKEN).estimate_gb(4096 + len("acme/Seer-4B-GGUF"), 8192)
    monkeypatch.setattr(admin, "_max_model_capacity_gb", lambda: text_only)

    async def scenario(client):
        return await client.post("/admin/hub/pulls", json=pull_body(
            reference="acme/Seer-4B-GGUF:Q4_K_M", vision=True, ctx_size=8192,
        ))
    response = run(scenario)
    assert response.status_code == 422 and "retirez la vision" in response.json()["detail"]
