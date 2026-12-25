"""Routes du conseiller : rapport d'un modèle, recherche de drafts sur Hugging Face."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import admin
import advisor_api
import load_report
import main
from config import settings
from model_registry import ModelRegistry
from tests.gguf_factory import Spec, vocab

_SECRET = "A" * 40
_HEADERS = {"Authorization": f"Bearer {_SECRET}"}
_MIB = 1024 * 1024


class _FakeManager:
    def __init__(self, registry: ModelRegistry) -> None:
        self.registry = registry

    def status(self) -> dict:
        return {"vram_budget": {"total_gb": 24.0, "budget_net_gb": 20.0, "gpu_measurement": None},
                "models": []}


@pytest.fixture
def setup(tmp_path: Path, monkeypatch):
    allowed = tmp_path / "models"
    target = Spec(name="Qwen3 8B", tokens=vocab(400), pad_to=64 * _MIB).write(allowed, "qwen3-8b.gguf")
    draft = Spec(name="Qwen3 0.6B", tokens=vocab(400), pad_to=4 * _MIB).write(allowed, "qwen3-0.6b.gguf")
    cfg = tmp_path / "models.yaml"
    cfg.write_text(
        "models:\n"
        "  - id: \"qwen3-8b\"\n"
        f"    path: \"{target}\"\n"
        "    vram_gb: 6.0\n"
        "    enabled: true\n"
        "    capabilities:\n"
        "      - text_generation\n"
        "    llama_params:\n"
        "      ctx_size: 32768\n"
        "      parallel: 4\n",
        encoding="utf-8",
    )
    registry = ModelRegistry(config_path=cfg, allowed_model_dirs=[str(allowed)])
    manager = _FakeManager(registry)
    monkeypatch.setattr(settings, "admin_secret", _SECRET)
    monkeypatch.setattr(settings, "cluster_mode", "local")
    monkeypatch.setattr(settings, "allowed_model_dirs", [str(allowed)])
    monkeypatch.setattr(admin, "model_manager", manager)
    monkeypatch.setattr(advisor_api, "model_manager", manager)

    async def no_live() -> dict:
        return {}

    async def traffic(model: str, period_hours: int = 168, limit: int = 20_000) -> list[dict]:
        assert model == "qwen3-8b"
        return [{"timestamp": f"2026-12-10 10:00:{i % 60:02d}", "duration_ms": 4000,
                 "prompt_tokens": 9000, "completion_tokens": 400, "status_code": 200}
                for i in range(60)]

    monkeypatch.setattr(advisor_api, "_collect_llama_metrics_local", no_live)
    monkeypatch.setattr(advisor_api.db, "get_model_traffic_samples", traffic)
    load_report.forget("qwen3-8b")
    return {"client": TestClient(main.app), "target": target, "draft": draft}


def test_rapport_complet(setup) -> None:
    resp = setup["client"].get("/admin/models/qwen3-8b/advice", headers=_HEADERS)
    assert resp.status_code == 200, resp.text
    body = resp.json()
    ids = {f["id"] for f in body["findings"]}
    assert "context.per_slot_split" in ids
    assert "acceleration.local_draft" in ids
    assert body["usage"]["significant"] is True
    assert body["config"]["per_request_ctx"] == 8192
    assert [d["label"] for d in body["drafts"]["local"]] == ["qwen3-0.6b.gguf"]
    assert body["drafts"]["local"][0]["spec_type"] == "draft"
    assert body["memory"]["fits"] is True
    # Le plafond du cache de prompt (défaut de llama-server) traverse le schéma
    # de réponse : la console l'affiche hors empreinte.
    assert body["memory"]["prompt_cache_mib"] == 8192
    assert body["memory"]["prompt_cache_configured"] is False
    assert body["summary"]["warning"] >= 1


def test_mesure_du_chargement_reprise(setup) -> None:
    client = setup["client"]
    measured = {
        "target": {"weights_device_mib": 900.0, "weights_host_mib": 0.0, "compute_device_mib": 300.0,
                   "compute_host_mib": 10.0, "kv_bytes_per_token": 73728.0, "kv_caches": [],
                   "n_ctx": 32768},
        "draft": None, "device_total_mib": 3500.0, "host_total_mib": 10.0,
    }
    params = admin.model_manager.registry.get("qwen3-8b").llama_params
    load_report.remember("qwen3-8b", measured, llama_params=asdict(params), speculative=None,
                         measured_at="2026-12-11T08:00:00+00:00")
    body = client.get("/admin/models/qwen3-8b/advice", headers=_HEADERS).json()
    sources = {c["key"]: c["source"] for c in body["memory"]["components"]}
    assert sources == {"weights": "measured", "kv": "measured", "compute": "measured"}
    assert "measurement.none" not in {f["id"] for f in body["findings"]}
    load_report.forget("qwen3-8b")


def test_modele_inconnu_et_cluster(setup, monkeypatch) -> None:
    client = setup["client"]
    assert client.get("/admin/models/absent/advice", headers=_HEADERS).status_code == 404
    monkeypatch.setattr(settings, "cluster_mode", "cluster")
    assert client.get("/admin/models/qwen3-8b/advice", headers=_HEADERS).status_code == 501


def test_routes_reservees_a_l_admin(setup) -> None:
    client = setup["client"]
    assert client.get("/admin/models/qwen3-8b/advice").status_code in (401, 403)
    assert client.post("/admin/models/qwen3-8b/drafts/search", json={}).status_code in (401, 403)
    # Contrôle positif : avec le secret, la route répond.
    assert client.get("/admin/models/qwen3-8b/advice", headers=_HEADERS).status_code == 200


@dataclass
class _Variant:
    label: str
    total_bytes: int


@dataclass
class _Source:
    repo_id: str
    revision: str
    variants: tuple
    license_name: str | None = "apache-2.0"
    license_raw: str | None = None


@dataclass
class _Resolution:
    source: _Source


def test_recherche_hub_verifiee(setup, monkeypatch, tmp_path: Path) -> None:
    same = Spec(tokens=vocab(400)).header(tmp_path, "same.gguf")
    other = Spec(tokens=vocab(400, prefix="z")).header(tmp_path, "other.gguf")
    seen: list[str] = []

    async def resolve(reference, catalog, *, transport=None):
        seen.append(reference.repo_id)
        if reference.repo_id == "org/absent":
            raise advisor_api.hub.NotFound("dépôt introuvable")
        return _Resolution(_Source(reference.repo_id + "-GGUF", "b" * 40, (_Variant("Q8_0", 3 * _MIB),)))

    async def probe(source, variant, *, transport=None, parse=None):
        return same if source.repo_id == "Qwen/Qwen3-0.6B-GGUF" else other

    searches: list[tuple[str, str]] = []

    async def search(author, stem, *, transport=None):
        searches.append((author, stem))
        return [{"id": "ggml-org/Synthetic-1B-GGUF", "tags": ["gguf"]}]

    monkeypatch.setattr(advisor_api.hub, "resolve", resolve)
    monkeypatch.setattr(advisor_api.hub, "probe_header", probe)
    monkeypatch.setattr(advisor_api.discovery, "hub_search", search)
    monkeypatch.setattr(advisor_api, "_hub_transport", lambda **_: None)

    resp = setup["client"].post(
        "/admin/models/qwen3-8b/drafts/search", json={"reference": "org/absent"}, headers=_HEADERS,
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert seen[0] == "org/absent" and "Qwen/Qwen3-0.6B" in seen
    assert body["problems"] == ["org/absent : dépôt introuvable"]
    first = body["candidates"][0]
    assert (first["repo_id"], first["compat"]["status"], first["reference"]) == (
        "Qwen/Qwen3-0.6B-GGUF", "compatible", "Qwen/Qwen3-0.6B-GGUF:Q8_0",
    )
    assert any(c["compat"]["status"] == "incompatible" for c in body["candidates"])
    assert first["provenance"] == "curated"
    # Découverte : l'en-tête ne nomme pas d'éditeur, seul ggml-org est interrogé.
    assert searches == [("ggml-org", "Synthetic")] and body["searched"] == ["ggml-org · Synthetic"]
    assert "ggml-org/Synthetic-1B-GGUF" in seen
    discovered = [c for c in body["candidates"] if c["provenance"] == "discovered"]
    assert [c["repo_id"] for c in discovered] == ["ggml-org/Synthetic-1B-GGUF-GGUF"]
    assert body["explanation"] is None and body["alternatives"] == []


def test_recherche_sans_resultat_explique_et_propose(setup, monkeypatch) -> None:
    async def resolve(reference, catalog, *, transport=None):
        raise advisor_api.hub.NotFound("dépôt introuvable")

    async def never(*_, **__):  # pragma: no cover
        raise AssertionError

    async def search(author, stem, *, transport=None):
        return []

    monkeypatch.setattr(advisor_api.hub, "resolve", resolve)
    monkeypatch.setattr(advisor_api.hub, "probe_header", never)
    monkeypatch.setattr(advisor_api.discovery, "hub_search", search)
    monkeypatch.setattr(advisor_api, "_hub_transport", lambda **_: None)

    resp = setup["client"].post("/admin/models/qwen3-8b/drafts/search", json={}, headers=_HEADERS)
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["candidates"] == []
    assert body["explanation"].startswith("aucun candidat n'a pu être vérifié")
    ids = [a["id"] for a in body["alternatives"]]
    assert "acceleration.ngram_mod" in ids
    ngram = next(a for a in body["alternatives"] if a["id"] == "acceleration.ngram_mod")
    assert ngram["patch"]["speculative"]["type"] == "ngram-mod"


def test_rapport_expose_la_forme_des_requetes_et_verifie_un_changement(setup, monkeypatch) -> None:
    """Bout en bout : lignes chronométrées → profil, et avant/après le dernier changement."""
    def row(day: str, i: int, predicted_ms: int) -> dict:
        return {"timestamp": f"{day} 10:{i // 60:02d}:{i % 60:02d}", "duration_ms": 3000,
                "prompt_tokens": 1000, "completion_tokens": 100, "status_code": 200,
                "cached_tokens": 900, "prompt_ms": 100, "predicted_ms": predicted_ms, "ttft_ms": 120}

    async def traffic(model: str, period_hours: int = 168, limit: int = 20_000) -> list[dict]:
        return ([row("2026-12-08", i, 1000) for i in range(40)]
                + [row("2026-12-10", i, 2000) for i in range(40)])

    async def events(model_id: str) -> dict:
        return {"window_hours": 24, "counts": {}, "last_crash": None, "last_load_failure": None,
                "unacked_incidents": 0,
                "config_changes": [{"created_at": "2026-12-09T08:00:00+00:00",
                                    "changed_keys": ["llama_params"]}]}

    monkeypatch.setattr(advisor_api.db, "get_model_traffic_samples", traffic)
    monkeypatch.setattr(advisor_api.events_api, "advisor_summary", events)
    body = setup["client"].get("/admin/models/qwen3-8b/advice", headers=_HEADERS).json()

    usage = body["usage"]
    assert usage["timed_requests"] == 80
    assert usage["cache_hit_ratio"] == 0.9
    assert usage["p95_wait_ms"] == 1900   # 3000 - 100 - 1000 pour la moitié la plus lente
    assert usage["concurrency_from_timings"] is True
    finding = {f["id"]: f for f in body["findings"]}["measurement.config_change"]
    assert finding["severity"] == "warning" and finding["patch"] is None
    assert finding["evidence"]["before"]["decode_tps"] > finding["evidence"]["after"]["decode_tps"]
