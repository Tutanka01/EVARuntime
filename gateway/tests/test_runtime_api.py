"""/admin/runtime* : état du runtime, dernière release, demandes déposées pour l'unité root."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

import main
import runtime_api
from bootstrap import runtime_channel as channel
from bootstrap import runtime_pins as rp
from bootstrap import runtime_update as ru
from config import settings
from tests.test_quickstart import place_release

_SECRET = "R" * 40
_HEADERS = {"Authorization": f"Bearer {_SECRET}"}


@pytest.fixture
def api(monkeypatch, tmp_path):
    root = tmp_path / "llama.cpp"
    place_release(root, "b13000-cuda-13.5", b"#!/bin/sh\n", current=False)
    place_release(root, f"{rp.RELEASE_TAG}-cuda-13.5", b"#!/bin/sh\n")
    (root / "previous").symlink_to("releases/b13000-cuda-13.5")
    data = tmp_path / "data"
    data.mkdir()

    async def probe(_binary):
        return SimpleNamespace(build=rp.RELEASE_BUILD)

    monkeypatch.setattr(settings, "admin_secret", _SECRET)
    monkeypatch.setattr(settings, "cluster_mode", "local")
    monkeypatch.setattr(settings, "llama_server_bin", root / "current" / "llama-server")
    monkeypatch.setattr(settings, "db_path", data / "gateway.db")
    monkeypatch.setattr(runtime_api, "probe_llama_version", probe)
    monkeypatch.setattr(runtime_api, "_latest_cache", None)
    monkeypatch.setattr(runtime_api, "_probe_cache", None)
    return SimpleNamespace(client=TestClient(main.app), root=root, channel=data / "runtime-update")


def test_routes_require_admin(api):
    for method, path in (("get", "/admin/runtime"), ("get", "/admin/runtime/latest"),
                         ("post", "/admin/runtime/actions")):
        assert getattr(api.client, method)(path).status_code in (401, 403), path


def test_status_without_console_unit(api):
    response = api.client.get("/admin/runtime", headers=_HEADERS)
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["current"] == {
        "name": f"{rp.RELEASE_TAG}-cuda-13.5", "tag": rp.RELEASE_TAG, "build": rp.RELEASE_BUILD,
        "backend": "cuda-13.5", "local": False,
    }
    assert body["previous"]["name"] == "b13000-cuda-13.5"
    assert body["console_updates"] is False and body["pending"] is False and body["job"] is None
    assert body["llama_build"] == rp.RELEASE_BUILD and body["pinned_tag"] == rp.RELEASE_TAG
    assert body["command"] == "sudo evaruntime runtime update"
    # Aucun chemin d'hôte dans la réponse.
    assert str(api.root) not in response.text


def test_action_is_refused_without_the_unit_then_queued_once(api):
    refused = api.client.post("/admin/runtime/actions", headers=_HEADERS, json={"action": "update"})
    assert refused.status_code == 409 and "evaruntime runtime update" in refused.json()["detail"]

    api.channel.mkdir()
    accepted = api.client.post("/admin/runtime/actions", headers=_HEADERS, json={"action": "update"})
    assert accepted.status_code == 202, accepted.text
    assert accepted.json()["action"] == "update"
    assert json.loads((api.channel / channel.REQUEST_FILE).read_text())["action"] == "update"

    again = api.client.post("/admin/runtime/actions", headers=_HEADERS, json={"action": "rollback"})
    assert again.status_code == 409

    body = api.client.get("/admin/runtime", headers=_HEADERS).json()
    assert body["console_updates"] is True and body["pending"] is True


def test_action_body_is_strict(api):
    api.channel.mkdir()
    for payload in ({"action": "install"}, {"action": "update", "version": "b1"}, {}):
        response = api.client.post("/admin/runtime/actions", headers=_HEADERS, json=payload)
        assert response.status_code == 422, payload
    assert not (api.channel / channel.REQUEST_FILE).exists()


def test_status_reports_the_job_published_by_the_unit(api):
    api.channel.mkdir()
    channel.publish_status(api.channel, action="update", state="failed", started_at="t0",
                           steps=["✓ a", "✗ Bascule — non"], message="non", finished_at="t1")
    job = api.client.get("/admin/runtime", headers=_HEADERS).json()["job"]
    assert job == {"action": "update", "state": "failed", "started_at": "t0", "finished_at": "t1",
                   "message": "non", "steps": ["✓ a", "✗ Bascule — non"]}
    (api.channel / channel.STATUS_FILE).write_text('{"action": "x", "state": "running"}', encoding="utf-8")
    assert api.client.get("/admin/runtime", headers=_HEADERS).json()["job"] is None


def test_latest_is_cached_and_compared(api, monkeypatch):
    calls = []

    async def latest_releases(transport, *, limit=5):
        calls.append(limit)
        release = rp.Release(f"b{rp.RELEASE_BUILD + 5}", rp.RELEASE_BUILD + 5, "")
        return [ru.LatestRelease(release, "2026-12-19T08:00:00Z", rp.PINS[:1])]
    monkeypatch.setattr(ru, "latest_releases", latest_releases)
    for _ in range(2):
        response = api.client.get("/admin/runtime/latest", headers=_HEADERS)
        assert response.status_code == 200, response.text
    body = response.json()
    assert body["tag"] == f"b{rp.RELEASE_BUILD + 5}" and body["newer"] is True
    assert body["backends"] == [f"{rp.PINS[0].backend}/{rp.PINS[0].arch}"]
    assert calls == [5]


def test_latest_failure_is_a_502(api, monkeypatch):
    async def latest_releases(transport, *, limit=5):
        raise ru.UpdateError("API GitHub : quota de requêtes anonymes atteint (HTTP 403)")
    monkeypatch.setattr(ru, "latest_releases", latest_releases)
    response = api.client.get("/admin/runtime/latest", headers=_HEADERS)
    assert response.status_code == 502 and "quota" in response.json()["detail"]


def test_cluster_mode_is_501(api, monkeypatch):
    monkeypatch.setattr(settings, "cluster_mode", "cluster")
    for method, path, kwargs in (("get", "/admin/runtime", {}), ("get", "/admin/runtime/latest", {}),
                                 ("post", "/admin/runtime/actions", {"json": {"action": "update"}})):
        assert getattr(api.client, method)(path, headers=_HEADERS, **kwargs).status_code == 501, path


def test_binary_outside_current_reports_no_release(api, monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "llama_server_bin", Path("/usr/local/bin/llama-server"))
    body = api.client.get("/admin/runtime", headers=_HEADERS).json()
    assert body["current"] is None and body["previous"] is None


def test_action_rejects_rollback_without_previous_and_unmanaged_update(api, monkeypatch):
    api.channel.mkdir()
    (api.root / "previous").unlink()
    rb = api.client.post("/admin/runtime/actions", headers=_HEADERS, json={"action": "rollback"})
    assert rb.status_code == 409 and "previous" in rb.json()["detail"]
    assert not (api.channel / channel.REQUEST_FILE).exists()

    monkeypatch.setattr(settings, "llama_server_bin", Path("/usr/local/bin/llama-server"))
    upd = api.client.post("/admin/runtime/actions", headers=_HEADERS, json={"action": "update"})
    assert upd.status_code == 409 and "current" in upd.json()["detail"]
    assert not (api.channel / channel.REQUEST_FILE).exists()


def test_status_marks_stale_running_job_as_failed(api):
    from datetime import datetime, timedelta, timezone

    api.channel.mkdir()
    old = (datetime.now(timezone.utc) - timedelta(seconds=channel.RUNNING_STALE_SECONDS + 10)).isoformat()
    channel.publish_status(api.channel, action="update", state="running", started_at=old, steps=["✓ a"])
    job = api.client.get("/admin/runtime", headers=_HEADERS).json()["job"]
    assert job["state"] == "failed" and "obsolète" in job["message"]


def test_probe_version_is_cached_until_binary_switches(api, monkeypatch):
    calls = 0

    async def probe(_binary):
        nonlocal calls
        calls += 1
        return SimpleNamespace(build=rp.RELEASE_BUILD + calls)

    monkeypatch.setattr(runtime_api, "probe_llama_version", probe)
    first = api.client.get("/admin/runtime", headers=_HEADERS).json()
    second = api.client.get("/admin/runtime", headers=_HEADERS).json()
    assert first["llama_build"] == second["llama_build"] == rp.RELEASE_BUILD + 1
    assert calls == 1

    # Bascule de `current` vers une autre release : le cache est invalidé.
    (api.root / "current").unlink()
    (api.root / "current").symlink_to("releases/b13000-cuda-13.5")
    third = api.client.get("/admin/runtime", headers=_HEADERS).json()
    assert third["llama_build"] == rp.RELEASE_BUILD + 2
    assert calls == 2


def test_latest_skips_zero_asset_release_and_compares_probe_build_when_unmanaged(api, monkeypatch):
    async def latest_releases(transport, *, limit=5):
        assert limit == 5
        empty = ru.LatestRelease(rp.Release(f"b{rp.RELEASE_BUILD + 10}", rp.RELEASE_BUILD + 10, ""), "t1", ())
        ready = ru.LatestRelease(
            rp.Release(f"b{rp.RELEASE_BUILD + 5}", rp.RELEASE_BUILD + 5, ""), "t0", rp.PINS[:1],
        )
        return [empty, ready]

    async def probe(_binary):
        return SimpleNamespace(build=rp.RELEASE_BUILD + 5)

    monkeypatch.setattr(ru, "latest_releases", latest_releases)
    monkeypatch.setattr(runtime_api, "probe_llama_version", probe)
    binary = api.root / "releases" / f"{rp.RELEASE_TAG}-cuda-13.5" / "llama-server"
    monkeypatch.setattr(settings, "llama_server_bin", binary)  # hors `current/`
    body = api.client.get("/admin/runtime/latest", headers=_HEADERS).json()
    assert body["tag"] == f"b{rp.RELEASE_BUILD + 5}"
    assert body["newer"] is False
