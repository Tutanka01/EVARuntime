"""
Tests du module d'attestation d'intégrité GGUF (SEC-ART-001 / CLU-002) :

- no-op sans empreinte déclarée (avec contrôle positif) ;
- cache attesté : fichier inchangé non re-haché, invalidation sur mutation
  de contenu, d'identité (mtime/ctime) ou d'empreinte déclarée ;
- échecs fail-closed : fichier absent, empreinte divergente, mutation pendant
  le hachage (TOCTOU) ;
- single-flight : un seul hachage partagé entre appelants concurrents ;
- annulation du porteur sans double hachage ni blocage des appels suivants ;
- robustesse multi-boucles (asyncio.run séquentiels) et borne du cache.
"""
from __future__ import annotations

import asyncio
import hashlib
import os
import threading
import time
from types import SimpleNamespace

import pytest

import integrity
from integrity import attest_gguf, attest_model_artifacts, reset_integrity_cache
from llama_version import parse_llama_version
from model_registry import IntegrityError, ModelRegistry

# Tests async marqués un par un (le module contient aussi des tests synchrones).


@pytest.fixture(autouse=True)
def _clean_cache():
    """Le cache est un état module — on repart de zéro entre chaque test."""
    reset_integrity_cache()
    yield
    reset_integrity_cache()


def _make_model(tmp_path, content: bytes = b"fake gguf bytes", sha256: str | None = "auto"):
    """GGUF factice + modèle duck-typed (id/path/sha256)."""
    path = tmp_path / "m.gguf"
    path.write_bytes(content)
    digest = hashlib.sha256(content).hexdigest() if sha256 == "auto" else sha256
    model = type("FakeModel", (), {"id": "m", "path": path, "sha256": digest})
    return path, model, digest


class _HashCounter:
    """Compteur d'appels autour de integrity._hash_file, avec gate optionnel."""

    def __init__(self, gate: threading.Event | None = None):
        self.calls = 0
        self.gate = gate

    def __call__(self, path):
        self.calls += 1
        if self.gate is not None:
            assert self.gate.wait(timeout=5), "gate jamais libérée pendant le hachage"
        return hashlib.sha256(path.read_bytes()).hexdigest()


async def _until(predicate, timeout: float = 2.0):
    """Attend (boucle event) qu'une condition devienne vraie — évite les sleeps."""
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() > deadline:
            raise AssertionError("condition jamais remplie (délai dépassé)")
        await asyncio.sleep(0.005)


def _observe_inflight_waiter(monkeypatch):
    """Signale qu'un appelant a rejoint la future single-flight partagée."""
    joined = asyncio.Event()
    original_shield = integrity.asyncio.shield
    shield_calls = 0

    def _shield_and_signal(fut):
        nonlocal shield_calls
        shield_calls += 1
        if shield_calls >= 2:
            joined.set()
        return original_shield(fut)

    monkeypatch.setattr(integrity.asyncio, "shield", _shield_and_signal)
    return joined


# ── No-op et chemin nominal ──────────────────────────────────────────────────

@pytest.mark.anyio
async def test_noop_without_declared_sha256(tmp_path):
    _path, model, _digest = _make_model(tmp_path, sha256=None)

    counter = _HashCounter()
    original = integrity._hash_file
    integrity._hash_file = counter
    try:
        assert await attest_gguf(model) == ""
        assert counter.calls == 0
        # Contrôle positif : le compteur VOIT les appels dès qu'une empreinte
        # est déclarée — le zéro observé ci-dessus est donc significatif.
        model.sha256 = "0" * 64
        with pytest.raises(IntegrityError):
            await attest_gguf(model)
        assert counter.calls == 1
    finally:
        integrity._hash_file = original


@pytest.mark.anyio
async def test_attest_returns_declared_digest(tmp_path):
    _path, model, digest = _make_model(tmp_path)
    assert await attest_gguf(model) == digest


@pytest.mark.anyio
async def test_declared_uppercase_is_normalized(tmp_path):
    _path, model, digest = _make_model(tmp_path)
    model.sha256 = digest.upper()
    assert await attest_gguf(model) == digest.lower()


# ── Cache attesté ────────────────────────────────────────────────────────────

@pytest.mark.anyio
async def test_unchanged_file_hashed_once(tmp_path):
    _path, model, _digest = _make_model(tmp_path)

    counter = _HashCounter()
    original = integrity._hash_file
    integrity._hash_file = counter
    try:
        assert await attest_gguf(model) == model.sha256
        assert await attest_gguf(model) == model.sha256
        assert await attest_gguf(model) == model.sha256
        assert counter.calls == 1, "le fichier inchangé ne doit pas être re-haché"
    finally:
        integrity._hash_file = original


@pytest.mark.anyio
async def test_content_change_forces_rehash(tmp_path):
    path, model, _digest = _make_model(tmp_path)

    counter = _HashCounter()
    original = integrity._hash_file
    integrity._hash_file = counter
    try:
        await attest_gguf(model)
        # Même longueur → la détection passe par l'identité (mtime_ns), pas la taille.
        path.write_bytes(b"tampered content!!!!!")
        with pytest.raises(IntegrityError, match="non conforme"):
            await attest_gguf(model)
        assert counter.calls == 2
    finally:
        integrity._hash_file = original


@pytest.mark.anyio
async def test_mtime_touch_forces_rehash(tmp_path):
    path, model, _digest = _make_model(tmp_path)

    counter = _HashCounter()
    original = integrity._hash_file
    integrity._hash_file = counter
    try:
        await attest_gguf(model)
        st = path.stat()
        os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000))
        await attest_gguf(model)
        assert counter.calls == 2, "un mtime modifié doit invalider l'attestation"
    finally:
        integrity._hash_file = original


@pytest.mark.anyio
async def test_rewrite_same_size_with_restored_mtime_is_refused(tmp_path):
    path, model, _digest = _make_model(tmp_path)  # b"fake gguf bytes" (15 octets)

    counter = _HashCounter()
    original = integrity._hash_file
    integrity._hash_file = counter
    try:
        await attest_gguf(model)
        old = path.stat()
        # Horloge de fichier grossière (ext4 ~1-4 ms) : réécrire dans le même
        # tick ne change pas ctime_ns ; on attend un tick avant d'attester.
        deadline = time.monotonic() + 2.0
        while True:
            path.write_bytes(b"evil gguf bytes")  # même taille, même inode
            os.utime(path, ns=(old.st_atime_ns, old.st_mtime_ns))
            now = path.stat()
            if now.st_ctime_ns != old.st_ctime_ns:
                break
            assert time.monotonic() < deadline, "st_ctime_ns n'a pas avancé"
            time.sleep(0.01)
        assert now.st_mtime_ns == old.st_mtime_ns
        with pytest.raises(IntegrityError, match="non conforme"):
            await attest_gguf(model)
        assert counter.calls == 2, "ctime_ns modifié : le cache ne doit pas servir"
    finally:
        integrity._hash_file = original


@pytest.mark.anyio
async def test_declared_digest_change_forces_rehash(tmp_path):
    path, model, _digest = _make_model(tmp_path)

    counter = _HashCounter()
    original = integrity._hash_file
    integrity._hash_file = counter
    try:
        await attest_gguf(model)
        # Même fichier, autre empreinte déclarée (édition YAML + reload) → re-hachage.
        model.sha256 = "1" * 64
        with pytest.raises(IntegrityError, match="non conforme"):
            await attest_gguf(model)
        assert counter.calls == 2
    finally:
        integrity._hash_file = original


# ── Échecs fail-closed ───────────────────────────────────────────────────────

@pytest.mark.anyio
async def test_missing_file_raises(tmp_path):
    path, model, _digest = _make_model(tmp_path)
    path.unlink()
    with pytest.raises(IntegrityError, match="introuvable ou illisible"):
        await attest_gguf(model)


@pytest.mark.anyio
async def test_mutation_during_hash_refused(tmp_path):
    """TOCTOU : un fichier substitué pendant le hachage est refusé."""
    path, model, _digest = _make_model(tmp_path)

    def _substituting_hash(p):
        digest = hashlib.sha256(p.read_bytes()).hexdigest()
        p.write_bytes(b"swapped mid-hash")  # mute l'identité sous nos pieds
        return digest

    original = integrity._hash_file
    integrity._hash_file = _substituting_hash
    try:
        with pytest.raises(IntegrityError, match="muté pendant le hachage"):
            await attest_gguf(model)
        assert not integrity._attested, "aucune attestation ne doit être mémorisée"
    finally:
        integrity._hash_file = original


# ── Single-flight ────────────────────────────────────────────────────────────

@pytest.mark.anyio
async def test_concurrent_callers_share_one_hash(tmp_path, monkeypatch):
    _path, model, digest = _make_model(tmp_path)

    gate = threading.Event()
    counter = _HashCounter(gate=gate)
    original = integrity._hash_file
    integrity._hash_file = counter
    try:
        joined = _observe_inflight_waiter(monkeypatch)
        first = asyncio.create_task(attest_gguf(model))
        await _until(lambda: len(integrity._inflight) == 1)
        second = asyncio.create_task(attest_gguf(model))
        await asyncio.wait_for(joined.wait(), timeout=2.0)
        assert counter.calls <= 1
        gate.set()
        results = await asyncio.gather(first, second)
        assert results == [digest, digest]
        assert counter.calls == 1, "les appelants concurrents partagent le hachage"
    finally:
        gate.set()
        integrity._hash_file = original


@pytest.mark.anyio
async def test_owner_cancellation_does_not_hang_waiters(tmp_path, monkeypatch):
    _path, model, digest = _make_model(tmp_path)

    gate = threading.Event()
    counter = _HashCounter(gate=gate)
    original = integrity._hash_file
    integrity._hash_file = counter
    try:
        joined = _observe_inflight_waiter(monkeypatch)
        owner = asyncio.create_task(attest_gguf(model))
        await _until(lambda: len(integrity._inflight) == 1)
        waiter = asyncio.create_task(attest_gguf(model))
        await asyncio.wait_for(joined.wait(), timeout=2.0)
        owner.cancel()
        # L'attente asyncio peut être annulée avant la fin du thread worker ;
        # on libère le hachage pour que ce worker termine proprement.
        gate.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.gather(owner)
        # Le worker partagé survit à l'annulation de son premier appelant ; le
        # waiter reçoit le résultat sans lancer un second hachage en parallèle.
        assert await asyncio.gather(waiter) == [digest]
        assert counter.calls == 1
        # L'entrée en vol est purgée et le résultat est en cache.
        assert not integrity._inflight
        assert await attest_gguf(model) == digest
    finally:
        gate.set()
        integrity._hash_file = original


# ── Robustesse multi-boucles / borne du cache ────────────────────────────────

def test_sequential_event_loops_are_independent(tmp_path):
    """asyncio.run successifs (pytest, TestClient) : pas de future orpheline."""
    _path, model, digest = _make_model(tmp_path)

    async def _scenario():
        return await attest_gguf(model)

    assert asyncio.run(_scenario()) == digest
    assert asyncio.run(_scenario()) == digest  # cache hit, nouvelle boucle
    assert not integrity._inflight


@pytest.mark.anyio
async def test_cache_is_bounded(tmp_path, monkeypatch):
    monkeypatch.setattr(integrity, "_CACHE_MAX_ENTRIES", 1)
    tmp_path_b = tmp_path / "b"
    tmp_path_b.mkdir()
    _p1, model_a, _d1 = _make_model(tmp_path, content=b"content a")
    _p2, model_b, _d2 = _make_model(tmp_path_b, content=b"content b, longer")

    await attest_gguf(model_a)
    await attest_gguf(model_b)
    assert len(integrity._attested) <= 1
    assert not integrity._inflight


# ── Artefacts vision (REG-002) ────────────────────────────────────────────────

def _make_vision_model(
    tmp_path,
    *,
    model_content: bytes = b"model",
    projector_content: bytes = b"projector",
    model_sha256: str | None = None,
    projector_sha256: str | None = None,
):
    model_path = tmp_path / "vision.gguf"
    projector_path = tmp_path / "vision-mmproj.gguf"
    model_path.write_bytes(model_content)
    projector_path.write_bytes(projector_content)
    return SimpleNamespace(
        id="vision",
        path=model_path,
        sha256=(
            hashlib.sha256(model_content).hexdigest()
            if model_sha256 == "auto"
            else model_sha256
        ),
        capabilities=["text_generation", "vision"],
        mmproj_path=projector_path,
        mmproj_sha256=(
            hashlib.sha256(projector_content).hexdigest()
            if projector_sha256 == "auto"
            else projector_sha256
        ),
    )


@pytest.mark.anyio
async def test_vision_attests_projector_even_without_main_gguf_digest(tmp_path):
    model = _make_vision_model(tmp_path, projector_sha256="auto")

    assert await attest_model_artifacts(model) is None
    assert (str(model.mmproj_path.resolve()), model.mmproj_sha256) in integrity._attested


@pytest.mark.anyio
async def test_vision_projector_digest_mismatch_is_fail_closed(tmp_path):
    model = _make_vision_model(tmp_path, projector_sha256="0" * 64)

    with pytest.raises(IntegrityError, match="projecteur multimodal"):
        await attest_model_artifacts(model)
    assert not any(key[0] == str(model.mmproj_path.resolve()) for key in integrity._attested)


@pytest.mark.anyio
async def test_vision_missing_projector_is_fail_closed(tmp_path):
    model = _make_vision_model(tmp_path, projector_sha256="auto")
    model.mmproj_path.unlink()

    with pytest.raises(IntegrityError, match="projecteur multimodal"):
        await attest_model_artifacts(model)


# ── Garde-fous supply-chain du registre (sha256, version llama-server) ───────

# Parsing/validation du champ `sha256` (opt-in) dans le registre ; vérification
# d'intégrité SHA-256 sur un GGUF factice ; round-trip to_dict()/_parse_entry()
# préservant `sha256` ; parseur de version llama-server (sans binaire réel).

def _bare_registry() -> ModelRegistry:
    """ModelRegistry sans _load() — juste pour appeler _parse_entry."""
    reg = ModelRegistry.__new__(ModelRegistry)
    reg._allowed_dirs = []
    return reg


def _entry(**extra) -> dict:
    return {"id": "m", "path": "/models/m.gguf", "vram_gb": 5.0, **extra}


def test_valid_sha256_parses_and_normalizes():
    reg = _bare_registry()
    good = "A" * 64  # 64 hex, majuscules → normalisé en minuscules
    model = reg._parse_entry(_entry(sha256=good))
    assert model.sha256 == "a" * 64


def test_absent_sha256_is_none():
    model = _bare_registry()._parse_entry(_entry())
    assert model.sha256 is None


@pytest.mark.parametrize(
    "bad",
    [
        "abc",                 # trop court
        "g" * 64,              # caractère non hexadécimal
        "a" * 63,              # 63 caractères
        "a" * 65,              # 65 caractères
        "",                    # vide
    ],
)
def test_malformed_sha256_rejected(bad):
    reg = _bare_registry()
    with pytest.raises(ValueError, match="sha256"):
        reg._parse_entry(_entry(sha256=bad))


def _make_gguf(tmp_path, content: bytes = b"fake gguf bytes"):
    p = tmp_path / "m.gguf"
    p.write_bytes(content)
    return p, hashlib.sha256(content).hexdigest()


def test_verify_integrity_correct_hash_ok(tmp_path):
    path, digest = _make_gguf(tmp_path)
    model = _bare_registry()._parse_entry(
        {"id": "m", "path": str(path), "vram_gb": 5.0, "sha256": digest}
    )
    assert model.verify_integrity() is True


def test_verify_integrity_wrong_hash_raises(tmp_path):
    path, _ = _make_gguf(tmp_path)
    wrong = "0" * 64
    model = _bare_registry()._parse_entry(
        {"id": "m", "path": str(path), "vram_gb": 5.0, "sha256": wrong}
    )
    with pytest.raises(IntegrityError, match="non conforme"):
        model.verify_integrity()


def test_verify_integrity_missing_file_raises(tmp_path):
    path, digest = _make_gguf(tmp_path)
    path.unlink()
    model = _bare_registry()._parse_entry(
        {"id": "m", "path": str(path), "vram_gb": 5.0, "sha256": digest}
    )
    with pytest.raises(IntegrityError, match="introuvable"):
        model.verify_integrity()


def test_verify_integrity_noop_when_no_sha256(tmp_path):
    path, _ = _make_gguf(tmp_path)
    model = _bare_registry()._parse_entry(
        {"id": "m", "path": str(path), "vram_gb": 5.0}
    )
    # Aucun sha256 déclaré → no-op, pas d'I/O, retourne True.
    assert model.verify_integrity() is True


def test_sha256_survives_roundtrip():
    reg = _bare_registry()
    digest = "b" * 64
    model = reg._parse_entry(_entry(sha256=digest))
    d = model.to_dict()
    assert d["sha256"] == digest
    reparsed = reg._parse_entry(d)
    assert reparsed.sha256 == digest


def test_to_dict_omits_sha256_when_absent():
    assert "sha256" not in _bare_registry()._parse_entry(_entry()).to_dict()


@pytest.mark.parametrize(
    "output, expected",
    [
        ("version: 4567 (abc1234)", 4567),
        ("build: 4567 (abc1234)", 4567),
        ("some noise\nversion: 12345 (deadbee)\nmore", 12345),
        ("VERSION 999", 999),
    ],
)
def test_parse_llama_version_known_formats(output, expected):
    assert parse_llama_version(output) == expected


@pytest.mark.parametrize(
    "output",
    [
        "",
        "no version here",
        "llama-server: command not found",
        "<binaire injoignable>",
    ],
)
def test_parse_llama_version_unknown_returns_none(output):
    # Tolérance aux formats inconnus : ne lève jamais, retourne None.
    assert parse_llama_version(output) is None
