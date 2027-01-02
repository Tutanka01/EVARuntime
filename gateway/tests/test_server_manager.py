"""
Tests de concurrence du VRAI ServerManager (pas un fake).

Les tests existants n'exercent qu'un FakeServerManager côté ModelManager, ce qui
laisse passer les bugs de concurrence internes à ServerManager. Ici on instancie
le vrai objet et on monkeypatch UNIQUEMENT :
  - _start_process : crée un faux self._process (pid/returncode contrôlables),
    sans lancer de vrai llama-server ;
  - _wait_for_health : rend la main immédiatement, ou attend un asyncio.Event
    contrôlé par le test pour ouvrir la fenêtre de race LOADING/unload.

On garde le vrai machinisme d'état, de pin/unpin, de tasks et de callbacks.
"""
from __future__ import annotations

import asyncio
import logging
import re
from pathlib import Path

import pytest

import server_manager
from config import settings
from server_manager import ModelState, ServerManager
import telemetry


# ── Doubles de test ───────────────────────────────────────────────────────────

class _FakeLlamaParams:
    """Champs lus par ServerManager.status() pour llama_params."""

    n_gpu_layers = 999
    ctx_size = 2048
    parallel = 1
    flash_attn = False
    cache_type_k = "f16"
    cache_type_v = "f16"
    cpu_moe = False


class FakeModelDef:
    """Définition de modèle minimale suffisante pour ServerManager."""

    def __init__(self, mid: str = "m1", vram: float = 10.0):
        self.id = mid
        self.vram_gb = vram
        self.enabled = True
        self.description = ""
        self.path = Path(f"/models/{mid}.gguf")
        self.capabilities = ["text_generation"]
        self.llama_params = _FakeLlamaParams()
        self.speculative = None
        self.load_timeout_seconds = 5


class FakeProcess:
    """Faux sous-processus : returncode/pid contrôlables par le test."""

    def __init__(self, pid: int = 4242):
        self.pid = pid
        self.returncode: int | None = None

    async def wait(self):
        self.returncode = 0
        return self.returncode


def make_manager(
    on_unload=None,
    on_capacity_change=None,
    mid="m1",
    idle_unload_enabled=True,
) -> ServerManager:
    return ServerManager(
        FakeModelDef(mid),
        port=9001,
        on_unload=on_unload,
        on_capacity_change=on_capacity_change,
        idle_unload_enabled=idle_unload_enabled,
    )


def patch_process_and_health(mgr: ServerManager, monkeypatch, *, health_event=None):
    """
    Remplace _start_process (crée un FakeProcess) et _wait_for_health.
    Si health_event est fourni, _wait_for_health attend cet Event : le test
    contrôle ainsi la fenêtre de race pendant le chargement.
    """
    async def fake_start():
        mgr._process = FakeProcess()

    async def fake_health():
        if health_event is not None:
            await health_event.wait()

    async def fake_kill():
        # Idempotent, comme le vrai _kill_process.
        mgr._process = None

    monkeypatch.setattr(mgr, "_start_process", fake_start)
    monkeypatch.setattr(mgr, "_wait_for_health", fake_health)
    monkeypatch.setattr(mgr, "_kill_process", fake_kill)


@pytest.fixture(autouse=True)
def fast_idle(monkeypatch):
    """Rend le moniteur d'inactivité rapide pour les tests temporels."""
    monkeypatch.setattr(settings, "idle_check_interval_seconds", 0.01)
    monkeypatch.setattr(settings, "idle_timeout_seconds", 0.02)
    telemetry.reset_all()
    yield
    telemetry.reset_all()


# ── Test 1 — ensure_loaded concurrent ─────────────────────────────────────────

@pytest.mark.anyio
async def test_ensure_loaded_concurrent_starts_process_once(monkeypatch):
    mgr = make_manager()
    calls = {"start": 0}

    async def fake_start():
        calls["start"] += 1
        mgr._process = FakeProcess()

    async def fake_health():
        return

    monkeypatch.setattr(mgr, "_start_process", fake_start)
    monkeypatch.setattr(mgr, "_wait_for_health", fake_health)

    await asyncio.gather(*[mgr.ensure_loaded() for _ in range(5)])

    assert calls["start"] == 1
    assert mgr.state == ModelState.READY
    series = telemetry.MODEL_LOAD_SECONDS.snapshot().series
    assert len(series) == 1
    assert (series[0].model, series[0].node, series[0].outcome, series[0].count) == (
        "m1",
        "local",
        "success",
        1,
    )
    await mgr.unload()


@pytest.mark.anyio
async def test_load_timeout_cancels_task_and_releases_process(monkeypatch):
    """Un timeout ne doit pas laisser un chargement ni un process orphelin."""
    mgr = make_manager()
    # La valeur réelle est normalement ≥ 30 s ; une valeur négative permet de
    # tester rapidement le chemin timeout sans modifier la configuration globale.
    mgr._model.load_timeout_seconds = -9.99

    async def fake_start():
        mgr._process = FakeProcess()

    async def fake_health():
        await asyncio.Event().wait()

    async def fake_kill():
        mgr._process = None

    monkeypatch.setattr(mgr, "_start_process", fake_start)
    monkeypatch.setattr(mgr, "_wait_for_health", fake_health)
    monkeypatch.setattr(mgr, "_kill_process", fake_kill)

    with pytest.raises(TimeoutError, match="n'a pas démarré"):
        await mgr.ensure_loaded()

    assert mgr.state == ModelState.UNLOADED
    assert mgr._load_task is None
    assert mgr._process is None


# ── Attestation d'intégrité : budget distinct du démarrage ───────────────────

@pytest.mark.anyio
async def test_slow_attestation_does_not_consume_startup_timeout(monkeypatch):
    """
    Attestation plus longue que le budget de démarrage (hachage à froid) :
    avec des budgets séparés, le premier ensure_loaded réussit quand même.
    """
    mgr = make_manager()
    # Budget de démarrage effectif = -9.7 + 10 = 0.3 s, inférieur au hachage.
    mgr._model.load_timeout_seconds = -9.7
    calls = {"start": 0}

    async def slow_attestation():
        await asyncio.sleep(0.6)

    async def fake_start():
        calls["start"] += 1
        mgr._process = FakeProcess()

    async def fake_health():
        return

    async def fake_kill():
        mgr._process = None

    monkeypatch.setattr(mgr, "_verify_artifact_integrity", slow_attestation)
    monkeypatch.setattr(mgr, "_start_process", fake_start)
    monkeypatch.setattr(mgr, "_wait_for_health", fake_health)
    monkeypatch.setattr(mgr, "_kill_process", fake_kill)

    await asyncio.wait_for(mgr.ensure_loaded(), timeout=3.0)

    assert mgr.state == ModelState.READY
    assert calls["start"] == 1
    await mgr.unload()


@pytest.mark.anyio
async def test_startup_timeout_still_enforced_after_attestation(monkeypatch):
    """Contrôle positif : le budget de démarrage reste appliqué après l'attestation."""
    mgr = make_manager()
    mgr._model.load_timeout_seconds = -9.7
    calls = {"start": 0}

    async def fast_attestation():
        return

    async def fake_start():
        calls["start"] += 1
        mgr._process = FakeProcess()

    async def never_ready():
        await asyncio.Event().wait()

    async def fake_kill():
        mgr._process = None

    monkeypatch.setattr(mgr, "_verify_artifact_integrity", fast_attestation)
    monkeypatch.setattr(mgr, "_start_process", fake_start)
    monkeypatch.setattr(mgr, "_wait_for_health", never_ready)
    monkeypatch.setattr(mgr, "_kill_process", fake_kill)

    with pytest.raises(TimeoutError, match="n'a pas démarré"):
        await mgr.ensure_loaded()

    assert calls["start"] == 1
    assert mgr.state == ModelState.UNLOADED
    assert mgr._load_task is None
    assert mgr._process is None


@pytest.mark.anyio
async def test_attestation_timeout_fails_without_starting_process(monkeypatch):
    """Un hachage bloqué au-delà du budget d'attestation est borné proprement."""
    mgr = make_manager()
    calls = {"start": 0}

    async def stuck_attestation():
        await asyncio.Event().wait()

    async def fake_start():
        calls["start"] += 1
        mgr._process = FakeProcess()

    async def fake_health():
        return

    async def fake_kill():
        mgr._process = None

    monkeypatch.setattr(server_manager, "ATTESTATION_WAIT_TIMEOUT_SECONDS", 0.05)
    monkeypatch.setattr(mgr, "_verify_artifact_integrity", stuck_attestation)
    monkeypatch.setattr(mgr, "_start_process", fake_start)
    monkeypatch.setattr(mgr, "_wait_for_health", fake_health)
    monkeypatch.setattr(mgr, "_kill_process", fake_kill)

    with pytest.raises(TimeoutError, match="attestation d'intégrité"):
        await mgr.ensure_loaded()

    assert calls["start"] == 0
    assert mgr.state == ModelState.UNLOADED
    assert mgr._load_task is not None and mgr._load_task.done()
    assert isinstance(mgr._load_error, TimeoutError)
    assert mgr._process is None
    assert mgr._attestation_done is not None and mgr._attestation_done.is_set()


@pytest.mark.anyio
async def test_attestation_timeout_bounded_even_without_waiters(monkeypatch):
    """Sans aucun waiter, la tâche de chargement borne elle-même le hachage."""
    mgr = make_manager()
    calls = {"start": 0}
    entered = asyncio.Event()

    async def stuck_attestation():
        entered.set()
        await asyncio.Event().wait()

    async def fake_start():
        calls["start"] += 1
        mgr._process = FakeProcess()

    async def fake_health():
        return

    async def fake_kill():
        mgr._process = None

    monkeypatch.setattr(server_manager, "ATTESTATION_WAIT_TIMEOUT_SECONDS", 0.05)
    monkeypatch.setattr(mgr, "_verify_artifact_integrity", stuck_attestation)
    monkeypatch.setattr(mgr, "_start_process", fake_start)
    monkeypatch.setattr(mgr, "_wait_for_health", fake_health)
    monkeypatch.setattr(mgr, "_kill_process", fake_kill)

    waiter = asyncio.create_task(mgr.ensure_loaded())
    await asyncio.wait_for(entered.wait(), timeout=1.0)
    waiter.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiter

    await asyncio.wait_for(mgr._ready_event.wait(), timeout=2.0)
    assert calls["start"] == 0
    assert mgr.state == ModelState.UNLOADED
    assert isinstance(mgr._load_error, TimeoutError)
    assert "attestation" in str(mgr._load_error)
    assert mgr._process is None
    assert mgr._attestation_done is not None and mgr._attestation_done.is_set()


@pytest.mark.anyio
async def test_unload_during_attestation_never_starts_process(monkeypatch):
    """Un unload pendant l'attestation laisse l'état UNLOADED et zéro processus."""
    mgr = make_manager()
    calls = {"start": 0}
    started = asyncio.Event()
    release = asyncio.Event()

    async def slow_attestation():
        started.set()
        await release.wait()

    async def fake_start():
        calls["start"] += 1
        mgr._process = FakeProcess()

    async def fake_health():
        return

    async def fake_kill():
        mgr._process = None

    monkeypatch.setattr(mgr, "_verify_artifact_integrity", slow_attestation)
    monkeypatch.setattr(mgr, "_start_process", fake_start)
    monkeypatch.setattr(mgr, "_wait_for_health", fake_health)
    monkeypatch.setattr(mgr, "_kill_process", fake_kill)

    waiter = asyncio.create_task(mgr.ensure_loaded())
    await asyncio.wait_for(started.wait(), timeout=1.0)
    await mgr.unload(reason="test unload attestation")
    release.set()

    with pytest.raises(RuntimeError, match="déchargement concurrent"):
        await asyncio.wait_for(waiter, timeout=2.0)

    assert calls["start"] == 0
    assert mgr.state == ModelState.UNLOADED
    assert mgr._attestation_done is not None and mgr._attestation_done.is_set()
    assert mgr._ready_event is not None and mgr._ready_event.is_set()


@pytest.mark.anyio
async def test_attestation_returning_after_concurrent_unload_never_starts(monkeypatch):
    """
    Piège : l'attestation rend la main alors que l'état n'est plus LOADING
    (unload concurrent sans annulation effective) — le re-check interdit tout
    lancement de sous-processus.
    """
    mgr = make_manager()
    calls = {"start": 0}

    async def attestation_unloads():
        await mgr.unload(reason="unload concurrent pendant attestation")

    async def fake_start():
        calls["start"] += 1
        mgr._process = FakeProcess()

    async def fake_health():
        return

    async def fake_kill():
        mgr._process = None

    monkeypatch.setattr(mgr, "_verify_artifact_integrity", attestation_unloads)
    monkeypatch.setattr(mgr, "_start_process", fake_start)
    monkeypatch.setattr(mgr, "_wait_for_health", fake_health)
    monkeypatch.setattr(mgr, "_kill_process", fake_kill)

    with pytest.raises(RuntimeError, match="déchargement concurrent"):
        await asyncio.wait_for(mgr.ensure_loaded(), timeout=2.0)

    assert calls["start"] == 0
    assert mgr.state == ModelState.UNLOADED


@pytest.mark.anyio
async def test_concurrent_waiters_during_slow_attestation_start_once(monkeypatch):
    """N waiters pendant une attestation lente : tous rejoignent, un seul démarrage."""
    mgr = make_manager()
    calls = {"start": 0}

    async def slow_attestation():
        await asyncio.sleep(0.1)

    async def fake_start():
        calls["start"] += 1
        mgr._process = FakeProcess()

    async def fake_health():
        return

    async def fake_kill():
        mgr._process = None

    monkeypatch.setattr(mgr, "_verify_artifact_integrity", slow_attestation)
    monkeypatch.setattr(mgr, "_start_process", fake_start)
    monkeypatch.setattr(mgr, "_wait_for_health", fake_health)
    monkeypatch.setattr(mgr, "_kill_process", fake_kill)

    await asyncio.wait_for(
        asyncio.gather(*[mgr.ensure_loaded() for _ in range(5)]),
        timeout=2.0,
    )

    assert calls["start"] == 1
    assert mgr.state == ModelState.READY
    await mgr.unload()


# ── Test 1b — durée du dernier chargement exposée (issue #31) ─────────────────

@pytest.mark.anyio
async def test_last_load_seconds_logged_and_exposed(monkeypatch, caplog):
    """
    Issue #31 : la durée de chargement doit apparaître dans la ligne de log
    « llama-server prêt » ET dans le statut (last_load_seconds).
    """
    mgr = make_manager()
    patch_process_and_health(mgr, monkeypatch)

    with caplog.at_level(logging.INFO, logger="server_manager"):
        await mgr.ensure_loaded()

    assert mgr.state == ModelState.READY

    # Le statut expose une durée plausible ; la propriété renvoie la même valeur.
    duration = mgr.status()["last_load_seconds"]
    assert duration is not None
    assert duration >= 0.0
    assert round(mgr.last_load_seconds, 2) == duration

    # La ligne « llama-server prêt » porte désormais la durée en secondes.
    ready_messages = [
        r.getMessage() for r in caplog.records if "llama-server prêt" in r.getMessage()
    ]
    assert ready_messages, "la ligne 'llama-server prêt' doit être émise"
    assert re.search(r"en \d+\.\d s$", ready_messages[-1]), ready_messages[-1]

    await mgr.unload()


@pytest.mark.anyio
async def test_cancelled_load_leaves_last_load_seconds_none(monkeypatch):
    """Un chargement abandonné (unload concurrent) ne produit pas de durée."""
    mgr = make_manager()
    health_event = asyncio.Event()
    patch_process_and_health(mgr, monkeypatch, health_event=health_event)

    load_waiter = asyncio.create_task(mgr.ensure_loaded())
    while mgr.state != ModelState.LOADING:
        await asyncio.sleep(0)
    # L'état LOADING est posé par ensure_loaded AVANT que la task de chargement
    # ne s'exécute (les callbacks créés en cours d'itération ne tournent qu'à la
    # suivante) : sans ce yield supplémentaire, unload() annulerait une task qui
    # n'a pas démarré et la branche `except CancelledError` de _load_and_signal
    # ne serait jamais atteinte — le test resterait vert sans rien contraindre.
    await asyncio.sleep(0)
    # La task est désormais suspendue dans _wait_for_health (health_event).
    await mgr.unload(reason="test race")
    health_event.set()
    try:
        await asyncio.wait_for(load_waiter, timeout=2.0)
    except Exception:
        pass

    assert mgr.state != ModelState.READY
    assert mgr.status()["last_load_seconds"] is None


# ── Test 2 — is_pinned interdit l'éviction par inactivité ─────────────────────

@pytest.mark.anyio
async def test_idle_monitor_never_unloads_pinned(monkeypatch):
    unloaded = []
    mgr = make_manager(on_unload=lambda mid: unloaded.append(mid))
    patch_process_and_health(mgr, monkeypatch)

    await mgr.ensure_loaded()
    assert mgr.state == ModelState.READY

    mgr.pin()  # une requête active → jamais d'éviction
    # Laisser tourner le moniteur bien au-delà du timeout d'inactivité.
    await asyncio.sleep(0.1)

    assert mgr.state == ModelState.READY, "un modèle pinned ne doit jamais être déchargé"
    assert unloaded == []

    mgr.unpin()
    await mgr.unload()


# ── Test 3 — race unload() pendant LOADING : pas de READY fantôme ─────────────

@pytest.mark.anyio
async def test_unload_during_loading_no_phantom_ready(monkeypatch):
    mgr = make_manager()
    health_event = asyncio.Event()
    patch_process_and_health(mgr, monkeypatch, health_event=health_event)

    # Démarre le chargement mais bloque dans _wait_for_health.
    load_waiter = asyncio.create_task(mgr.ensure_loaded())
    while mgr.state != ModelState.LOADING:
        await asyncio.sleep(0)

    # unload() concurrent pendant LOADING → UNLOADING puis UNLOADED.
    await mgr.unload(reason="test race")
    assert mgr.state == ModelState.UNLOADED

    # Débloque _wait_for_health : _load_and_signal reprend APRÈS l'unload.
    # (La task de chargement a normalement déjà été annulée par unload — ce set
    # est sans effet dans ce cas, mais on couvre aussi le cas non annulé.)
    health_event.set()

    # ensure_loaded doit retourner (event.set garanti par finally), sans exiger READY.
    try:
        await asyncio.wait_for(load_waiter, timeout=2.0)
    except Exception:
        pass

    # L'état final NE DOIT PAS être un READY fantôme.
    assert mgr.state == ModelState.UNLOADED
    assert mgr._process is None
    assert mgr.state != ModelState.READY


# ── Test 4 — crash en READY détecté par le moniteur ───────────────────────────

@pytest.mark.anyio
async def test_crash_in_ready_transitions_to_unloaded(monkeypatch):
    unloaded = []
    capacity = []
    mgr = make_manager(
        on_unload=lambda mid: unloaded.append(mid),
        on_capacity_change=lambda: capacity.append(True),
    )
    patch_process_and_health(mgr, monkeypatch)

    await mgr.ensure_loaded()
    assert mgr.state == ModelState.READY

    # Simule un crash de llama-server (segfault/CUDA OOM) en état READY.
    mgr._stderr_tail.append("CUDA error: out of memory")
    mgr._process.returncode = 1

    # Le moniteur doit détecter le process mort et transitionner vers UNLOADED.
    for _ in range(200):
        if mgr.state == ModelState.UNLOADED:
            break
        await asyncio.sleep(0.01)

    assert mgr.state == ModelState.UNLOADED, "le crash doit transitionner vers UNLOADED"
    assert mgr._process is None
    assert unloaded == ["m1"], "on_unload doit libérer le port"
    assert capacity, "on_capacity_change doit être notifié"


# ── Test 4 bis — crash en READY constaté à la requête, sans le moniteur ──────

@pytest.mark.anyio
async def test_dead_process_is_never_served_even_before_the_watchdog(monkeypatch):
    """
    Régression terrain (DGX) : llama-server mort juste après un benchmark, le
    watchdog ne passe que toutes les 30 s ; d'ici là le fast path répondait
    « prêt » et chaque requête visait un port mort (« All connection attempts
    failed »). Le crash doit être constaté dès la requête suivante.
    """
    monkeypatch.setattr(settings, "idle_check_interval_seconds", 3600)  # watchdog hors jeu
    unloaded = []
    mgr = make_manager(on_unload=lambda mid: unloaded.append(mid))
    patch_process_and_health(mgr, monkeypatch)
    await mgr.ensure_loaded()
    assert mgr.state == ModelState.READY and not mgr.process_exited  # contrôle positif

    mgr._stderr_tail.append("0.00.282.969 E srv    load_model: failed to create MTP context")
    mgr._process.returncode = -11
    assert mgr.process_exited

    with pytest.raises(RuntimeError, match="arrêté de façon inattendue"):
        await mgr.ensure_loaded()
    assert mgr.state == ModelState.UNLOADED
    assert unloaded == ["m1"], "le port doit être rendu une seule fois"
    assert mgr.last_crash_returncode == -11
    assert "failed to create MTP context" in mgr.last_crash_diagnostic

    # Idempotent : le watchdog ou une autre requête qui constate le même crash
    # ne nettoie ni ne rend le port une seconde fois.
    assert await mgr.reap_if_crashed() is False
    assert await mgr._mark_crashed() is False
    assert unloaded == ["m1"]


@pytest.mark.anyio
async def test_crash_by_sigsys_names_the_seccomp_filter(monkeypatch, caplog):
    """
    Régression terrain (GB10) : le filtre seccomp de l'unité tuait llama-server
    par SIGSYS et le journal ne disait que « code -31 ». Il doit nommer le
    signal et la cause probable, pour mener à `journalctl -k`.
    """
    import signal

    monkeypatch.setattr(settings, "idle_check_interval_seconds", 3600)  # watchdog hors jeu
    mgr = make_manager()
    patch_process_and_health(mgr, monkeypatch)
    await mgr.ensure_loaded()

    mgr._process.returncode = -int(signal.SIGSYS)
    with caplog.at_level(logging.ERROR, logger="server_manager"):
        assert await mgr.reap_if_crashed() is True

    crash_logs = [r.getMessage() for r in caplog.records if "a crashé" in r.getMessage()]
    assert len(crash_logs) == 1  # contrôle positif : le crash est bien journalisé
    assert "signal SIGSYS" in crash_logs[0]
    assert "SystemCallFilter" in crash_logs[0]
    assert "journalctl -k" in crash_logs[0]


# ── Test 5 — unload pendant LOADING annule la task de chargement ──────────────

@pytest.mark.anyio
async def test_unload_cancels_load_task(monkeypatch):
    mgr = make_manager()
    health_event = asyncio.Event()
    patch_process_and_health(mgr, monkeypatch, health_event=health_event)

    load_waiter = asyncio.create_task(mgr.ensure_loaded())
    while mgr.state != ModelState.LOADING:
        await asyncio.sleep(0)

    load_task = mgr._load_task
    assert load_task is not None and not load_task.done()

    await mgr.unload(reason="test cancel")

    # La task de chargement ne doit plus tourner (annulée/terminée),
    # aucun poll qui traîne sur un port mort.
    assert load_task.done()
    assert mgr.state == ModelState.UNLOADED

    # ensure_loaded doit se débloquer (event.set garanti par finally).
    try:
        await asyncio.wait_for(load_waiter, timeout=2.0)
    except Exception:
        pass


# ── Test 6 — unload par inactivité via le vrai moniteur (pas d'auto-annulation) ─

@pytest.mark.anyio
async def test_idle_unload_via_real_monitor(monkeypatch):
    unloaded = []
    mgr = make_manager(on_unload=lambda mid: unloaded.append(mid))
    patch_process_and_health(mgr, monkeypatch)

    await mgr.ensure_loaded()
    assert mgr.state == ModelState.READY

    # Aucune requête → le moniteur déclenche unload() par inactivité.
    # unload() ne doit PAS s'auto-annuler/attendre (elle tourne dans _idle_task).
    for _ in range(200):
        if mgr.state == ModelState.UNLOADED:
            break
        await asyncio.sleep(0.01)

    assert mgr.state == ModelState.UNLOADED, (
        "l'unload par inactivité doit aboutir proprement (pas d'auto-annulation)"
    )
    assert mgr._process is None
    assert unloaded == ["m1"], "on_unload doit libérer le port après inactivité"


@pytest.mark.anyio
async def test_idle_unload_disabled_keeps_watchdog_without_idle_eviction(monkeypatch):
    """Mode agent : pas d'éviction idle aveugle, mais les crashs restent détectés."""
    unloaded = []
    mgr = make_manager(
        on_unload=lambda mid: unloaded.append(mid),
        idle_unload_enabled=False,
    )
    patch_process_and_health(mgr, monkeypatch)

    await mgr.ensure_loaded()
    await asyncio.sleep(0.1)  # bien au-delà du timeout de la fixture

    assert mgr.state == ModelState.READY
    assert unloaded == []

    mgr._process.returncode = 1
    for _ in range(200):
        if mgr.state == ModelState.UNLOADED:
            break
        await asyncio.sleep(0.01)

    assert mgr.state == ModelState.UNLOADED
    assert unloaded == ["m1"]


# ── idle_timeout_seconds par modèle ───────────────────────────────────────────

async def _wait_unloaded(mgr, attempts: int = 200) -> None:
    for _ in range(attempts):
        if mgr.state == ModelState.UNLOADED:
            return
        await asyncio.sleep(0.01)


@pytest.mark.anyio
async def test_idle_timeout_per_model_overrides_longer_global(monkeypatch):
    """Réglage du modèle plus court que le global : c'est lui qui décharge."""
    monkeypatch.setattr(settings, "idle_timeout_seconds", 3600)
    unloaded = []
    mgr = make_manager(on_unload=lambda mid: unloaded.append(mid))
    mgr._model.idle_timeout_seconds = 0.02
    patch_process_and_health(mgr, monkeypatch)

    await mgr.ensure_loaded()
    await _wait_unloaded(mgr)

    assert mgr.state == ModelState.UNLOADED
    assert unloaded == ["m1"]


@pytest.mark.anyio
async def test_idle_timeout_per_model_longer_than_global_keeps_model(monkeypatch):
    """Réglage du modèle plus long que le global (0,02 s) : le modèle reste chargé.

    Contrôle positif : le même modèle, réglage retiré (None → global), se
    décharge dans `test_idle_timeout_none_falls_back_to_global`.
    """
    unloaded = []
    mgr = make_manager(on_unload=lambda mid: unloaded.append(mid))
    mgr._model.idle_timeout_seconds = 3600
    patch_process_and_health(mgr, monkeypatch)

    await mgr.ensure_loaded()
    await asyncio.sleep(0.1)  # 5 × le global de la fixture

    assert mgr.state == ModelState.READY
    assert unloaded == []
    await mgr.unload()


@pytest.mark.anyio
async def test_idle_timeout_none_falls_back_to_global(monkeypatch):
    unloaded = []
    mgr = make_manager(on_unload=lambda mid: unloaded.append(mid))
    mgr._model.idle_timeout_seconds = None
    patch_process_and_health(mgr, monkeypatch)

    await mgr.ensure_loaded()
    await _wait_unloaded(mgr)

    assert mgr.state == ModelState.UNLOADED
    assert unloaded == ["m1"]


@pytest.mark.anyio
async def test_idle_timeout_zero_never_unloads_but_crash_is_still_detected(monkeypatch):
    """0 = jamais déchargé pour inactivité ; le watchdog de crash reste actif."""
    unloaded = []
    mgr = make_manager(on_unload=lambda mid: unloaded.append(mid))
    mgr._model.idle_timeout_seconds = 0
    patch_process_and_health(mgr, monkeypatch)

    await mgr.ensure_loaded()
    await asyncio.sleep(0.15)  # bien au-delà du global de la fixture (0,02 s)

    assert mgr.state == ModelState.READY
    assert unloaded == []

    # Positif : le moniteur tourne bien (il voit le crash), donc l'absence
    # d'éviction ci-dessus n'est pas due à une tâche morte.
    mgr._process.returncode = 1
    await _wait_unloaded(mgr)
    assert mgr.state == ModelState.UNLOADED
    assert unloaded == ["m1"]


@pytest.mark.anyio
async def test_idle_timeout_per_model_still_protects_pinned_model(monkeypatch):
    """Réglage court + requête active : jamais déchargé ; libéré après unpin."""
    monkeypatch.setattr(settings, "idle_timeout_seconds", 3600)
    unloaded = []
    mgr = make_manager(on_unload=lambda mid: unloaded.append(mid))
    mgr._model.idle_timeout_seconds = 0.02
    patch_process_and_health(mgr, monkeypatch)

    await mgr.ensure_loaded()
    mgr.pin()
    await asyncio.sleep(0.1)
    assert mgr.state == ModelState.READY
    assert unloaded == []

    mgr.unpin()
    await _wait_unloaded(mgr)
    assert mgr.state == ModelState.UNLOADED
    assert unloaded == ["m1"]


def test_llama_url_brackets_ipv6_health_host(monkeypatch):
    monkeypatch.setattr(settings, "llama_server_host", "::1")
    mgr = make_manager()

    assert mgr.llama_url("/health") == "http://[::1]:9001/health"
