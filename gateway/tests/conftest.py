from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# Le plugin pytest fourni par `anyio` exige un fixture `anyio_backend` —
# on force asyncio (le seul backend utilisé par la gateway) plutôt que de laisser
# anyio paramétrer tous les tests sur asyncio + trio.
@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture
def admin_headers() -> dict[str, str]:
    from config import settings

    return {"Authorization": f"Bearer {settings.admin_secret}"}


@pytest.fixture
def client():
    from fastapi.testclient import TestClient

    import main

    return TestClient(main.app)


@pytest.fixture
def temp_db(tmp_path, monkeypatch):
    from config import settings

    monkeypatch.setattr(settings, "db_path", tmp_path / "test.db")
    return tmp_path / "test.db"


@pytest.fixture
def restore_http_client():
    import proxy

    saved = proxy._http_client
    proxy.set_http_client(None)
    yield
    proxy.set_http_client(saved)


@pytest.fixture
def events():
    import model_events

    captured: list = []
    previous = model_events._sink
    model_events.set_sink(captured.append)
    try:
        yield captured
    finally:
        model_events.set_sink(previous)


@pytest.fixture
def queue_settings(monkeypatch):
    from config import settings

    monkeypatch.setattr(settings, "capacity_queue_enabled", True)
    monkeypatch.setattr(settings, "capacity_queue_timeout_seconds", 5)
    monkeypatch.setattr(settings, "capacity_queue_max_waiters", 10)

# Valeurs minimales pour que `from gateway.config import settings` ne tente pas
# de joindre des fichiers de prod inexistants en environnement de test.
os.environ.setdefault("INTERNAL_API_KEY", "test-internal-key-at-least-32-chars-long")
os.environ.setdefault("ADMIN_SECRET", "test-admin-secret-at-least-32-chars-long")
os.environ.setdefault("AGENT_SECRET", "test-agent-secret-at-least-32-chars-long")
os.environ.setdefault("DB_PATH", ":memory:")
os.environ.setdefault("LOG_DIR", str(PROJECT_ROOT / "tests" / "_logs"))
os.environ.setdefault("MODELS_CONFIG_PATH", str(PROJECT_ROOT / "models.yaml"))


#: Variables exportées par le lanceur `evaruntime` (cli-shim-lib.sh).
SHIM_VARIABLES = (
    "EVARUNTIME_HOME", "EVARUNTIME_ENV_FILE", "EVARUNTIME_SRC",
    "EVARUNTIME_PLATFORM", "EVARUNTIME_SERVICE_USER",
)


@pytest.fixture(autouse=True)
def _no_shim(monkeypatch):
    """Un poste où le lanceur est installé ne doit pas changer le résultat."""
    for name in SHIM_VARIABLES:
        monkeypatch.delenv(name, raising=False)


@pytest.fixture(autouse=True)
def _reset_last_used_debounce():
    """
    La table anti-rebond de `last_used` (auth.py) est un état de processus,
    alors que chaque base de test recommence ses `key_id` à 1 : sans remise à
    zéro, un test hériterait des écritures « récentes » d'un autre.
    """
    yield
    auth = sys.modules.get("auth")
    if auth is not None:
        auth._last_used_written.clear()
    # Même raison pour les totaux de quota en mémoire : les `user_id` de
    # chaque base de test recommencent à 1.
    database = sys.modules.get("database")
    if database is not None:
        database.reset_quota_cache()
    # Compteurs de trafic et refus en attente : un test ne doit ni hériter de
    # ceux d'un autre, ni les verser dans sa propre base.
    live_stats = sys.modules.get("live_stats")
    if live_stats is not None:
        live_stats.reset()
