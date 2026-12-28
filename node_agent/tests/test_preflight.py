"""
Tests du préflight de déploiement node-agent et des certificats TLS.

Regroupe test_preflight, test_preflight_cert_expiry, test_preflight_tls et
test_agent_secret_rotation :

- préflight des fichiers runtime, version du binaire, CLI sensible aux réglages ;
- expiration des certificats (avertissement, jamais erreur) ;
- sonde de santé contre de vraies poignées de main TLS (CLU-104) ;
- rotation d'AGENT_SECRET via AGENT_SECRET_NEXT sans coupure (SEC-023).

Les tests qui nécessitent le binaire `openssl` portent `@needs_openssl` ; les
autres ne sont jamais sautés, même sans openssl installé.
"""
from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
import ssl
import subprocess
import sys
import threading
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

import main
import preflight
from config import AgentSettings
from helpers import (
    FakeServerManager,
    _CA_EXTENSIONS,
    _LEAF_EXTENSIONS,
    _concat,
    _issued,
    _reset_fake_manager_failures,  # noqa: F401 — fixture autouse
    _self_signed,
    _self_signed_sans_key_identifier,
)
from preflight import (
    load_settings_file,
    local_health_url,
    validate_runtime_files,
    validate_runtime_version,
    validate_sensitive_file,
)

needs_openssl = pytest.mark.skipif(
    shutil.which("openssl") is None, reason="binaire openssl requis"
)

_SECRET = "a" * 32


# ── Préflight ────────────────────────────────────────────────────────────────

def test_preflight_accepts_complete_runtime(tmp_path):
    binary = tmp_path / "llama-server"
    binary.write_text(
        "#!/bin/sh\necho 'version: 7000 (a1b2c3d)'\n",
        encoding="utf-8",
    )
    binary.chmod(0o750)
    cert = tmp_path / "agent.crt"
    key = tmp_path / "agent.key"
    cert.write_text("test-cert", encoding="utf-8")
    key.write_text("test-key", encoding="utf-8")
    key.chmod(0o640)
    models = tmp_path / "models"
    models.mkdir()

    configured = AgentSettings(
        _env_file=None,
        agent_secret="a" * 32,
        internal_api_key="b" * 32,
        llama_server_bin=binary,
        agent_tls_cert=cert,
        agent_tls_key=key,
        allowed_model_dirs=str(models),
        llama_server_min_build=6000,
    )

    assert validate_runtime_files(configured) == []
    assert asyncio.run(validate_runtime_version(configured)) == []


def test_check_local_health_epingle_le_certificat_et_ignore_les_proxies(
    monkeypatch, tmp_path
):
    """
    La sonde porte AGENT_SECRET : elle doit vérifier le certificat épinglé et
    ne jamais passer par HTTPS_PROXY (httpx route aussi 127.0.0.1/::1).
    """
    cert = tmp_path / "agent.crt"
    key = tmp_path / "agent.key"
    cert.write_text("certificat", encoding="utf-8")
    key.write_text("cle", encoding="utf-8")
    key.chmod(0o640)
    configured = AgentSettings(
        _env_file=None,
        agent_secret="a" * 32,
        internal_api_key="b" * 32,
        agent_tls_cert=cert,
        agent_tls_key=key,
        allowed_model_dirs="/models",
    )

    captured: dict = {}
    seen: dict = {}

    class FakeContext:
        check_hostname = True
        verify_flags = preflight.ssl.VerifyFlags(0)

    class FakeResponse:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict:
            return {"status": "ok", "loaded_model_ids": []}

    class FakeClient:
        def __init__(self, **kwargs) -> None:
            captured.update(kwargs)

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args) -> bool:
            return False

        async def get(self, url: str, headers: dict | None = None):
            captured["url"] = url
            captured["headers"] = headers
            return FakeResponse()

    def fake_context(*, cafile: str):
        seen["cafile"] = cafile
        return FakeContext()

    monkeypatch.setattr(preflight.ssl, "create_default_context", fake_context)
    monkeypatch.setattr(preflight.httpx, "AsyncClient", FakeClient)

    asyncio.run(preflight.check_local_health(configured, 1.0))

    assert captured["trust_env"] is False
    assert captured["verify"].check_hostname is False
    assert seen["cafile"] == str(cert)
    assert captured["headers"] == {"Authorization": f"Bearer {configured.agent_secret}"}


def test_preflight_requires_positive_minimum_build(tmp_path):
    binary = tmp_path / "llama-server"
    binary.write_text("#!/bin/sh\necho 'version: 7000 (a1b2c3d)'\n", encoding="utf-8")
    binary.chmod(0o750)
    configured = AgentSettings(
        _env_file=None,
        llama_server_bin=binary,
        llama_server_min_build=0,
    )

    errors = asyncio.run(validate_runtime_version(configured))

    assert len(errors) == 1
    assert "strictement positif" in errors[0]


def test_preflight_rejects_runtime_below_minimum_build(tmp_path):
    binary = tmp_path / "llama-server"
    binary.write_text("#!/bin/sh\necho 'version: 5999 (a1b2c3d)'\n", encoding="utf-8")
    binary.chmod(0o750)
    configured = AgentSettings(
        _env_file=None,
        llama_server_bin=binary,
        llama_server_min_build=6000,
    )

    errors = asyncio.run(validate_runtime_version(configured))

    assert len(errors) == 1
    assert "inférieure au build minimal 6000" in errors[0]


def test_preflight_reports_missing_binary_tls_and_model_dir(tmp_path):
    configured = AgentSettings(
        _env_file=None,
        agent_secret="a" * 32,
        internal_api_key="b" * 32,
        llama_server_bin=tmp_path / "missing-llama",
        agent_tls_cert=tmp_path / "missing.crt",
        agent_tls_key=tmp_path / "missing.key",
        allowed_model_dirs=str(tmp_path / "missing-models"),
    )

    errors = validate_runtime_files(configured)
    assert any("llama-server introuvable" in error for error in errors)
    assert any("certificat TLS introuvable" in error for error in errors)
    assert any("clé TLS introuvable" in error for error in errors)
    assert any("répertoire de modèles introuvable" in error for error in errors)


def test_environment_file_is_not_overridden_by_calling_shell(tmp_path, monkeypatch):
    env_file = tmp_path / "agent.env"
    env_file.write_text(
        "NODE_ID=node-from-file\n"
        f"AGENT_SECRET={'a' * 32}\n"
        f"INTERNAL_API_KEY={'b' * 32}\n"
        "ALLOWED_MODEL_DIRS=/models,/srv/gguf\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("NODE_ID", "ambient-shell-value")

    configured = load_settings_file(env_file)

    assert configured.node_id == "node-from-file"
    assert configured.allowed_model_dirs_list() == ["/models", "/srv/gguf"]


def test_preflight_cli_ignores_invalid_ambient_settings(tmp_path):
    models = tmp_path / "models"
    models.mkdir()
    cert = tmp_path / "agent.crt"
    key = tmp_path / "agent.key"
    cert.write_text("cert", encoding="utf-8")
    key.write_text("key", encoding="utf-8")
    key.chmod(0o640)
    binary = tmp_path / "llama-server"
    binary.write_text(
        "#!/bin/sh\necho 'version: 7000 (a1b2c3d)'\n",
        encoding="utf-8",
    )
    binary.chmod(0o750)
    env_file = tmp_path / "agent.env"
    env_file.write_text(
        "NODE_ID=node-from-file\n"
        f"AGENT_SECRET={'a' * 32}\n"
        f"INTERNAL_API_KEY={'b' * 32}\n"
        f"LLAMA_SERVER_BIN={binary}\n"
        "LLAMA_SERVER_MIN_BUILD=6000\n"
        f"AGENT_TLS_CERT={cert}\n"
        f"AGENT_TLS_KEY={key}\n"
        f"ALLOWED_MODEL_DIRS={models}\n",
        encoding="utf-8",
    )
    env_file.chmod(0o640)
    process_env = os.environ.copy()
    process_env["AGENT_PORT"] = "valeur-ambiante-invalide"

    completed = subprocess.run(
        [sys.executable, "preflight.py", "--env", str(env_file)],
        cwd=str(Path(__file__).resolve().parents[1]),
        env=process_env,
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert "node-from-file" in completed.stdout


def test_sensitive_files_reject_world_readable_and_group_writable(tmp_path):
    secret_file = tmp_path / "secret"
    secret_file.write_text("secret", encoding="utf-8")

    secret_file.chmod(0o644)
    assert "permissions trop ouvertes" in validate_sensitive_file(secret_file, "secret")[0]

    secret_file.chmod(0o660)
    assert "permissions trop ouvertes" in validate_sensitive_file(secret_file, "secret")[0]

    secret_file.chmod(0o640)
    assert validate_sensitive_file(secret_file, "secret") == []


def test_local_health_url_handles_wildcard_and_ipv6():
    assert local_health_url(AgentSettings(_env_file=None, agent_host="0.0.0.0")) == (
        "https://127.0.0.1:9443/agent/health"
    )
    assert local_health_url(AgentSettings(_env_file=None, agent_host="::")) == (
        "https://[::1]:9443/agent/health"
    )


# ── Expiration des certificats ───────────────────────────────────────────────

def _cert(directory: Path, days: int) -> tuple[Path, Path]:
    cert, key = directory / "agent.crt", directory / "agent.key"
    subprocess.run(
        ["openssl", "req", "-x509", "-newkey", "rsa:2048", "-sha256",
         "-days", str(days), "-nodes", "-keyout", key, "-out", cert,
         "-subj", "/CN=gpu-node-a"],
        check=True, capture_output=True,
    )
    key.chmod(0o600)
    return cert, key


def _expiry_settings(tmp_path: Path, cert: Path, key: Path) -> AgentSettings:
    binary = tmp_path / "llama-server"
    binary.write_text("#!/bin/sh\n", encoding="utf-8")
    binary.chmod(0o750)
    models = tmp_path / "models"
    models.mkdir(exist_ok=True)
    return AgentSettings(
        _env_file=None, agent_secret="a" * 32, internal_api_key="b" * 32,
        llama_server_bin=binary, agent_tls_cert=cert, agent_tls_key=key,
        allowed_model_dirs=str(models),
    )


@needs_openssl
def test_not_after_is_read_from_a_real_certificate(tmp_path):
    cert, _ = _cert(tmp_path, 10)
    not_after = preflight.certificate_not_after(cert)
    expected = datetime.now(timezone.utc) + timedelta(days=10)
    assert abs((not_after - expected).total_seconds()) < 120


@needs_openssl
def test_generalized_time_not_after_is_read(tmp_path):
    cert, _ = _cert(tmp_path, 12000)  # au-delà de 2050 : GeneralizedTime
    not_after = preflight.certificate_not_after(cert)
    assert not_after is not None and not_after.year >= 2050


@needs_openssl
def test_first_certificate_of_a_bundle_wins(tmp_path):
    first_dir, second_dir = tmp_path / "a", tmp_path / "b"
    first_dir.mkdir()
    second_dir.mkdir()
    first, _ = _cert(first_dir, 10)
    second, _ = _cert(second_dir, 400)
    bundle = tmp_path / "bundle.pem"
    bundle.write_text(
        first.read_text(encoding="utf-8") + second.read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    expected = preflight.certificate_not_after(first)
    assert preflight.certificate_not_after(bundle) == expected
    assert expected != preflight.certificate_not_after(second)


@needs_openssl
def test_expiry_is_never_an_error_of_validate_runtime_files(tmp_path, monkeypatch):
    cert, key = _cert(tmp_path, 1)
    configured = _expiry_settings(tmp_path, cert, key)
    monkeypatch.setattr(
        preflight, "_utcnow",
        lambda: datetime.now(timezone.utc) + timedelta(days=3),
    )
    assert preflight.validate_runtime_files(configured) == []


@needs_openssl
def test_warnings_by_remaining_days(tmp_path):
    now = datetime.now(timezone.utc)
    cases = {400: False, 10: True}
    for days, expect_warning in cases.items():
        directory = tmp_path / str(days)
        directory.mkdir()
        cert, _ = _cert(directory, days)
        warnings = preflight.certificate_warnings(cert, now=now)
        assert bool(warnings) is expect_warning, (days, warnings)
        if expect_warning:
            assert "expire le" in warnings[0] and "jour" in warnings[0]
            assert str(cert) not in warnings[0]
    cert, _ = _cert(tmp_path, 1)
    expired = preflight.certificate_warnings(cert, now=now + timedelta(days=3))
    assert len(expired) == 1 and "expiré" in expired[0]
    assert preflight.certificate_warnings(tmp_path / "absent.crt", now=now) == []


def _run_main(monkeypatch, tmp_path, cert, key, capsys):
    binary = tmp_path / "llama-server"
    binary.write_text("#!/bin/sh\necho 'version: 7000 (a1b2c3d)'\n", encoding="utf-8")
    binary.chmod(0o750)
    models = tmp_path / "models"
    models.mkdir(exist_ok=True)
    env = tmp_path / "agent.env"
    env.write_text("X=1\n", encoding="utf-8")
    env.chmod(0o600)
    configured = AgentSettings(
        _env_file=None, agent_secret="a" * 32, internal_api_key="b" * 32,
        llama_server_bin=binary, llama_server_min_build=6000,
        agent_tls_cert=cert, agent_tls_key=key, allowed_model_dirs=str(models),
    )
    monkeypatch.setattr(preflight, "load_settings_file", lambda _p: configured)
    monkeypatch.setattr("sys.argv", ["preflight", "--env", str(env)])
    code = preflight.main()
    return code, capsys.readouterr().out


@needs_openssl
def test_main_expired_certificate_warns_without_failing(tmp_path, monkeypatch, capsys):
    good = tmp_path / "good"
    good.mkdir()
    gcert, gkey = _cert(good, 400)
    # Contrôle positif : certificat valide → succès sans avertissement.
    code, out = _run_main(monkeypatch, tmp_path, gcert, gkey, capsys)
    assert code == 0 and "[AVERTISSEMENT]" not in out
    cert, key = _cert(tmp_path, 1)
    monkeypatch.setattr(
        preflight, "_utcnow",
        lambda: datetime.now(timezone.utc) + timedelta(days=3),
    )
    code, out = _run_main(monkeypatch, tmp_path, cert, key, capsys)
    assert code == 0
    assert "[AVERTISSEMENT]" in out and "expiré" in out
    assert "[OK]" in out


def test_unparsable_certificate_is_ignored_here(tmp_path):
    cert, key = tmp_path / "agent.crt", tmp_path / "agent.key"
    cert.write_text("test-cert", encoding="utf-8")
    key.write_text("k", encoding="utf-8")
    key.chmod(0o600)
    assert preflight.certificate_not_after(cert) is None


# ── CLU-104 : poignées de main TLS réelles ───────────────────────────────────

@pytest.fixture
def pki(tmp_path) -> dict[str, tuple[Path, Path]]:
    """Formes de certificat qu'un AGENT_TLS_CERT peut prendre sur un nœud."""
    root = _self_signed(tmp_path, "root")
    intermediate = _issued(tmp_path, "intermediate", root, _CA_EXTENSIONS)
    leaf = _issued(tmp_path, "leaf", root, _LEAF_EXTENSIONS)
    chained = _issued(tmp_path, "chained", intermediate, _LEAF_EXTENSIONS)
    return {
        "auto-signe": _self_signed(tmp_path, "self"),
        "auto-signe-sans-identifiant": _self_signed_sans_key_identifier(tmp_path, "legacy"),
        "ac-feuille-seule": leaf,
        "ac-fullchain-avec-racine": (_concat(tmp_path / "full.crt", leaf[0], root[0]), leaf[1]),
        "ac-fullchain-sans-racine": (
            _concat(tmp_path / "partial.crt", chained[0], intermediate[0]), chained[1],
        ),
        "autre-serveur": _self_signed(tmp_path, "other"),
    }


class _Health(BaseHTTPRequestHandler):
    authorizations: list[str | None] = []

    def do_GET(self) -> None:  # noqa: N802 — nom imposé par http.server
        type(self).authorizations.append(self.headers.get("Authorization"))
        payload = json.dumps({"status": "ok", "loaded_model_ids": []}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *args) -> None:
        return None


@pytest.fixture
def serve():
    """Démarre un serveur HTTPS réel sur le loopback avec le certificat donné."""
    servers: list[ThreadingHTTPServer] = []

    def _start(cert: Path, key: Path) -> int:
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.load_cert_chain(str(cert), str(key))
        server = ThreadingHTTPServer(("127.0.0.1", 0), _Health)
        server.socket = context.wrap_socket(server.socket, server_side=True)
        # Une poignée de main refusée par le client ne doit pas bruiter le test.
        server.handle_error = lambda *args: None
        threading.Thread(target=server.serve_forever, daemon=True).start()
        servers.append(server)
        return server.server_address[1]

    _Health.authorizations = []
    yield _start
    for server in servers:
        server.shutdown()
        server.server_close()


def _tls_settings(cert: Path, key: Path, port: int) -> AgentSettings:
    key.chmod(0o640)
    return AgentSettings(
        _env_file=None,
        agent_secret=_SECRET,
        internal_api_key="b" * 32,
        agent_host="127.0.0.1",
        agent_port=port,
        agent_tls_cert=cert,
        agent_tls_key=key,
        allowed_model_dirs="/models",
    )


@needs_openssl
@pytest.mark.parametrize("forme", [
    "auto-signe",
    "auto-signe-sans-identifiant",
    "ac-feuille-seule",
    "ac-fullchain-avec-racine",
    "ac-fullchain-sans-racine",
])
def test_la_sonde_accepte_toute_forme_de_certificat_du_noeud(pki, serve, forme):
    cert, key = pki[forme]
    port = serve(cert, key)

    asyncio.run(preflight.check_local_health(_tls_settings(cert, key, port), 5.0))

    assert _Health.authorizations == [f"Bearer {_SECRET}"]


@needs_openssl
def test_la_sonde_refuse_un_autre_serveur_et_ne_lui_livre_pas_le_secret(pki, serve):
    """
    Contrôle négatif : un processus qui occupe le port avec un autre certificat ne
    doit recevoir ni réponse acceptée ni AGENT_SECRET. Sans lui, une sonde
    redevenue `verify=False` passerait tous les cas ci-dessus.
    """
    cert, key = pki["auto-signe"]
    port = serve(*pki["autre-serveur"])

    with pytest.raises(httpx.ConnectError, match="CERTIFICATE_VERIFY_FAILED"):
        asyncio.run(preflight.check_local_health(_tls_settings(cert, key, port), 5.0))

    assert _Health.authorizations == []


# ── SEC-023 : rotation d'AGENT_SECRET sans coupure ───────────────────────────

CURRENT = "courant-0123456789abcdefghijklmnopqrstuv"
NEXT = "suivant-0123456789abcdefghijklmnopqrstuv"
AGENT_DIR = Path(__file__).resolve().parents[1]


def make_settings(**overrides) -> AgentSettings:
    values = {
        "agent_secret": CURRENT,
        "internal_api_key": "b" * 32,
        "allowed_model_dirs": "/models",
    }
    values.update(overrides)
    return AgentSettings(_env_file=None, **values)


@pytest.fixture
def rotating(monkeypatch):
    monkeypatch.setattr(main.settings, "agent_secret", CURRENT)
    monkeypatch.setattr(main.settings, "agent_secret_next", NEXT)


class TestAcceptance:
    def test_current_and_next_secrets_are_both_accepted(self, rotating):
        assert main._agent_secret_error(CURRENT) is None
        assert main._agent_secret_error(NEXT) is None
        assert main._agent_secret_error("x" * len(CURRENT)) == (
            401, "Agent secret invalide."
        )

    def test_without_next_secret_only_the_current_one_is_accepted(self, monkeypatch):
        monkeypatch.setattr(main.settings, "agent_secret", CURRENT)
        monkeypatch.setattr(main.settings, "agent_secret_next", "")
        assert main._agent_secret_error(CURRENT) is None
        assert main._agent_secret_error(NEXT) is not None
        # Un secret suivant vide ne doit jamais faire accepter un jeton vide.
        assert main._agent_secret_error("") is not None

    def test_placeholder_next_secret_is_never_accepted(self, monkeypatch):
        placeholder = "CHANGE_ME_NEXT_SECRET_PLACEHOLDER_0123456789"
        monkeypatch.setattr(main.settings, "agent_secret", CURRENT)
        monkeypatch.setattr(main.settings, "agent_secret_next", placeholder)
        assert main._agent_secret_error(placeholder) is not None
        assert main._agent_secret_error(CURRENT) is None  # contrôle positif

    def test_both_secrets_are_always_compared(self, rotating, monkeypatch):
        """
        Pas de court-circuit : la durée du contrôle ne doit pas révéler lequel
        des deux secrets a été présenté (ni qu'un secret suivant existe).
        """
        calls: list[tuple[bytes, bytes]] = []
        real = main.secrets.compare_digest

        def counting(a, b):
            calls.append((a, b))
            return real(a, b)

        monkeypatch.setattr(main.secrets, "compare_digest", counting)
        for token in (CURRENT, NEXT, "faux"):
            calls.clear()
            main._agent_secret_error(token)
            assert len(calls) == 2, token
            assert {b for _, b in calls} == {CURRENT.encode(), NEXT.encode()}

    def test_http_requests_accept_the_next_secret(self, rotating, monkeypatch):
        """Middleware ASGI ET dépendance FastAPI passent par le même contrôle."""
        monkeypatch.setattr(main, "ServerManager", FakeServerManager)
        monkeypatch.setattr(main.settings, "internal_api_key", "b" * 32)
        with TestClient(main.app) as client:
            by_next = client.get(
                "/agent/health", headers={"Authorization": f"Bearer {NEXT}"}
            )
            by_current = client.get(
                "/agent/health", headers={"Authorization": f"Bearer {CURRENT}"}
            )
            wrong = client.get(
                "/agent/health", headers={"Authorization": "Bearer " + "z" * 40}
            )
        assert by_next.status_code == 200
        assert by_current.status_code == 200
        assert wrong.status_code == 401


class TestValidation:
    def test_absent_next_secret_is_valid(self):
        make_settings().validate_runtime_security()

    def test_strong_distinct_next_secret_is_valid(self):
        make_settings(agent_secret_next=NEXT).validate_runtime_security()

    @pytest.mark.parametrize(
        "value",
        [
            "trop-court",
            "CHANGE_ME_GENERATE_A_RANDOM_SECRET_OF_AT_LEAST_32_CHARS",
            CURRENT,
        ],
        ids=["court", "placeholder", "identique-au-courant"],
    )
    def test_weak_or_useless_next_secret_is_refused(self, value):
        with pytest.raises(RuntimeError, match="AGENT_SECRET_NEXT") as exc:
            make_settings(agent_secret_next=value).validate_runtime_security()
        # Le message d'erreur (journal, sortie du préflight) ne cite jamais le secret.
        assert value not in str(exc.value)

    def test_preflight_reports_a_short_next_secret_without_printing_it(self, tmp_path):
        env = tmp_path / "env"
        short = "suivant-trop-court"
        env.write_text(
            "\n".join(
                [
                    f"AGENT_SECRET={CURRENT}",
                    f"AGENT_SECRET_NEXT={short}",
                    "INTERNAL_API_KEY=" + "b" * 32,
                    "ALLOWED_MODEL_DIRS=/models",
                    "LLAMA_SERVER_MIN_BUILD=1",
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        env.chmod(0o600)
        configured = load_settings_file(env)
        assert configured.agent_secret_next == short
        assert any("AGENT_SECRET_NEXT" in error for error in validate_runtime_files(configured))

        result = subprocess.run(
            [sys.executable, str(AGENT_DIR / "preflight.py"), "--env", str(env)],
            capture_output=True,
            text=True,
            env={k: v for k, v in os.environ.items() if not k.startswith("AGENT_")},
        )
        assert result.returncode == 1
        assert "AGENT_SECRET_NEXT" in result.stdout
        assert short not in result.stdout + result.stderr
        assert CURRENT not in result.stdout + result.stderr


# ── Revue : preuve que l'agent en service accepte VRAIMENT le secret suivant ─
# Un agent antérieur à SEC-023 ignore AGENT_SECRET_NEXT (extra="ignore") : sans
# vérification positive, la gateway basculerait (étape 3) vers un secret que ce
# nœud refuse, et le nœud tomberait `offline`.

DEPLOYMENT_DOC = AGENT_DIR.parent / "docs" / "deployment.md"


class _RunningAgent(BaseHTTPRequestHandler):
    """/agent/health d'un agent en service : 200 pour les jetons acceptés, sinon 401."""

    accepted: set[str] = set()
    seen: list[str | None] = []

    def do_GET(self) -> None:  # noqa: N802 — nom imposé par http.server
        cls = type(self)
        authorization = self.headers.get("Authorization")
        cls.seen.append(authorization)
        token = (authorization or "").removeprefix("Bearer ")
        if token not in cls.accepted:
            self.send_response(401)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        payload = json.dumps({"status": "ok", "loaded_model_ids": []}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *args) -> None:
        return None


@pytest.fixture
def running_agent(tmp_path):
    """Agent HTTPS simulé + EnvironmentFile complet qui le désigne."""
    cert, key = _self_signed(tmp_path, "agent")
    key.chmod(0o640)
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(str(cert), str(key))
    server = ThreadingHTTPServer(("127.0.0.1", 0), _RunningAgent)
    server.socket = context.wrap_socket(server.socket, server_side=True)
    server.handle_error = lambda *args: None
    threading.Thread(target=server.serve_forever, daemon=True).start()
    _RunningAgent.accepted = {CURRENT}
    _RunningAgent.seen = []

    models = tmp_path / "models"
    models.mkdir()
    binary = tmp_path / "llama-server"
    binary.write_text("#!/bin/sh\necho 'version: 7000 (a1b2c3d)'\n", encoding="utf-8")
    binary.chmod(0o750)

    def write_env(*, next_secret: str | None) -> Path:
        env = tmp_path / "agent.env"
        lines = [
            f"AGENT_SECRET={CURRENT}",
            "INTERNAL_API_KEY=" + "b" * 32,
            f"LLAMA_SERVER_BIN={binary}",
            "LLAMA_SERVER_MIN_BUILD=6000",
            "AGENT_HOST=127.0.0.1",
            f"AGENT_PORT={server.server_address[1]}",
            f"AGENT_TLS_CERT={cert}",
            f"AGENT_TLS_KEY={key}",
            f"ALLOWED_MODEL_DIRS={models}",
        ]
        if next_secret is not None:
            lines.append(f"AGENT_SECRET_NEXT={next_secret}")
        env.write_text("\n".join(lines) + "\n", encoding="utf-8")
        env.chmod(0o600)
        return env

    yield write_env
    server.shutdown()
    server.server_close()


def _preflight(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "preflight.py", *args],
        cwd=str(AGENT_DIR),
        env={k: v for k, v in os.environ.items() if not k.startswith("AGENT_")},
        capture_output=True,
        text=True,
        check=False,
    )


@needs_openssl
class TestNextSecretProof:
    def test_agent_accepting_next_passes(self, running_agent):
        _RunningAgent.accepted = {CURRENT, NEXT}
        env = running_agent(next_secret=NEXT)
        result = _preflight("--env", str(env), "--check-health", "--use-next-secret")
        assert result.returncode == 0, result.stdout + result.stderr
        # Contrôle positif : c'est bien le secret SUIVANT qui a été présenté.
        assert _RunningAgent.seen == [f"Bearer {NEXT}"]
        assert NEXT not in result.stdout + result.stderr

    def test_agent_ignoring_next_fails(self, running_agent):
        """Agent pré-SEC-023 (ou pas redémarré) : seul le secret courant passe."""
        env = running_agent(next_secret=NEXT)
        result = _preflight("--env", str(env), "--check-health", "--use-next-secret")
        assert result.returncode == 1
        assert "AGENT_SECRET_NEXT" in result.stdout
        assert _RunningAgent.seen == [f"Bearer {NEXT}"]
        assert NEXT not in result.stdout + result.stderr
        assert CURRENT not in result.stdout + result.stderr

    def test_missing_next_secret_fails_without_probing(self, running_agent):
        env = running_agent(next_secret=None)
        result = _preflight("--env", str(env), "--check-health", "--use-next-secret")
        assert result.returncode == 1
        assert "AGENT_SECRET_NEXT" in result.stdout
        assert _RunningAgent.seen == []

    def test_plain_health_check_still_uses_the_current_secret(self, running_agent):
        env = running_agent(next_secret=NEXT)
        result = _preflight("--env", str(env), "--check-health")
        assert result.returncode == 0, result.stdout + result.stderr
        assert _RunningAgent.seen == [f"Bearer {CURRENT}"]

    def test_option_requires_check_health(self, running_agent):
        env = running_agent(next_secret=NEXT)
        result = _preflight("--env", str(env), "--use-next-secret")
        assert result.returncode == 2
        assert "exige --check-health" in result.stderr
        assert "unrecognized arguments" not in result.stderr


def _documented_append_command() -> str:
    """La commande d'ajout d'AGENT_SECRET_NEXT telle que documentée (étape 2)."""
    text = DEPLOYMENT_DOC.read_text(encoding="utf-8")
    matches = [
        line.strip() for line in text.splitlines()
        if "AGENT_SECRET_NEXT=" in line and ">>" in line
    ]
    assert len(matches) == 1, matches
    return re.sub(r"^sudo\s+", "", matches[0])


@pytest.mark.parametrize("trailing_newline", [True, False])
def test_documented_append_never_glues_onto_the_last_line(tmp_path, trailing_newline):
    """
    Un EnvironmentFile dont la dernière ligne n'a pas de fin de ligne devenait
    `ALLOWED_MODEL_DIRS=/modelsAGENT_SECRET_NEXT=…` : réglage cassé, secret
    jamais défini. Exécute la commande documentée elle-même.
    """
    env = tmp_path / "env"
    env.write_text(
        "AGENT_SECRET=x\nALLOWED_MODEL_DIRS=/models" + ("\n" if trailing_newline else ""),
        encoding="utf-8",
    )
    secret_file = tmp_path / "next"
    secret_file.write_text(NEXT + "\n", encoding="utf-8")
    command = (
        _documented_append_command()
        .replace("/root/evaruntime-agent-secret.next", str(secret_file))
        .replace("/etc/llm-gateway-agent/env", str(env))
    )
    # Contrôle positif : la substitution a bien eu lieu.
    assert str(env) in command and str(secret_file) in command
    subprocess.run(["sh", "-c", command.removeprefix("sh -c ").strip("'")], check=True)
    lines = env.read_text(encoding="utf-8").splitlines()
    assert "ALLOWED_MODEL_DIRS=/models" in lines
    assert f"AGENT_SECRET_NEXT={NEXT}" in lines
    assert env.read_text(encoding="utf-8").endswith("\n")
