"""Préflight : un certificat TLS expiré est une erreur (nœud hors ligne sinon)."""
from __future__ import annotations

import shutil
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

import preflight
from config import AgentSettings

pytestmark = pytest.mark.skipif(
    shutil.which("openssl") is None, reason="binaire openssl requis"
)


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


def _settings(tmp_path: Path, cert: Path, key: Path) -> AgentSettings:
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


def test_not_after_is_read_from_a_real_certificate(tmp_path):
    cert, _ = _cert(tmp_path, 10)
    not_after = preflight.certificate_not_after(cert)
    expected = datetime.now(timezone.utc) + timedelta(days=10)
    assert abs((not_after - expected).total_seconds()) < 120


def test_generalized_time_not_after_is_read(tmp_path):
    cert, _ = _cert(tmp_path, 12000)  # au-delà de 2050 : GeneralizedTime
    not_after = preflight.certificate_not_after(cert)
    assert not_after is not None and not_after.year >= 2050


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


def test_expiry_is_never_an_error_of_validate_runtime_files(tmp_path, monkeypatch):
    cert, key = _cert(tmp_path, 1)
    configured = _settings(tmp_path, cert, key)
    monkeypatch.setattr(
        preflight, "_utcnow",
        lambda: datetime.now(timezone.utc) + timedelta(days=3),
    )
    assert preflight.validate_runtime_files(configured) == []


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
