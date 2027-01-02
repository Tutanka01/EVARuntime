"""
Politique de déploiement node-agent : unité systemd, scripts et installeur.

Regroupe test_agent_unit_policy (OPS-032 : start-limit explicite, OOMPolicy),
test_deploy_start_limit (COR-017 : reset-failed avant chaque start, échec de
rollback signalé comme indisponibilité) et test_install_agent_policy (runtime
canonique et plancher de build attesté).
"""
from __future__ import annotations

import configparser
import re
import subprocess
from pathlib import Path

import pytest
from config import AgentSettings

ROOT = Path(__file__).resolve().parents[1]
AGENT_DIR = ROOT
DEPLOY_DIR = ROOT / "deploy"
UNIT = DEPLOY_DIR / "llm-gateway-agent.service"
UPDATE_SCRIPT = DEPLOY_DIR / "update-agent.sh"
INSTALLER = DEPLOY_DIR / "install-agent.sh"
CANONICAL_BINARY = Path("/opt/llama.cpp/current/llama-server")


# ── Politique de l'unité ─────────────────────────────────────────────────────

def _sections() -> dict[str, dict[str, str]]:
    """Lit l'unité section par section (clé → dernière valeur)."""
    parser = configparser.RawConfigParser(strict=False, interpolation=None)
    parser.optionxform = str  # systemd est sensible à la casse
    # Les continuations `\` d'ExecStart ne sont pas du INI : les replier.
    text = re.sub(r"\\\n\s*", " ", UNIT.read_text(encoding="utf-8"))
    parser.read_string(text)
    return {name: dict(parser.items(name)) for name in parser.sections()}


def test_restart_policy_is_seen_in_service():
    """Contrôle positif : le parseur voit bien les directives de [Service]."""
    sections = _sections()
    assert sections["Service"]["Restart"] == "on-failure"
    assert sections["Service"]["KillMode"] == "control-group"


def test_start_limit_is_explicit_and_in_unit_section():
    sections = _sections()
    unit = sections["Unit"]
    # 10 essais sur 5 min : une panne transitoire au démarrage (montage tardif,
    # GPU pas encore prêt) se rétablit seule ; 60 s / 3 laissait l'unité
    # `failed` après ~15 s. Une erreur persistante finit tout de même `failed`.
    assert unit.get("StartLimitIntervalSec") == "300"
    assert unit.get("StartLimitBurst") == "10"
    # Restart=on-failure toutes les 5 s doit tenir dans la fenêtre : sinon le
    # burst ne serait jamais atteint et la boucle de crash continuerait.
    restart_sec = int(sections["Service"]["RestartSec"].rstrip("s"))
    assert restart_sec * 10 < 300
    for misplaced in ("StartLimitIntervalSec", "StartLimitBurst", "StartLimitInterval"):
        assert misplaced not in sections["Service"], misplaced


def test_oom_kill_of_one_llama_server_does_not_stop_the_agent():
    sections = _sections()
    assert sections["Service"]["OOMPolicy"] == "continue"
    text = UNIT.read_text(encoding="utf-8")
    # La justification doit désigner le code qui assure le constat du crash.
    assert "reap_crashed" in text
    assert "_is_dead" in text


# ── Scripts de déploiement et start-limit ────────────────────────────────────

START_RE = re.compile(r"^\s*systemctl\s+start\b")
RESET_RE = re.compile(r"^\s*systemctl\s+reset-failed\b")

# Fenêtre de lignes amont dans laquelle le reset-failed doit apparaître. Assez
# large pour tolérer un commentaire explicatif, assez étroite pour qu'un
# reset-failed d'un autre bloc ne compte pas.
LOOKBEHIND = 8


def _scripts() -> list[Path]:
    return sorted(DEPLOY_DIR.glob("*.sh"))


def test_deploy_scripts_are_discoverable() -> None:
    """Contrôle positif : sans script trouvé, tout ce qui suit serait inerte."""
    names = {path.name for path in _scripts()}
    assert {"install-agent.sh", "update-agent.sh"} <= names, names


@pytest.mark.parametrize("script", _scripts(), ids=lambda path: path.name)
def test_every_systemctl_start_is_preceded_by_reset_failed(script: Path) -> None:
    lines = script.read_text(encoding="utf-8").splitlines()
    starts = [index for index, line in enumerate(lines) if START_RE.match(line)]

    for index in starts:
        window = lines[max(0, index - LOOKBEHIND):index]
        assert any(RESET_RE.match(line) for line in window), (
            f"{script.name}:{index + 1} — `systemctl start` sans "
            f"`systemctl reset-failed` en amont : un service laissé `failed` par "
            f"un incident précédent ne redémarrera pas (start-limit systemd).\n"
            + "\n".join(f"  {line}" for line in window + [lines[index]])
        )


def test_at_least_one_start_is_actually_guarded() -> None:
    """
    Contrôle positif du test précédent : il est paramétré sur des fichiers et
    passerait tout autant si plus aucun `systemctl start` n'existait.
    """
    guarded = 0
    for script in _scripts():
        lines = script.read_text(encoding="utf-8").splitlines()
        for index, line in enumerate(lines):
            if START_RE.match(line) and any(
                RESET_RE.match(previous)
                for previous in lines[max(0, index - LOOKBEHIND):index]
            ):
                guarded += 1
    assert guarded >= 2, (
        "update-agent.sh doit garder au moins deux `systemctl start` "
        f"(bascule et rollback); {guarded} trouvé(s)."
    )


def test_rollback_restart_failure_is_reported_as_an_outage() -> None:
    body = UPDATE_SCRIPT.read_text(encoding="utf-8")

    assert "EXIT_SERVICE_DOWN=9" in body, (
        "update-agent.sh doit exposer un code de sortie distinct pour "
        "l'indisponibilité : un rollback réussi et un nœud à terre ne peuvent "
        "pas sortir avec le même code."
    )
    assert "INDISPONIBILITÉ" in body, (
        "L'échec du redémarrage de rollback doit être signalé comme une "
        "indisponibilité, pas comme un simple avertissement."
    )

    masked = [
        line.strip()
        for line in body.splitlines()
        if START_RE.match(line) and "|| true" in line
    ]
    assert not masked, (
        f"Un `systemctl start` de rollback masque son échec : {masked}"
    )


# ── Installeur et runtime canonique ──────────────────────────────────────────

def test_agent_default_uses_the_canonical_runtime_path() -> None:
    assert AgentSettings().llama_server_bin == CANONICAL_BINARY
    assert f"LLAMA_SERVER_BIN={CANONICAL_BINARY}" in (
        ROOT / "env.example"
    ).read_text(encoding="utf-8")


def test_installer_exposes_and_requires_a_positive_build_floor() -> None:
    help_result = subprocess.run(
        ["bash", str(INSTALLER), "--help"],
        check=False,
        capture_output=True,
        text=True,
    )
    assert help_result.returncode == 0
    assert "--llama-server-bin" in help_result.stdout
    assert "--llama-min-build" in help_result.stdout

    source = INSTALLER.read_text(encoding="utf-8")
    assert 'LLAMA_SERVER_MIN_BUILD="${LLAMA_SERVER_MIN_BUILD:-}"' in source
    assert "(( LLAMA_SERVER_MIN_BUILD > 0 ))" in source
    assert '[[ -x "$LLAMA_SERVER_BIN" ]]' in source
    assert 'gateway/llama_version.py"' in source
    assert "LLAMA_SERVER_MIN_BUILD=$LLAMA_SERVER_MIN_BUILD" in source
