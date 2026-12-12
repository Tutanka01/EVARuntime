"""
OPS-032 (a, b) — politique de redémarrage et d'OOM de l'unité node-agent.

(a) Le start-limit doit être EXPLICITE et dans `[Unit]` : `StartLimitIntervalSec`
    et `StartLimitBurst` y vivent depuis systemd 229 ; dans `[Service]`, seule la
    forme historique `StartLimitInterval` est encore lue. Implicite, il dépend de
    `DefaultStartLimit*` de l'hôte, donc le comportement en boucle de crash change
    d'un nœud à l'autre.
(b) `OOMPolicy=stop` faisait tomber l'agent ENTIER (et tous les modèles du nœud)
    dès que le noyau tuait UN llama-server. L'agent constate lui-même ce crash
    (`_is_dead`, `reap_crashed`) et le noyau rend la VRAM à la sortie du
    processus : `continue` garde les autres modèles en service.
"""
from __future__ import annotations

import configparser
import re
from pathlib import Path

AGENT_DIR = Path(__file__).resolve().parents[1]
UNIT = AGENT_DIR / "deploy" / "llm-gateway-agent.service"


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
