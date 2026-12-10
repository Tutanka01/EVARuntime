"""
Filtre seccomp de llm-gateway.service : une seule exception, mbind(2).

Pourquoi ce test existe
-----------------------
Sur un hôte GB10 (aarch64, build CUDA de llama-server), llama-server appelle
mbind(2) dès qu'un slot passe à un autre prompt. `~@resources` le refusait et le
noyau tuait llama-server par SIGSYS (code -31, `syscall=235` dans
`journalctl -k`) : chaque second benchmark, et toute alternance de
conversations, tuait le modèle. L'exception est limitée à mbind, qui ne touche
que la mémoire de l'appelant ; le reste de @resources reste bloqué.

systemd applique les lignes `SystemCallFilter=` dans l'ordre : la première fixe
le mode (ici liste d'autorisation), une ligne `~` retire des appels, une ligne
sans `~` en rajoute. Une exception placée AVANT `~@resources` est donc retirée
aussitôt : l'ordre fait partie de l'invariant.

Aucun de ces tests ne touche l'hôte.
"""
from __future__ import annotations

from pathlib import Path

LOCAL_UNIT = Path(__file__).resolve().parents[1] / "deploy" / "llm-gateway.service"

# Toute exception au filtre est une décision de sécurité : l'ajouter ici ET
# dans docs/deployment.md §15, avec sa justification.
EXPECTED_EXCEPTIONS = {"mbind"}


def _syscall_filters(path: Path) -> list[str]:
    """Valeurs des lignes `SystemCallFilter=`, dans l'ordre du fichier."""
    return [
        line.split("=", 1)[1].strip()
        for line in (raw.strip() for raw in path.read_text(encoding="utf-8").splitlines())
        if line.startswith("SystemCallFilter=")
    ]


def _exceptions_after_resources_deny(filters: list[str]) -> set[str]:
    """
    Appels réautorisés après la ligne `~…@resources…`, selon la règle de
    systemd : sans `~` on rajoute, avec `~` on retire.
    """
    deny_at = next(
        i for i, value in enumerate(filters)
        if value.startswith("~") and "@resources" in value[1:].split()
    )
    allowed: set[str] = set()
    for value in filters[deny_at + 1:]:
        if value.startswith("~"):
            allowed -= set(value[1:].split())
        else:
            allowed |= set(value.split())
    return allowed


def test_order_model_matches_systemd_semantics() -> None:
    """Contrôle positif du modèle : sans lui, le test suivant pourrait passer à vide."""
    assert _exceptions_after_resources_deny(
        ["@system-service", "~@privileged @resources", "mbind"]
    ) == {"mbind"}
    # Avant la ligne `~`, l'exception est retirée par elle : sans effet.
    assert _exceptions_after_resources_deny(
        ["@system-service", "mbind", "~@privileged @resources"]
    ) == set()
    # Rajoutée puis retirée : sans effet.
    assert _exceptions_after_resources_deny(
        ["@system-service", "~@resources", "mbind", "~mbind"]
    ) == set()


def test_local_unit_reallows_only_mbind_after_resources_deny() -> None:
    filters = _syscall_filters(LOCAL_UNIT)
    # Liste d'autorisation : c'est ce mode qui donne son sens à l'ordre.
    assert filters and filters[0] == "@system-service", filters
    exceptions = _exceptions_after_resources_deny(filters)
    assert exceptions == EXPECTED_EXCEPTIONS, (
        f"Exceptions effectives au filtre seccomp : {sorted(exceptions)}. "
        "Sans mbind, llama-server est tué par SIGSYS au premier changement de "
        "prompt sur GB10 ; toute autre exception (ou `@resources` entier) est "
        "une décision de sécurité à documenter d'abord dans docs/deployment.md §15."
    )
