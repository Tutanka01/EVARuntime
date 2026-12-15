"""
Table des flags acceptés par llama-server, lue depuis sa sortie ``--help``.

llama.cpp renomme et retire régulièrement des flags ; un flag retiré fait
échouer le démarrage de llama-server, donc le chargement du modèle. Ce module
transforme ``llama-server --help`` en une table (flags acceptés, valeur
attendue, flags retirés) et vérifie une ligne de commande contre elle.

Usages :
- ``scripts/snapshot_llama_server_flags.py`` fige la table du binaire épinglé
  (``bootstrap/runtime_pins.py``) dans ``tests/fixtures/llama_server_flags.json`` ;
- ``tests/test_llama_server_flags_pinned.py`` vérifie que chaque commande
  produite par ``ModelDefinition.build_llama_cmd`` passe cette table.

Module pur : aucun sous-processus, aucun accès réseau.
"""
from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Sequence

_REMOVED_MARKER = "the argument has been removed"
_SECTION_RE = re.compile(r"^-{3,}")
_BRACKET_CHOICES_RE = re.compile(r"^\[([^\]\s]+)\]$")
_COMMA_CHOICES_RE = re.compile(r"^[a-z0-9_+.-]+(,[a-z0-9_+.-]+)+$")


@dataclass(frozen=True)
class FlagTable:
    """Flags d'un llama-server : indication de valeur (ou None) et flags retirés."""
    flags: dict[str, str | None]
    removed: frozenset[str] = field(default_factory=frozenset)

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "flags": dict(sorted(self.flags.items())),
            "removed": sorted(self.removed),
        }

    @classmethod
    def from_json_dict(cls, data: dict[str, Any]) -> "FlagTable":
        return cls(flags=dict(data["flags"]), removed=frozenset(data["removed"]))

    def choices(self, flag: str) -> tuple[frozenset[str], bool] | None:
        """
        Valeurs admises pour ``flag`` quand l'aide les énumère, et si une liste
        séparée par des virgules est acceptée (ex. ``--spec-type``).
        """
        hint = self.flags.get(flag)
        if not hint:
            return None
        bracket = _BRACKET_CHOICES_RE.match(hint)
        if bracket:
            return frozenset(bracket.group(1).split("|")), False
        if _COMMA_CHOICES_RE.match(hint):
            return frozenset(hint.split(",")), True
        return None


def _description_column(lines: Sequence[str]) -> int:
    """Colonne des descriptions : l'indentation la plus fréquente des suites."""
    indents = Counter(
        len(line) - len(line.lstrip(" "))
        for line in lines
        if line.startswith(" ") and line.strip()
    )
    if not indents:
        raise ValueError("sortie --help inattendue : aucune ligne de description indentée")
    return indents.most_common(1)[0][0]


def parse_help(text: str) -> FlagTable:
    """
    Analyse la sortie ``llama-server --help``.

    Une entrée commence en colonne 0 par ``-`` : ``-fa,   --flash-attn [on|off|auto]``
    puis la description à partir d'une colonne fixe (ou à la ligne suivante si
    les noms la dépassent). Le dernier alias porte l'indication de valeur, qui
    vaut pour tous les alias de l'entrée.
    """
    lines = text.splitlines()
    column = _description_column(lines)
    flags: dict[str, str | None] = {}
    removed: set[str] = set()

    entries: list[tuple[str, list[str]]] = []  # (noms, lignes de description)
    for line in lines:
        if line.startswith("-") and not _SECTION_RE.match(line):
            if len(line) > column and line[:column].endswith(" "):
                names, desc = line[:column].strip(), line[column:].strip()
            else:
                names, desc = line.strip(), ""
            entries.append((names, [desc] if desc else []))
        elif entries and line.startswith(" ") and line.strip():
            entries[-1][1].append(line.strip())

    for names, desc_lines in entries:
        aliases: list[str] = []
        hint: str | None = None
        for piece in re.split(r",\s+", names):
            tokens = piece.split(None, 1)
            if not tokens or not tokens[0].startswith("-"):
                raise ValueError(f"entrée --help illisible : {names!r}")
            aliases.append(tokens[0])
            if len(tokens) == 2:
                hint = tokens[1].strip()
        is_removed = _REMOVED_MARKER in " ".join(desc_lines)
        for alias in aliases:
            if is_removed:
                removed.add(alias)
            else:
                flags[alias] = hint

    if not flags:
        raise ValueError("sortie --help inattendue : aucun flag reconnu")
    return FlagTable(flags=flags, removed=frozenset(removed))


def check_argv(argv: Sequence[str], table: FlagTable) -> list[str]:
    """
    Problèmes d'une ligne de commande llama-server (``argv`` sans le binaire).

    Liste vide si chaque flag existe, n'est pas retiré, reçoit sa valeur quand
    il en attend une, et cette valeur fait partie des choix énumérés par l'aide.
    """
    problems: list[str] = []
    i = 0
    while i < len(argv):
        token = argv[i]
        if token in table.removed:
            problems.append(f"{token} : flag retiré de llama-server")
            i += 1
            continue
        if token not in table.flags:
            problems.append(f"{token!r} : flag inconnu de llama-server")
            i += 1
            continue
        if table.flags[token] is None:
            i += 1
            continue
        if i + 1 >= len(argv):
            problems.append(f"{token} : valeur manquante")
            break
        value = argv[i + 1]
        allowed = table.choices(token)
        if allowed is not None:
            choices, multi = allowed
            values = value.split(",") if multi else [value]
            bad = [v for v in values if v not in choices]
            if bad:
                problems.append(f"{token} {value} : valeur(s) non admise(s) {bad}")
        i += 2
    return problems


def dumps(table: FlagTable, *, release_tag: str, commit: str, source: str) -> str:
    """Sérialisation stable (diff lisible) du snapshot versionné."""
    payload = {
        "_comment": (
            "Généré par scripts/snapshot_llama_server_flags.py depuis "
            "`llama-server --help` du binaire épinglé. Ne pas éditer à la main."
        ),
        "release_tag": release_tag,
        "commit": commit,
        "source": source,
        **table.to_json_dict(),
    }
    return json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
