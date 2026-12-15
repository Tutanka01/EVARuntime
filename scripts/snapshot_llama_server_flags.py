#!/usr/bin/env python3
"""
Fige la table des flags du llama-server épinglé, pour le garde-fou de tests.

    python scripts/snapshot_llama_server_flags.py --binary /chemin/llama-server
    python scripts/snapshot_llama_server_flags.py --binary ... --check

Le binaire doit être celui de `gateway/bootstrap/runtime_pins.py` (même build
et même commit) : le script refuse un autre binaire. À relancer à chaque
montée de version de llama.cpp, dans le même commit que le changement de pin ;
`tests/test_llama_server_flags_pinned.py` échoue tant que le snapshot ne
correspond pas au pin, puis signale chaque flag émis par la gateway que la
nouvelle version a retiré ou renommé.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
GATEWAY_ROOT = REPO_ROOT / "gateway"
SNAPSHOT_PATH = GATEWAY_ROOT / "tests" / "fixtures" / "llama_server_flags.json"

if str(GATEWAY_ROOT) not in sys.path:
    sys.path.insert(0, str(GATEWAY_ROOT))

_VERSION_RE = re.compile(r"build (\d+), commit ([0-9a-f]+)")


def _run(binary: Path, flag: str) -> str:
    result = subprocess.run(
        [str(binary), flag], capture_output=True, text=True, timeout=60, check=False
    )
    # llama-server écrit --version sur stderr et --help sur stdout selon les builds.
    return result.stdout + result.stderr


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", required=True, type=Path, help="llama-server épinglé")
    parser.add_argument(
        "--check",
        action="store_true",
        help="ne rien écrire ; sortir en erreur si le snapshot versionné a dérivé",
    )
    args = parser.parse_args(argv)

    # Import différé : dépend de l'amorçage de sys.path ci-dessus.
    from bootstrap.llama_flags import dumps, parse_help
    from bootstrap.runtime_pins import RELEASE_COMMIT, RELEASE_TAG

    match = _VERSION_RE.search(_run(args.binary, "--version"))
    if match is None:
        print("version illisible : est-ce bien un llama-server ?", file=sys.stderr)
        return 2
    tag, commit = f"b{match.group(1)}", match.group(2)
    if tag != RELEASE_TAG or not RELEASE_COMMIT.startswith(commit):
        print(
            f"binaire {tag} ({commit}) différent du pin {RELEASE_TAG} "
            f"({RELEASE_COMMIT[:9]}) : mettez d'abord runtime_pins.py à jour.",
            file=sys.stderr,
        )
        return 2

    table = parse_help(_run(args.binary, "--help"))
    rendered = dumps(
        table,
        release_tag=tag,
        commit=RELEASE_COMMIT,
        source=f"llama-server --help ({args.binary.parent.name})",
    )
    if args.check:
        current = SNAPSHOT_PATH.read_text(encoding="utf-8") if SNAPSHOT_PATH.exists() else ""
        if current != rendered:
            print(f"{SNAPSHOT_PATH} a dérivé : relancez sans --check.", file=sys.stderr)
            return 1
        print(f"{SNAPSHOT_PATH} à jour ({len(table.flags)} flags).")
        return 0
    SNAPSHOT_PATH.write_text(rendered, encoding="utf-8")
    print(
        f"{SNAPSHOT_PATH} écrit : {len(table.flags)} flags acceptés, "
        f"{len(table.removed)} retirés."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
