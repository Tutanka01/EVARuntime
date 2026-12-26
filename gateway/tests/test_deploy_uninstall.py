"""
Désinstalleurs Linux (systemd) et macOS (launchd) : contrat commun.

- la confirmation précède TOUTE action : un refus, ou une entrée fermée, ne
  modifie rien et n'appelle ni systemctl ni launchctl/sudo ;
- sans --purge, configuration, base, journaux et compte de service sont gardés ;
- --purge exige une seconde confirmation qui liste les chemins (--yes vaut
  pour les deux) et ne supprime que l'état propre à EVARuntime, résolu depuis
  l'installation réelle (EVARUNTIME_HOME / EVARUNTIME_ENV_FILE, puis DB_PATH,
  LOG_DIR et MODELS_CONFIG_PATH de l'env), jamais depuis les seuls défauts ;
- les modèles, le runtime llama.cpp et le checkout source ne sont JAMAIS
  supprimés, même avec --purge : chemins et commande de suppression affichés ;
- les garde-fous de suppression normalisent les chemins (« /opt/ », « //opt ») ;
- le shim `evaruntime`/`eva` et le vhost nginx ne sont retirés que s'ils sont
  à nous.

Exécution réelle dans une racine temporaire (LLM_GATEWAY_SYSROOT côté Linux,
HOME et EVARUNE_PLIST_PATH côté macOS), commandes système factices sur un PATH
fermé : rien ne touche l'hôte.
"""
from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

import pytest

from tests.test_deploy_platform_layer import (
    BASH,
    DEPLOY,
    DEPLOY_MACOS,
    SHIM_LIB,
    fake_command,
    run_bash,
    sandbox_bin,
)


LINUX_UNINSTALL = DEPLOY / "uninstall.sh"
MACOS_UNINSTALL = DEPLOY_MACOS / "uninstall.sh"


def _write(path: Path, content: str = "x\n") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


def _install_shim(bin_dir: Path, home: Path, env_file: Path, src: Path, platform: str) -> None:
    result = run_bash(
        f'source "{SHIM_LIB}"; deploy_install_cli_shim "$@"',
        str(bin_dir), str(home), str(env_file), str(src), platform,
        "llmservice" if platform == "linux-systemd" else "",
    )
    assert result.returncode == 0, result.stderr


def _clean_environ() -> dict[str, str]:
    return {k: v for k, v in os.environ.items()
            if not k.startswith(("LLM_GATEWAY_", "EVARUNE_", "EVARUNTIME_"))}


# ── Linux ─────────────────────────────────────────────────────────────────────

@pytest.fixture
def linux_host(tmp_path):
    root = tmp_path / "root"
    src = tmp_path / "src" / "EVARuntime"
    (src / ".git").mkdir(parents=True)
    paths = {
        "install": root / "opt" / "llm-gateway",
        "config": root / "etc" / "llm-gateway",
        "data": root / "var" / "lib" / "llm-gateway",
        "log": root / "var" / "log" / "llm-gateway",
        "models": root / "models",
        "llama": root / "opt" / "llama.cpp",
        "bin": root / "usr" / "local" / "bin",
        "units": root / "etc" / "systemd" / "system",
        "journald": root / "etc" / "systemd" / "journald.conf.d" / "llm-gateway.conf",
        "site": root / "etc" / "nginx" / "sites-available" / "llm-gateway",
        "link": root / "etc" / "nginx" / "sites-enabled" / "llm-gateway",
        "src": src,
    }
    _write(paths["install"] / "cli.py")
    _write(paths["install"] / "venv" / "bin" / "python")
    for unit in ("llm-gateway.service", "llm-gateway-backup.timer", "llm-gateway-backup.service"):
        _write(paths["units"] / unit)
    _write(paths["journald"])
    _write(paths["config"] / "env", "ADMIN_SECRET=not-a-real-secret-for-tests\n")
    _write(paths["data"] / "models.yaml", "models: []\n")
    _write(paths["data"] / "gateway.db")
    _write(paths["log"] / "gateway.log")
    _write(paths["models"] / "model.gguf")
    _write(paths["llama"] / "current" / "llama-server")
    _write(paths["site"], "server { listen 443 ssl; }\n")
    _write(paths["config"] / "nginx-site.installed", "server { listen 443 ssl; }\n")
    paths["link"].parent.mkdir(parents=True, exist_ok=True)
    paths["link"].symlink_to(paths["site"])
    _install_shim(paths["bin"], paths["install"], paths["config"] / "env", src, "linux-systemd")

    bin_dir = sandbox_bin(tmp_path)
    calls = tmp_path / "calls.log"
    # `id -u` → root ; `id llmservice` → le compte existe.
    fake_command(bin_dir, "id", '[ "$1" = "-u" ] && echo 0\nexit 0\n')
    for name in ("systemctl", "userdel", "nginx"):
        fake_command(bin_dir, name, f'echo "{name} $*" >> "{calls}"\n')
    env = _clean_environ()
    env.update(PATH=str(bin_dir), HOME=str(tmp_path / "home"), LLM_GATEWAY_SYSROOT=str(root))
    return paths, env, calls


def _run_linux(env, *args, stdin: str | None = ""):
    return subprocess.run(
        [BASH, str(LINUX_UNINSTALL), *args],
        input=stdin, capture_output=True, text=True, env=env, timeout=60,
        stdin=subprocess.DEVNULL if stdin is None else None,
    )


def _snapshot(root: Path) -> set[str]:
    return {str(p.relative_to(root)) for p in root.rglob("*")}


@pytest.mark.parametrize("answer", ["n\n", "", None], ids=["non", "entree-vide", "stdin-ferme"])
def test_linux_asks_first_and_a_refusal_changes_nothing(linux_host, answer):
    paths, env, calls = linux_host
    root = Path(env["LLM_GATEWAY_SYSROOT"])
    before = _snapshot(root)
    result = _run_linux(env, stdin=answer)
    assert result.returncode == 1
    assert "Désinstaller EVARuntime ? [o/N]" in result.stdout
    assert "rien n'a été modifié" in result.stdout
    assert _snapshot(root) == before
    assert not calls.exists(), "une commande système a été lancée avant la confirmation"


def test_linux_default_keeps_data_models_runtime_and_account(linux_host):
    paths, env, calls = linux_host
    result = _run_linux(env, stdin="o\n")
    assert result.returncode == 0, result.stdout + result.stderr

    for removed in ("install", "journald", "site"):
        assert not paths[removed].exists(), removed
    assert not (paths["config"] / "nginx-site.installed").exists()
    assert not paths["link"].is_symlink()
    assert not list(paths["units"].iterdir())
    assert not (paths["bin"] / "evaruntime").exists()
    assert not (paths["bin"] / "eva").is_symlink()

    for kept in ("config", "data", "log", "models", "llama", "src"):
        assert paths[kept].exists(), f"{kept} supprimé sans --purge"
    assert (paths["config"] / "env").is_file()
    assert (paths["models"] / "model.gguf").is_file()

    log = calls.read_text(encoding="utf-8")
    assert "systemctl stop llm-gateway.service" in log
    assert "systemctl disable llm-gateway-backup.timer" in log
    assert "userdel" not in log
    assert f"pour le supprimer : sudo rm -rf -- {paths['src']}" in result.stdout


def test_linux_purge_needs_a_second_confirmation_listing_the_paths(linux_host):
    paths, env, calls = linux_host
    root = Path(env["LLM_GATEWAY_SYSROOT"])
    before = _snapshot(root)
    result = _run_linux(env, "--purge", stdin="o\nn\n")
    assert result.returncode == 1
    for listed in ("config", "data", "models", "llama"):
        assert str(paths[listed]) in result.stdout, listed
    assert "llmservice" in result.stdout
    assert _snapshot(root) == before
    assert not calls.exists()


def test_linux_purge_keeps_models_runtime_and_checkout_and_prints_them(linux_host):
    paths, env, calls = linux_host
    result = _run_linux(env, "--purge", "--yes", stdin=None)
    assert result.returncode == 0, result.stdout + result.stderr
    for removed in ("install", "config", "data", "log"):
        assert not paths[removed].exists(), removed
    assert "userdel llmservice" in calls.read_text(encoding="utf-8")
    assert (paths["models"] / "model.gguf").is_file(), "--purge a supprimé les modèles"
    assert (paths["llama"] / "current" / "llama-server").is_file(), "--purge a supprimé le runtime"
    assert (paths["src"] / ".git").is_dir()
    for kept in ("models", "llama", "src"):
        assert f"sudo rm -rf -- {paths[kept]}" in result.stdout, kept
    # Taille lue par du, y compris pour un petit répertoire (BSD du la cadre à droite).
    for kept in ("models", "src"):
        assert re.search(rf"- \S.* : {re.escape(str(paths[kept]))} \(\S+\)\n", result.stdout), kept


def _custom_linux_layout(root: Path) -> dict[str, Path]:
    """Installation hors défauts : chemins que seul l'env (ou le shim) connaît."""
    base = root / "srv" / "eva"
    custom = {
        "install": base / "gateway",
        "env": base / "conf" / "env",
        "state": base / "state",
        "logs": base / "logs",
        "registry": base / "registry" / "models.yaml",
        "registry_neighbour": base / "registry" / "other-stack.yaml",
    }
    _write(custom["install"] / "cli.py")
    _write(custom["env"], (
        "ADMIN_SECRET=not-a-real-secret-for-tests\n"
        f"DB_PATH={custom['state']}/gateway.db\n"
        f"LOG_DIR={custom['logs']}\n"
        f"MODELS_CONFIG_PATH={custom['registry']}\n"
    ))
    _write(custom["state"] / "gateway.db")
    _write(custom["logs"] / "gateway.log")
    _write(custom["registry"], "models: []\n")
    _write(custom["registry_neighbour"])
    return custom


@pytest.mark.parametrize("source", ["variables-du-shim", "relu-dans-le-shim"])
def test_linux_purge_targets_the_real_install_not_the_defaults(linux_host, source):
    """`evaruntime uninstall` exporte EVARUNTIME_* ; un appel direct relit le shim."""
    paths, env, _ = linux_host
    custom = _custom_linux_layout(Path(env["LLM_GATEWAY_SYSROOT"]))
    if source == "variables-du-shim":
        # Le shim installé désigne encore les défauts : les variables priment.
        env.update(EVARUNTIME_HOME=str(custom["install"]),
                   EVARUNTIME_ENV_FILE=str(custom["env"]), EVARUNTIME_SRC=str(paths["src"]))
    else:
        _install_shim(paths["bin"], custom["install"], custom["env"], paths["src"],
                      "linux-systemd")
    result = _run_linux(env, "--purge", "--yes", stdin=None)
    assert result.returncode == 0, result.stdout + result.stderr

    for removed in ("install", "env", "state", "logs", "registry"):
        assert not custom[removed].exists(), f"{removed} conservé : --purge a visé les défauts"
    assert custom["registry_neighbour"].is_file(), "registre hors données : son fichier seul"
    # Contrôle négatif : les répertoires par défaut n'appartiennent pas à cette
    # installation et restent intacts.
    for default in ("config", "data", "log", "models", "llama"):
        assert paths[default].exists(), f"{default} (défaut) supprimé à tort"
    assert str(custom["state"]) in result.stdout


def test_linux_default_paths_are_used_when_the_env_declares_nothing(linux_host):
    """Contrôle positif du précédent : sans valeur dans l'env, les défauts servent."""
    paths, env, _ = linux_host
    result = _run_linux(env, "--purge", "--yes", stdin=None)
    assert result.returncode == 0, result.stdout + result.stderr
    for removed in ("config", "data", "log"):
        assert not paths[removed].exists(), removed


def test_linux_keeps_foreign_eva_and_modified_vhost(linux_host):
    paths, env, _ = linux_host
    (paths["bin"] / "eva").unlink()
    _write(paths["bin"] / "eva", "#!/bin/sh\necho not ours\n")
    _write(paths["site"], "server { server_name edited.example; }\n")
    result = _run_linux(env, "--yes", stdin=None)
    assert result.returncode == 0, result.stdout + result.stderr
    assert (paths["bin"] / "eva").read_text(encoding="utf-8") == "#!/bin/sh\necho not ours\n"
    assert paths["site"].read_text(encoding="utf-8") == "server { server_name edited.example; }\n"
    assert paths["link"].is_symlink()
    assert not (paths["bin"] / "evaruntime").exists()
    assert "conservé" in result.stderr


def test_linux_never_deletes_an_install_dir_holding_the_checkout(linux_host, tmp_path):
    paths, env, _ = linux_host
    inner_src = paths["install"] / "checkout"
    (inner_src / ".git").mkdir(parents=True)
    _install_shim(paths["bin"], paths["install"], paths["config"] / "env", inner_src,
                  "linux-systemd")
    result = _run_linux(env, "--yes", stdin=None)
    assert result.returncode == 0, result.stdout + result.stderr
    assert (inner_src / ".git").is_dir()
    assert "contient le checkout source" in result.stdout + result.stderr


def test_linux_refuses_without_root(linux_host):
    paths, env, calls = linux_host
    fake_command(Path(env["PATH"]), "id", '[ "$1" = "-u" ] && echo 1000\nexit 0\n')
    result = _run_linux(env, "--yes", stdin=None)
    assert result.returncode == 1
    assert "root" in result.stderr
    assert paths["install"].exists()
    assert not calls.exists()


# ── macOS ─────────────────────────────────────────────────────────────────────

@pytest.fixture
def macos_host(tmp_path):
    home = tmp_path / "home"
    base = home / "Library" / "Application Support" / "evaruntime"
    brew = tmp_path / "brew"
    src = tmp_path / "src" / "EVARuntime"
    (src / ".git").mkdir(parents=True)
    paths = {
        "install": base / "gateway",
        "data": base / "data",
        "log": base / "logs",
        "models": base / "models",
        "llama": base / "llama.cpp",
        "backup": base / "backup",
        "config": home / ".config" / "evaruntime",
        "bin": brew / "bin",
        "plist": tmp_path / "LaunchDaemons" / "com.evaruntime.gateway.plist",
        "src": src,
    }
    _write(paths["install"] / "main.py")
    _write(paths["data"] / "gateway.db")
    _write(paths["log"] / "gateway.log")
    _write(paths["models"] / "model.gguf")
    _write(paths["llama"] / "llama-server")
    _write(paths["backup"] / "old" / "main.py")
    _write(paths["config"] / "env", "ADMIN_SECRET=not-a-real-secret-for-tests\n")
    _write(paths["plist"], "<plist/>\n")
    _install_shim(paths["bin"], paths["install"], paths["config"] / "env", src, "macos-launchd")

    bin_dir = sandbox_bin(tmp_path)
    calls = tmp_path / "calls.log"
    fake_command(bin_dir, "brew", f'[ "$1" = "--prefix" ] && echo "{brew}"\nexit 0\n')
    # sudo factice : journalise puis exécute (launchctl est factice lui aussi,
    # et rm ne vise que le plist temporaire).
    fake_command(bin_dir, "sudo", f'echo "sudo $*" >> "{calls}"\nexec "$@"\n')
    # Le job disparaît au deuxième `print` qui suit bootout, comme un service qui
    # finit ses réponses en cours.
    state = tmp_path / "launchd-stopping"
    fake_command(bin_dir, "launchctl", f"""echo "launchctl $*" >> "{calls}"
case "$1" in
    bootout) echo x > "{state}" ;;
    print) [ -e "{state}" ] || exit 0
        [ -s "{state}" ] || exit 113
        : > "{state}" ;;
esac
exit 0
""")
    env = _clean_environ()
    env.update(PATH=str(bin_dir), HOME=str(home), EVARUNE_PLIST_PATH=str(paths["plist"]))
    return paths, env, calls


def _run_macos(env, *args, stdin: str | None = ""):
    return subprocess.run(
        [BASH, str(MACOS_UNINSTALL), *args],
        input=stdin, capture_output=True, text=True, env=env, timeout=60,
        stdin=subprocess.DEVNULL if stdin is None else None,
    )


@pytest.mark.parametrize("answer", ["n\n", None], ids=["non", "stdin-ferme"])
def test_macos_asks_before_stopping_anything(macos_host, answer):
    paths, env, calls = macos_host
    before = _snapshot(Path(env["HOME"]))
    result = _run_macos(env, stdin=answer)
    assert result.returncode == 1
    assert "Désinstaller EVARuntime ? [o/N]" in result.stdout
    assert not calls.exists(), "sudo/launchctl appelé avant la confirmation"
    assert _snapshot(Path(env["HOME"])) == before
    assert paths["plist"].exists()
    assert (paths["bin"] / "evaruntime").exists()


def test_macos_default_keeps_models_config_and_data(macos_host):
    paths, env, calls = macos_host
    result = _run_macos(env, stdin="o\n")
    assert result.returncode == 0, result.stdout + result.stderr
    log = calls.read_text(encoding="utf-8")
    assert "launchctl bootout system/com.evaruntime.gateway" in log
    assert not paths["plist"].exists()
    assert not paths["install"].exists()
    assert not (paths["bin"] / "evaruntime").exists()
    assert not (paths["bin"] / "eva").is_symlink()
    for kept in ("models", "config", "data", "log", "llama", "backup", "src"):
        assert paths[kept].exists(), f"{kept} supprimé sans --purge"
    assert f"pour le supprimer : rm -rf -- {paths['src']}" in result.stdout


def test_macos_purge_keeps_models_runtime_and_checkout_and_prints_them(macos_host):
    paths, env, _ = macos_host
    result = _run_macos(env, "--purge", "--yes", stdin=None)
    assert result.returncode == 0, result.stdout + result.stderr
    for removed in ("install", "config", "data", "log", "backup"):
        assert not paths[removed].exists(), removed
    assert (paths["models"] / "model.gguf").is_file(), "--purge a supprimé les modèles"
    assert (paths["llama"] / "llama-server").is_file(), "--purge a supprimé le runtime"
    assert (paths["src"] / ".git").is_dir()
    # Chemin avec espace : la commande affichée doit rester exécutable telle quelle.
    quoted = str(paths["models"]).replace(" ", "\\ ")
    assert f"rm -rf -- {quoted}" in result.stdout
    assert "sudo rm" not in result.stdout, "macOS : fichiers de l'utilisateur, pas de sudo"


def test_macos_purge_follows_the_env_file_and_never_touches_a_models_override(macos_host):
    """EVARUNE_MODELS_DIR=$HOME/models (dossier de l'utilisateur) survit à --purge."""
    paths, env, _ = macos_host
    home = Path(env["HOME"])
    state = home / "eva-state"
    _write(state / "gateway.db")
    _write(home / "eva-logs" / "gateway.log")
    _write(paths["config"] / "env", (
        "ADMIN_SECRET=not-a-real-secret-for-tests\n"
        f"DB_PATH={state}/gateway.db\nLOG_DIR={home / 'eva-logs'}\n"
    ))
    own_models = home / "models"
    _write(own_models / "personal.gguf")
    env.update(EVARUNE_MODELS_DIR=str(own_models),
               EVARUNTIME_ENV_FILE=str(paths["config"] / "env"))
    result = _run_macos(env, "--purge", "--yes", stdin=None)
    assert result.returncode == 0, result.stdout + result.stderr
    assert not state.exists() and not (home / "eva-logs").exists()
    assert (own_models / "personal.gguf").is_file()
    assert paths["data"].exists(), "data/ par défaut n'est pas celui que l'env déclare"
    assert f"rm -rf -- {own_models}" in result.stdout


def test_macos_purge_second_refusal_changes_nothing(macos_host):
    paths, env, calls = macos_host
    before = _snapshot(Path(env["HOME"]))
    result = _run_macos(env, "--purge", stdin="o\nn\n")
    assert result.returncode == 1
    assert str(paths["models"]) in result.stdout
    assert _snapshot(Path(env["HOME"])) == before
    assert not calls.exists()


def test_macos_legacy_flags_are_still_accepted(macos_host):
    paths, env, _ = macos_host
    result = _run_macos(env, "--force", "--keep-data", "--keep-config", stdin=None)
    assert result.returncode == 0, result.stdout + result.stderr
    assert paths["models"].exists() and paths["config"].exists()
    assert not paths["install"].exists()


def test_macos_keeps_a_foreign_evaruntime(macos_host):
    paths, env, _ = macos_host
    (paths["bin"] / "eva").unlink()
    (paths["bin"] / "evaruntime").write_text("#!/bin/sh\necho other\n", encoding="utf-8")
    result = _run_macos(env, "--yes", stdin=None)
    assert result.returncode == 0, result.stdout + result.stderr
    assert (paths["bin"] / "evaruntime").read_text(encoding="utf-8") == "#!/bin/sh\necho other\n"


# ── Garde-fous de suppression (deploy/uninstall-lib.sh, source unique) ──────

UNINSTALL_LIB = DEPLOY / "uninstall-lib.sh"
GUARD_FUNCTIONS = ("normalize_path", "remove_tree", "installed_value", "show_kept", "confirm")


def _defines(text: str, name: str) -> bool:
    return re.search(rf"^{name}\(\) \{{$", text, re.M) is not None


@pytest.mark.parametrize("script", [LINUX_UNINSTALL, MACOS_UNINSTALL], ids=["linux", "macos"])
def test_uninstallers_source_the_guards_instead_of_copying_them(script):
    """Une copie locale masquerait silencieusement la source unique."""
    lib = UNINSTALL_LIB.read_text(encoding="utf-8")
    # Contrôle positif : la recherche voit bien les définitions de la lib.
    assert all(_defines(lib, name) for name in GUARD_FUNCTIONS)
    text = script.read_text(encoding="utf-8")
    assert re.search(r'^source "\$\w+/uninstall-lib\.sh"$', text, re.M), f"{script}: lib non sourcée"
    copies = [name for name in GUARD_FUNCTIONS if _defines(text, name)]
    assert not copies, f"{script}: copies locales {copies}"


def _remove_tree(tmp_path: Path, target: str, src: str = ""):
    """
    remove_tree isolé : `rm` est une fonction qui journalise au lieu de
    supprimer. Rien ne peut donc toucher l'hôte, même si un garde cédait sur
    « /opt/ ».
    """
    harness = (
        "set -euo pipefail\n"
        'warn() { echo "WARN $*"; }\ninfo() { echo "INFO $*"; }\n'
        'rm() { echo "RM $*"; }\n'
        'source "$3"\n'
        'PROTECTED_PATHS=(/opt /usr/local /var/lib "$HOME" "$HOME/.config")\n'
        'SRC_DIR="$2"\n'
        'remove_tree "$1"\n'
    )
    env = {"PATH": str(sandbox_bin(tmp_path)), "HOME": str(tmp_path / "home")}
    return subprocess.run([BASH, "-c", harness, "bash", target, src, str(UNINSTALL_LIB)],
                          capture_output=True, text=True, env=env, timeout=30)


@pytest.mark.parametrize("target", [
    "/opt/", "//opt", "/opt//", "/usr//local/", "/var/lib/", "/", "//", "",
    "relative/dir", "/srv/eva/../..", "/srv/./eva",
])
def test_remove_tree_refuses_disguised_protected_or_ambiguous_paths(tmp_path, target):
    result = _remove_tree(tmp_path, target)
    assert result.returncode == 1, result.stdout + result.stderr
    assert "RM" not in result.stdout, f"« {target} » aurait été supprimé"
    assert "Suppression refusée" in result.stdout


def test_remove_tree_normalizes_home_and_checkout_before_comparing(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    # $HOME écrit avec « / » final ou doublé reste protégé.
    for disguised in (f"{home}/", f"{home}//", f"{tmp_path}//home"):
        result = _remove_tree(tmp_path, disguised)
        assert "RM" not in result.stdout, disguised
    # Parent du checkout, écrit autrement que le checkout lui-même.
    (tmp_path / "parent" / "src").mkdir(parents=True)
    result = _remove_tree(tmp_path, f"{tmp_path}//parent/", src=f"{tmp_path}/parent//src/")
    assert "RM" not in result.stdout
    assert "contient le checkout source" in result.stdout


def test_remove_tree_deletes_the_normalized_path(tmp_path):
    """Contrôle positif : un chemin légitime est bien supprimé, sous sa forme normalisée."""
    victim = tmp_path / "eva" / "state"
    victim.mkdir(parents=True)
    result = _remove_tree(tmp_path, f"{tmp_path}//eva/state/")
    assert result.returncode == 0, result.stdout + result.stderr
    assert f"RM -rf -- {victim}\n" in result.stdout
