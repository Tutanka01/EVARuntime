"""
Porte d'entrée `install.sh` (racine du dépôt) : `curl -fsSL …/install.sh | sh`.

Le script est piloté pour de vrai, avec `sh` et `dash`, sur un hôte simulé : le
PATH ne contient que quelques vrais outils inoffensifs (git, bash, env…) et des
faux (uname, id, sudo, apt-get, brew, nvidia-smi, getconf, pythonX.Y) qui
consignent leurs appels dans un journal. Sur Linux, les interpréteurs « système »
vivent dans un faux /usr/bin désigné par EVARUNTIME_PYTHON_DIRS. Le dépôt cloné est un vrai dépôt Git local dont
l'installeur et le shim `evaruntime` sont des faux qui enregistrent leurs
arguments. Rien ne touche l'hôte réel : le checkout est redirigé par
EVARUNTIME_SRC_DIR (ou par HOME sur macOS) et le faux sudo redirige le chemin
absolu du shim Linux (/usr/local/bin/evaruntime) vers un faux.

Chaque test d'absence (« rien n'a été lancé ») porte un contrôle positif : un
journal vide ne prouve rien si le script n'a rien détecté.
"""
from __future__ import annotations

import fcntl
import os
import pty
import shutil
import subprocess
import termios
import threading
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
FRONT_DOOR = REPO_ROOT / "install.sh"
SHIM_LIB = REPO_ROOT / "gateway" / "deploy" / "cli-shim-lib.sh"
LINUX_SHIM = "/usr/local/bin/evaruntime"
# Seuls vrais outils visibles par le script ; tout le reste est faux ou absent.
REAL_TOOLS = ("bash", "cat", "dirname", "env", "git", "grep", "mkdir", "sh")
SHELLS = [path for path in (shutil.which("sh"), shutil.which("dash")) if path]
# Git isolé de la configuration du poste (signature, hooks…).
GIT_ENV = {**os.environ, "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1"}

# Une vraie installation Linux sur la machine de test ferait (à raison) répondre
# « déjà installé » au script : ces tests n'ont alors plus d'objet.
linux_paths_free = pytest.mark.skipif(
    Path("/etc/llm-gateway/env").exists(), reason="EVARuntime est installé sur cette machine"
)


def git(cwd: Path, *args: str) -> str:
    cmd = ["git", "-c", "user.name=tests", "-c", "user.email=tests@example.invalid",
           "-c", "commit.gpgsign=false", *args]
    return subprocess.run(cmd, cwd=cwd, env=GIT_ENV, check=True, capture_output=True, text=True).stdout.strip()


def shim_marker() -> str:
    """Ligne marqueur d'un shim evaruntime, lue dans sa source unique."""
    for line in SHIM_LIB.read_text(encoding="utf-8").splitlines():
        if line.startswith('DEPLOY_CLI_SHIM_MARKER="'):
            return line.split('"')[1]
    raise AssertionError(f"DEPLOY_CLI_SHIM_MARKER introuvable dans {SHIM_LIB}")


def make_upstream(path: Path) -> Path:
    """Dépôt « EVARuntime » minimal : deux installeurs factices qui s'enregistrent."""
    for relative, label in (("gateway/deploy/install.sh", "linux"), ("gateway/deploy-macos/install.sh", "macos")):
        installer = path / relative
        installer.parent.mkdir(parents=True)
        installer.write_text(f'echo "installer-{label} PYTHON=$PYTHON $*" >> "$FAKE_LOG"\n', encoding="utf-8")
    git(path, "init", "-q", "-b", "main")
    git(path, "add", ".")
    git(path, "commit", "-q", "-m", "fixture")
    return path


class Host:
    """Hôte simulé : PATH isolé, faux outils, journal des appels."""

    def __init__(self, tmp_path: Path, system: str, machine: str, *, uid: int = 1000,
                 without: tuple[str, ...] = ()) -> None:
        self.bin = tmp_path / "bin"
        self.brew_bin = tmp_path / "brew" / "bin"  # $(brew --prefix)/bin, sur le PATH
        self.home = tmp_path / "home"
        self.sysbin = tmp_path / "usr" / "bin"  # /usr/bin simulé (EVARUNTIME_PYTHON_DIRS)
        # Où vivent les interpréteurs « normaux » : répertoire système sur Linux,
        # PATH de l'utilisateur sur macOS.
        self.pydir = self.sysbin if system == "Linux" else self.bin
        for directory in (self.bin, self.brew_bin, self.home, self.sysbin):
            directory.mkdir(parents=True)
        self.log = tmp_path / "calls.log"
        self.src: Path | None = tmp_path / "checkout" / "evaruntime"
        self.marker = tmp_path / "packages-installed"
        self.repo = make_upstream(tmp_path / "upstream")
        for tool in REAL_TOOLS:
            if tool not in without:
                (self.bin / tool).symlink_to(shutil.which(tool))
        self.fake("uname", f'case "$1" in -m) echo {machine} ;; *) echo {system} ;; esac')
        self.fake("id", f"echo {uid}")
        # Faux sudo : journalise, puis exécute — le shim Linux pointe vers un faux.
        self.fake("sudo", f'echo "sudo $*" >> "$FAKE_LOG"\n'
                          f'if [ "$1" = {LINUX_SHIM} ]; then shift; set -- "$FAKE_SHIM" "$@"; fi\nexec "$@"')
        self.python("python3", version="3.10")  # trop ancien : ne doit jamais être retenu
        self.shim = tmp_path / "shim" / "evaruntime"
        shim = 'if [ -t 0 ]; then stdin=terminal; else stdin=none; fi\necho "evaruntime $* <$stdin" >> "$FAKE_LOG"'
        for target in (self.shim, self.brew_bin / "evaruntime"):
            self.fake(target, shim)

    def fake(self, name: str | Path, body: str) -> None:
        path = name if isinstance(name, Path) else self.bin / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"#!/bin/sh\n{body}\n", encoding="utf-8")
        path.chmod(0o755)

    def python(self, name: str, *, version: str = "3.12", venv: str = "true", directory: Path | None = None) -> Path:
        """Faux interpréteur ; `venv` est la condition shell de `import venv, ensurepip`."""
        path = (directory or self.pydir) / name
        self.fake(path, f'case "$2" in *version_info*) echo {version} ;; *ensurepip*) {venv} ;; esac')
        return path

    def environ(self) -> dict[str, str]:
        env = {
            "PATH": f"{self.bin}{os.pathsep}{self.brew_bin}",
            "HOME": str(self.home),
            "FAKE_LOG": str(self.log),
            "FAKE_SHIM": str(self.shim),
            "EVARUNTIME_PYTHON_DIRS": str(self.sysbin),
            "EVARUNTIME_REPO": str(self.repo),
            "GIT_CONFIG_NOSYSTEM": "1",
        }
        if self.src is not None:
            env["EVARUNTIME_SRC_DIR"] = str(self.src)
        return env

    def run(self, shell: str, *args: str) -> subprocess.CompletedProcess[str]:
        """`sh install.sh ARGS`, sans terminal de contrôle (nouvelle session)."""
        return subprocess.run([shell, str(FRONT_DOOR), *args], env=self.environ(), capture_output=True,
                              text=True, encoding="utf-8", timeout=60, start_new_session=True)

    def pipe(self, shell: str, script: str, *args: str, answer: str | None = None) -> subprocess.CompletedProcess[str]:
        """`curl … | sh -s -- ARGS` : le script arrive sur stdin. Avec `answer`, un
        vrai terminal (pty) devient le terminal de contrôle et reçoit `answer`."""
        cmd = [shell, "-s", "--", *args]
        if answer is None:
            return subprocess.run(cmd, input=script, env=self.environ(), capture_output=True,
                                  text=True, encoding="utf-8", timeout=60, start_new_session=True)
        try:
            master, slave = pty.openpty()
        except OSError as exc:  # pragma: no cover - environnement sans pty
            pytest.skip(f"pty indisponible : {exc}")
        os.write(master, answer.encode())
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                text=True, encoding="utf-8", env=self.environ(), start_new_session=True,
                                pass_fds=(slave,), preexec_fn=lambda: fcntl.ioctl(slave, termios.TIOCSCTTY, 0))
        os.close(slave)
        # Le terminal doit être lu : sur macOS, un leader de session qui ferme son
        # terminal attend que la sortie (question, écho) soit vidée.
        drain = threading.Thread(target=_drain, args=(master,), daemon=True)
        drain.start()
        try:
            out, err = proc.communicate(script, timeout=60)
        finally:
            if proc.poll() is None:  # pragma: no cover - filet de sécurité
                proc.kill()
                proc.communicate()
            drain.join(timeout=5)
            os.close(master)
        return subprocess.CompletedProcess(cmd, proc.returncode, out, err)

    def calls(self) -> list[str]:
        return self.log.read_text(encoding="utf-8").splitlines() if self.log.exists() else []


def _drain(master: int) -> None:
    """Lit le côté maître du pty jusqu'à la fermeture du terminal."""
    try:
        while os.read(master, 1024):
            pass
    except OSError:
        pass


def linux_host(tmp_path: Path, *, gpu: bool = True, venv: str = "true", **kwargs) -> Host:
    """Ubuntu x86_64, utilisateur non root avec sudo, git et Python 3.12 système."""
    host = Host(tmp_path, "Linux", "x86_64", **kwargs)
    if gpu:
        host.fake("nvidia-smi", "exit 0")
    host.python("python3.12", venv=venv)
    return host


def macos_host(tmp_path: Path, **kwargs) -> Host:
    """Mac Apple Silicon avec Homebrew (préfixe factice)."""
    host = Host(tmp_path, "Darwin", "arm64", **kwargs)
    host.fake("brew", f'case "$1" in\n  --prefix) echo "{host.brew_bin.parent}" ;;\n'
                      f'  install) echo "brew $*" >> "$FAKE_LOG"; : > "{host.marker}" ;;\nesac')
    return host


@pytest.fixture(params=SHELLS, ids=lambda path: Path(path).name)
def shell(request) -> str:
    return request.param


# ── Forme du script ───────────────────────────────────────────────────────────

def test_syntaxe_posix_et_main_en_derniere_ligne(shell):
    proc = subprocess.run([shell, "-n", str(FRONT_DOOR)], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    assert FRONT_DOOR.read_text(encoding="utf-8").rstrip("\n").splitlines()[-1] == 'main "$@"'


@linux_paths_free
def test_telechargement_tronque_n_execute_rien(tmp_path, shell):
    """`curl | sh` coupé juste avant la dernière ligne : aucune action, aucune sortie."""
    host = linux_host(tmp_path)
    script = FRONT_DOOR.read_text(encoding="utf-8")
    truncated = host.pipe(shell, script[: script.rindex('main "$@"')], "--dry-run")
    assert (truncated.returncode, truncated.stdout, truncated.stderr) == (0, "", "")
    # Contrôle positif : par le même chemin, le script complet affiche le plan.
    assert "plan d'installation" in host.pipe(shell, script, "--dry-run").stdout


# ── Détection, avant tout clonage ─────────────────────────────────────────────

@linux_paths_free
def test_dry_run_detecte_tout_et_ne_modifie_rien(tmp_path, shell):
    host = linux_host(tmp_path)
    proc = host.run(shell, "--dry-run", "--model", "qwen3-8b")
    assert proc.returncode == 0, proc.stderr
    assert "Linux x86_64" in proc.stdout
    assert f"sudo env PYTHON={host.sysbin / 'python3.12'} bash {host.src}/gateway/deploy/install.sh" in proc.stdout
    assert f"sudo {LINUX_SHIM} setup --model qwen3-8b" in proc.stdout
    assert host.calls() == []
    assert not host.src.exists()


@linux_paths_free
def test_linux_sans_pilote_nvidia_s_arrete_avant_le_clonage(tmp_path, shell):
    host = linux_host(tmp_path, gpu=False)
    proc = host.run(shell, "--yes")
    assert proc.returncode == 1
    assert "nvidia-smi introuvable" in proc.stderr
    assert "sudo ubuntu-drivers install" in proc.stderr
    assert "--allow-no-gpu" in proc.stderr
    assert host.calls() == []
    assert not host.src.exists()


@pytest.mark.parametrize(("system", "machine"), [("Darwin", "x86_64"), ("Linux", "armv7l"), ("FreeBSD", "amd64")])
def test_plateforme_non_prise_en_charge_refusee(tmp_path, shell, system, machine):
    host = Host(tmp_path, system, machine)
    proc = host.run(shell, "--yes")
    assert proc.returncode == 1
    assert f"Plateforme non prise en charge : {system} {machine}" in proc.stderr
    assert not host.src.exists()


def test_macos_en_root_est_refuse(tmp_path, shell):
    host = macos_host(tmp_path, uid=0)
    proc = host.run(shell, "--yes")
    assert proc.returncode == 1
    assert "Homebrew l'interdit" in proc.stderr
    assert host.calls() == []
    assert not host.src.exists()


def write_macos_env(host: Host) -> Path:
    env_file = host.home / ".config" / "evaruntime" / "env"
    env_file.parent.mkdir(parents=True)
    env_file.write_text("CLUSTER_MODE=local\n", encoding="utf-8")
    return env_file


def test_marqueur_du_shim_identique_a_celui_de_l_installeur():
    marker = shim_marker()
    assert marker.startswith("# Generated by EVARuntime")  # contrôle positif : le marqueur est lu
    assert f'SHIM_MARKER="{marker}"' in FRONT_DOOR.read_text(encoding="utf-8")


def test_installation_complete_ne_modifie_rien_et_indique_setup_et_update(tmp_path, shell):
    host = macos_host(tmp_path)
    env_file = write_macos_env(host)
    host.fake(host.brew_bin / "evaruntime", f"{shim_marker()}\nexit 0")  # shim posé par l'installeur
    proc = host.run(shell, "--yes")
    assert proc.returncode == 0, proc.stderr
    assert f"déjà installé sur cet hôte ({env_file})" in proc.stdout
    assert "reprend où elle s'était arrêtée : evaruntime setup" in proc.stdout
    assert "Pour mettre à jour : evaruntime update" in proc.stdout
    assert host.calls() == []
    assert not host.src.exists()


@pytest.mark.parametrize("shim", ["absent", "unmarked"])
def test_installation_interrompue_est_reprise(tmp_path, shell, shim):
    """Le fichier d'environnement est écrit à mi-parcours, le shim à la fin :
    sans shim à nous, l'installeur est relancé au lieu de répondre « déjà installé »."""
    host = macos_host(tmp_path)
    write_macos_env(host)
    python = host.python("python3.12", directory=host.brew_bin)
    if shim == "absent":
        (host.brew_bin / "evaruntime").unlink()
    proc = host.run(shell, "--yes", "--no-setup")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "Installation inachevée" in proc.stderr
    assert "déjà installé" not in proc.stdout
    assert f"installer-macos PYTHON={python} --mode local" in host.calls()


# ── Paquets manquants ─────────────────────────────────────────────────────────

@linux_paths_free
def test_sans_gestionnaire_de_paquets_les_manques_sont_listes(tmp_path, shell):
    host = linux_host(tmp_path, without=("git",))
    proc = host.run(shell, "--yes")
    assert proc.returncode == 1
    assert "Prérequis manquants : git." in proc.stderr
    assert host.calls() == []
    assert not host.src.exists()


@linux_paths_free
def test_sans_terminal_ni_yes_la_commande_exacte_est_affichee_et_rien_n_est_lance(tmp_path, shell):
    host = linux_host(tmp_path, venv="false")  # Ubuntu : python3.12 sans python3.12-venv
    host.fake("apt-get", 'echo "apt-get $*" >> "$FAKE_LOG"')
    proc = host.run(shell)
    assert proc.returncode == 1
    assert "sudo apt-get update && sudo apt-get install -y python3.12-venv" in proc.stdout
    assert host.calls() == []
    assert not host.src.exists()


@linux_paths_free
@pytest.mark.parametrize(("manager", "command"), [
    ("apt-get", "sudo apt-get update && sudo apt-get install -y python3.11 python3.11-venv"),
    ("dnf", "sudo dnf install -y python3.11"),
])
def test_python3_trop_ancien_propose_python3_11(tmp_path, shell, manager, command):
    """Ubuntu 22.04 : python3 est en 3.10, python3-venv ne réglerait rien."""
    host = Host(tmp_path, "Linux", "x86_64")  # seul Python système : python3 3.10
    host.fake("nvidia-smi", "exit 0")
    host.python("python3.12", directory=host.bin)  # conda/pyenv sur le PATH : ne compte pas
    host.fake(manager, f'echo "{manager} $*" >> "$FAKE_LOG"')
    proc = host.run(shell)
    assert proc.returncode == 1
    assert f"    {command}\n" in proc.stdout
    assert host.calls() == []
    assert not host.src.exists()


@linux_paths_free
def test_avec_yes_les_paquets_sont_installes_puis_l_installation_continue(tmp_path, shell):
    host = Host(tmp_path, "Linux", "x86_64")
    host.fake("nvidia-smi", "exit 0")
    python = host.python("python3.12", venv=f'test -e "{host.marker}"')  # venv fourni par apt
    host.fake("apt-get", f'echo "apt-get $*" >> "$FAKE_LOG"\n[ "$1" != install ] || : > "{host.marker}"')
    proc = host.run(shell, "--yes", "--no-setup")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    calls = host.calls()
    assert "sudo apt-get install -y python3.12-venv" in calls
    assert calls.index("sudo apt-get install -y python3.12-venv") < calls.index(
        f"installer-linux PYTHON={python} --mode local")


# ── Installation ──────────────────────────────────────────────────────────────

@linux_paths_free
@pytest.mark.parametrize("gpu", [True, False], ids=["nvidia", "cpu"])
def test_installeur_puis_setup_recoivent_les_bons_arguments(tmp_path, shell, gpu):
    host = linux_host(tmp_path, gpu=gpu)
    host.python("python3.13", venv="false")  # plus récent mais sans venv : écarté
    python = host.sysbin / "python3.12"
    no_gpu = "" if gpu else " --allow-no-gpu"
    proc = host.run(shell, "--yes", "--model", "qwen3-8b", "--user", "alice", *no_gpu.split())
    assert proc.returncode == 0, proc.stdout + proc.stderr

    calls = host.calls()
    installer = f"installer-linux PYTHON={python} --mode local{no_gpu}"
    setup = "evaruntime setup --yes --model qwen3-8b --user alice <none"
    assert calls.index(installer) < calls.index(setup)
    # Les deux étapes tournent en root ; le setup passe par le chemin absolu du shim.
    assert f"sudo env PYTHON={python} bash {host.src}/gateway/deploy/install.sh --mode local{no_gpu}" in calls
    assert f"sudo {LINUX_SHIM} setup --yes --model qwen3-8b --user alice" in calls
    assert f"(commit {git(host.src, 'rev-parse', '--short', 'HEAD')})" in proc.stdout
    for command in ("eva status", "eva logs", "eva models list"):
        assert command in proc.stdout


@linux_paths_free
def test_linux_ignore_les_pythons_du_path_utilisateur(tmp_path, shell):
    """conda/uv/pyenv en tête du PATH : root ne construit jamais le venv du
    service sur un interpréteur sous /home, même plus récent."""
    host = linux_host(tmp_path)
    conda = host.python("python3.12", directory=host.bin)
    host.python("python3.13", directory=host.bin)
    proc = host.run(shell, "--yes", "--no-setup")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert f"installer-linux PYTHON={host.sysbin / 'python3.12'} --mode local" in host.calls()
    assert str(conda) not in proc.stdout


@linux_paths_free
@pytest.mark.parametrize(("glibc", "gpu", "warned"), [
    ("2.35", True, True), ("2.39", True, False), ("2.35", False, False),
], ids=["jammy-nvidia", "noble-nvidia", "jammy-cpu"])
def test_glibc_trop_ancienne_avertit_sans_bloquer(tmp_path, shell, glibc, gpu, warned):
    """Les runtimes CUDA précompilés exigent glibc 2.39 : avertissement, pas refus."""
    host = linux_host(tmp_path, gpu=gpu)
    host.fake("getconf", f'[ "$1" = GNU_LIBC_VERSION ] && echo "glibc {glibc}"')
    proc = host.run(shell, "--yes", "--no-setup", *([] if gpu else ["--allow-no-gpu"]))
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert any(call.startswith("installer-linux ") for call in host.calls())  # l'installation continue
    assert (f"glibc {glibc} détectée" in proc.stderr) is warned
    assert ("evaruntime runtime build" in proc.stderr) is warned
    assert ("Ubuntu 24.04 ou plus récent est recommandé" in proc.stderr) is warned


@linux_paths_free
def test_sans_terminal_ni_yes_setup_n_est_pas_lance_mais_affiche(tmp_path, shell):
    host = linux_host(tmp_path)
    proc = host.run(shell, "--model", "qwen3-8b")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    calls = host.calls()
    assert any(call.startswith("installer-linux ") for call in calls)
    assert not any(call.startswith("evaruntime ") for call in calls)
    assert f"sudo {LINUX_SHIM} setup --model qwen3-8b" in proc.stdout


@linux_paths_free
def test_checkout_interrompu_est_mis_a_jour_au_lieu_d_etre_reclone(tmp_path, shell):
    host = linux_host(tmp_path)
    git(tmp_path, "clone", "-q", str(host.repo), str(host.src))
    (host.repo / "NEWS").write_text("v2\n", encoding="utf-8")
    git(host.repo, "add", "NEWS")
    git(host.repo, "commit", "-q", "-m", "v2")
    proc = host.run(shell, "--yes", "--no-setup")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert f"(commit {git(host.repo, 'rev-parse', '--short', 'HEAD')})" in proc.stdout
    calls = host.calls()
    assert f"sudo git -c safe.directory={host.src} -C {host.src} pull --ff-only origin main" in calls
    assert not any(" clone " in call for call in calls)


@linux_paths_free
def test_repo_commencant_par_un_tiret_est_refuse(tmp_path, shell):
    """Un EVARUNTIME_REPO commençant par '-' ne doit jamais être passé comme option à git."""
    host = linux_host(tmp_path)
    env = host.environ()
    env["EVARUNTIME_REPO"] = "--upload-pack=touch /tmp/pwned"
    proc = subprocess.run(
        [shell, str(FRONT_DOOR), "--dry-run"],
        env=env, capture_output=True, text=True, encoding="utf-8", timeout=60, start_new_session=True,
    )
    assert proc.returncode == 2
    assert "Dépôt Git invalide" in proc.stderr
    assert host.calls() == []
    assert not host.src.exists()


@linux_paths_free
def test_clone_passe_double_tiret_et_safe_directory(tmp_path, shell):
    host = linux_host(tmp_path)
    proc = host.run(shell, "--yes", "--no-setup")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    calls = host.calls()
    assert f"sudo git clone --depth 1 --branch main -- {host.repo} {host.src}" in calls
    assert f"sudo git -c safe.directory={host.src} -C {host.src} rev-parse --short HEAD" in calls


def test_show_cite_les_chemins_avec_espaces_et_apostrophes(tmp_path, shell):
    """Les commandes affichées sur macOS (Application Support) doivent être copiables telles quelles."""
    import shlex

    host = macos_host(tmp_path)
    host.src = tmp_path / "o'neil" / "Library" / "Application Support" / "evaruntime" / "src"
    python = host.python("python3.12", directory=host.brew_bin)
    proc = host.run(shell, "--dry-run")
    assert proc.returncode == 0, proc.stderr
    installer_line = next(
        line.split("Installeur :", 1)[1].strip()
        for line in proc.stdout.splitlines()
        if "Installeur :" in line
    )
    tokens = shlex.split(installer_line)
    assert tokens == [
        "env",
        f"PYTHON={python}",
        "bash",
        f"{host.src}/gateway/deploy-macos/install.sh",
        "--mode",
        "local",
    ], installer_line


@linux_paths_free
def test_fetch_source_n_avale_pas_stdin_sous_curl_pipe_sh(tmp_path, shell):
    """Sous `curl | sh`, `sudo` / `git` dans fetch_source ne lisent pas le script sur stdin."""
    host = linux_host(tmp_path)
    # Faux sudo qui échoue s'il reçoit des octets sur stdin (non redirigé vers /dev/null).
    host.fake(
        "sudo",
        'if [ -t 0 ]; then :; elif IFS= read -r leaked; then echo "STDIN_LEAK=$leaked" >&2; exit 99; fi\n'
        'echo "sudo $*" >> "$FAKE_LOG"\n'
        f'if [ "$1" = {LINUX_SHIM} ]; then shift; set -- "$FAKE_SHIM" "$@"; fi\n'
        'exec "$@"',
    )
    script = FRONT_DOOR.read_text(encoding="utf-8") + "\n# trailing comment after main\n"
    proc = host.pipe(shell, script, "--yes", "--no-setup")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "STDIN_LEAK" not in proc.stderr


def test_curl_pipe_sh_depuis_un_terminal_sur_macos(tmp_path, shell):
    """Chemin réel : script sur stdin, question posée sur le terminal, setup interactif."""
    host = macos_host(tmp_path)
    host.src = None  # checkout par défaut du contrat, sous HOME
    python = host.python("python3.12", venv=f'test -e "{host.marker}"', directory=host.brew_bin)
    proc = host.pipe(shell, FRONT_DOOR.read_text(encoding="utf-8"), answer="o\n")
    assert proc.returncode == 0, proc.stdout + proc.stderr

    calls = host.calls()
    assert "brew install python@3.12" in calls  # accepté au terminal, sans --yes
    assert f"installer-macos PYTHON={python} --mode local" in calls
    assert "evaruntime setup <terminal" in calls
    assert not any(call.startswith("sudo ") for call in calls)
    assert (host.home / "Library" / "Application Support" / "evaruntime" / "src" / ".git").is_dir()


# ── Bannière d'accueil et gestion des couleurs ───────────────────────────────

def _run_on_pty(shell: str, env: dict[str, str], *args: str) -> tuple[int, str]:
    """Lance `install.sh` avec stdout connecté à un vrai pty (pour `[ -t 1 ]`)."""
    try:
        master, slave = pty.openpty()
    except OSError as exc:  # pragma: no cover - environnement sans pty
        pytest.skip(f"pty indisponible : {exc}")
    chunks: list[bytes] = []

    def _collect() -> None:
        try:
            while data := os.read(master, 4096):
                chunks.append(data)
        except OSError:
            pass

    reader = threading.Thread(target=_collect, daemon=True)
    reader.start()
    proc = subprocess.Popen(
        [shell, str(FRONT_DOOR), *args],
        stdin=subprocess.DEVNULL,
        stdout=slave,
        stderr=subprocess.PIPE,
        env=env,
        start_new_session=True,
    )
    os.close(slave)
    try:
        _, _ = proc.communicate(timeout=30)
    finally:
        if proc.poll() is None:  # pragma: no cover - filet de sécurité
            proc.kill()
            proc.communicate()
        reader.join(timeout=5)
        os.close(master)
    return proc.returncode, b"".join(chunks).decode("utf-8", errors="replace")


def test_banniere_affichee_sans_echappement_hors_tty_et_absente_sous_help(tmp_path, shell):
    """La bannière tient en 80 colonnes, reste brute hors TTY et n'encombre pas --help."""
    host = macos_host(tmp_path)
    host.python("python3.12", directory=host.brew_bin)

    dry = host.run(shell, "--dry-run")
    assert dry.returncode == 0, dry.stderr
    assert "Sovereign LLM Control Plane" in dry.stdout
    assert "█████╗" in dry.stdout
    assert "\x1b" not in dry.stdout
    banner_lines = [
        line
        for line in dry.stdout.splitlines()
        if "██" in line or "╚═" in line or "Sovereign LLM Control Plane" in line
    ]
    assert len(banner_lines) == 7
    assert all(len(line) <= 78 for line in banner_lines)

    help_proc = host.run(shell, "--help")
    assert help_proc.returncode == 0, help_proc.stderr
    assert "Usage :" in help_proc.stdout  # contrôle positif
    assert "Sovereign LLM Control Plane" not in help_proc.stdout


def test_banniere_couleurs_sur_tty_et_respect_no_color(tmp_path, shell):
    """TrueColor, repli 256 couleurs et respect de NO_COLOR sur un vrai terminal."""
    host = macos_host(tmp_path)
    host.python("python3.12", directory=host.brew_bin)
    base_env = host.environ()

    rc_tc, out_tc = _run_on_pty(shell, {**base_env, "TERM": "xterm-256color", "COLORTERM": "truecolor"}, "--dry-run")
    assert rc_tc == 0, out_tc
    assert "\x1b[38;2;25;245;168m" in out_tc
    assert "\x1b[38;2;168;85;247m" in out_tc

    rc_256, out_256 = _run_on_pty(shell, {**base_env, "TERM": "xterm-256color"}, "--dry-run")
    assert rc_256 == 0, out_256
    assert "\x1b[38;5;49m" in out_256
    assert "\x1b[38;5;135m" in out_256

    rc_nc, out_nc = _run_on_pty(
        shell, {**base_env, "TERM": "xterm-256color", "COLORTERM": "truecolor", "NO_COLOR": "1"}, "--dry-run"
    )
    assert rc_nc == 0, out_nc
    assert "Sovereign LLM Control Plane" in out_nc  # contrôle positif
    assert "\x1b" not in out_nc
