"""
Attestation d'intégrité des artefacts GGUF — SEC-ART-001 / CLU-002.

Le SHA-256 déclaré dans ``models.yaml`` n'était vérifié qu'au démarrage :
un GGUF remplacé après coup était chargé sans nouvelle attestation. Ce module
fournit l'attestation unique utilisée :

- au démarrage (``main._validate_inference_runtime``) ;
- à chaque transition vers LOADING (``ServerManager._load_and_signal``),
  fail-closed juste avant le lancement du sous-processus llama-server ;
- dans le node agent, avant réservation de port (CLU-002).

Propriétés :

- hachage hors event loop (``asyncio.to_thread``) : ``/health``, unload et
  heartbeat du node agent restent réactifs pendant le hash d'un GGUF de
  plusieurs Go ;
- cache attesté clé sur ``(chemin résolu, empreinte déclarée)`` confronté à
  l'identité fichier ``(st_dev, st_ino, st_size, st_mtime_ns, st_ctime_ns)`` :
  un fichier inchangé n'est pas re-haché tant que son entrée reste dans le
  cache borné, un fichier modifié — ou une empreinte déclarée différente
  (édition YAML + reload) — est toujours re-vérifié. ``st_ctime_ns`` est mis à
  jour par le noyau à chaque écriture ou ``utime`` et n'est pas forgeable sans
  privilèges root : une réécriture à taille constante suivie d'une
  restauration de ``mtime_ns`` est donc détectée. Les opérateurs root ou
  privilégiés restent hors du modèle de menace ;
- single-flight : un seul hachage en vol par clé et par event loop, porté par une tâche
  indépendante des appelants ; les annulations des appelants n'abandonnent
  donc pas un hachage en cours et les appelants concurrents partagent le même
  résultat ;
- re-stat après hachage : un fichier substitué pendant le hachage est refusé.
  Seule une falsification par un attaquant privilégié (root) reste hors modèle
  de menace.

Les messages d'erreur mentionnent le chemin : ils sont destinés aux journaux
et à l'orchestrateur (client de confiance de l'agent). Côté gateway, le point
d'appel ``ServerManager`` sanitise le message avant qu'il n'atteigne un client
OpenAI (cf. ``tests/test_load_error_sanitization.py``).
"""
from __future__ import annotations

import asyncio
import hashlib
import re
import threading
from dataclasses import dataclass
from pathlib import Path

from model_registry import DRAFT_CAPABLE_SPEC_TYPES, IntegrityError

# Taille de bloc pour le hachage incrémental (alignée sur model_registry).
_HASH_CHUNK_SIZE = 1024 * 1024

# Borne du cache : une entrée par (fichier, empreinte déclarée). Les entrées
# deviennent obsolètes dès que l'identité fichier change ; on évacue alors les
# plus anciennes pour borner la mémoire sur des hôtes très volatils.
_CACHE_MAX_ENTRIES = 512
_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")


@dataclass(frozen=True)
class _FileIdentity:
    """Identité matérielle d'un fichier — détecte toute substitution."""

    dev: int
    ino: int
    size: int
    mtime_ns: int
    ctime_ns: int


def _identity(st: object) -> _FileIdentity:
    return _FileIdentity(
        dev=st.st_dev,
        ino=st.st_ino,
        size=st.st_size,
        mtime_ns=st.st_mtime_ns,
        ctime_ns=st.st_ctime_ns,
    )


def _hash_file(path: Path) -> str:
    """Hachage SHA-256 par blocs de 1 Mo (thread worker — bloquant assumé)."""
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(_HASH_CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _hash_and_restat(path: Path, artifact_label: str = "GGUF") -> tuple[str, _FileIdentity]:
    """
    Hache le fichier par blocs puis revérifie son identité (thread worker).

    Lève OSError si le fichier disparaît ou devient illisible, IntegrityError
    s'il mute entre les deux stats — attestation refusée dans les deux cas.
    """
    before = _identity(path.stat())
    digest = _hash_file(path)
    after = _identity(path.stat())
    if after != before:
        raise IntegrityError(
            f"Fichier {artifact_label} muté pendant le hachage : {path} — "
            "attestation refusée."
        )
    return digest, after


# Cache attesté : {(chemin résolu, empreinte déclarée): identité attestée}.
_attested: dict[tuple[str, str], _FileIdentity] = {}
# Hachages en vol : {(chemin, empreinte): (id(loop), future, worker)}. L'id de
# boucle évite d'attendre une future attachée à un autre event loop (tests
# séquentiels, TestClient) — on repart alors sur un hachage propre à la boucle
# courante. Le worker est conservé pour que la tâche de fond ne soit pas
# collectée avant d'avoir livré le résultat.
_inflight: dict[tuple[str, str], tuple[int, asyncio.Future, asyncio.Task]] = {}
_guard = threading.Lock()


def reset_integrity_cache() -> None:
    """Vide cache et vols en cours — réservé aux tests."""
    with _guard:
        _attested.clear()
        _inflight.clear()


def _deliver_error(fut: asyncio.Future, error: Exception) -> None:
    """Propage un échec aux co-attendants sans « never retrieved » au GC."""
    if fut.done():
        return
    fut.set_exception(error)
    # Si aucun appelant n'attend la future (p.ex. déconnexion du client),
    # consommer l'exception évite un warning asyncio au moment du GC.
    fut.exception()


async def _run_attestation(
    *,
    key: tuple[str, str],
    declared: str,
    model_id: str,
    path: Path,
    artifact_label: str,
    fut: asyncio.Future,
) -> None:
    """Exécute un hachage single-flight indépendamment de ses appelants."""
    try:
        digest, attested = await asyncio.to_thread(
            _hash_and_restat, path, artifact_label
        )
    except OSError:
        error = IntegrityError(
            f"[{model_id}] Fichier {artifact_label} introuvable ou illisible pour "
            f"vérification d'intégrité : {path}"
        )
        with _guard:
            _deliver_error(fut, error)
    except BaseException as exc:
        # Un worker annulé (notamment lors de l'arrêt de la boucle) doit
        # réveiller ses appelants sans laisser une future pendante.
        with _guard:
            if isinstance(exc, Exception):
                _deliver_error(fut, exc)
            elif not fut.done():
                fut.cancel()
    else:
        if digest != declared:
            error = IntegrityError(
                f"[{model_id}] Empreinte SHA-256 non conforme pour {path} : "
                f"attendu {declared}, obtenu {digest}. Fichier {artifact_label} "
                "potentiellement corrompu ou substitué (SEC-ART-001)."
            )
            with _guard:
                _deliver_error(fut, error)
        else:
            with _guard:
                _attested[key] = attested
                if len(_attested) > _CACHE_MAX_ENTRIES:
                    _attested.pop(next(iter(_attested)))
                if not fut.done():
                    fut.set_result(declared)
    finally:
        with _guard:
            live = _inflight.get(key)
            if live is not None and live[1] is fut:
                _inflight.pop(key, None)


async def attest_file(
    path: Path | str,
    declared: str | None,
    *,
    model_id: str = "?",
    artifact_label: str = "GGUF",
) -> str:
    """
    Vérifie fail-closed l'empreinte SHA-256 d'un artefact.

    No-op (retourne "") si aucune empreinte n'est déclarée. Sinon :

    1. stat hors event loop → identité fichier courante ;
    2. cache attesté conforme → attestation déjà valable, aucun I/O lourd ;
    3. sinon worker de hachage hors event loop, single-flight par clé dans la
       boucle courante, re-stat après hachage, puis mise en cache uniquement si
       l'empreinte correspond.

    Lève IntegrityError si le fichier est absent, illisible, mute pendant le
    hachage ou ne correspond pas à l'empreinte déclarée.
    """
    if declared is None:
        return ""
    if not isinstance(declared, str):
        raise IntegrityError(
            f"[{model_id}] empreinte SHA-256 invalide pour le fichier "
            f"{artifact_label} : une chaîne de 64 caractères hexadécimaux est requise."
        )
    declared = declared.strip()
    if not _SHA256_RE.fullmatch(declared):
        raise IntegrityError(
            f"[{model_id}] empreinte SHA-256 invalide pour le fichier "
            f"{artifact_label} : 64 caractères hexadécimaux attendus."
        )
    declared = declared.lower()
    path = Path(path).resolve()
    key = (str(path), declared)
    loop = asyncio.get_running_loop()

    try:
        current = await asyncio.to_thread(path.stat)
    except OSError as exc:
        raise IntegrityError(
            f"[{model_id}] Fichier {artifact_label} introuvable ou illisible pour "
            f"vérification d'intégrité : {path}"
        ) from exc
    identity = _identity(current)

    with _guard:
        cached = _attested.get(key)
    if cached == identity:
        return declared

    # Single-flight : un seul hachage par clé et par boucle. Le worker est
    # indépendant de l'appelant qui a remporté la course : une annulation de
    # requête ne laisse donc pas un thread de hash orphelin face à un second
    # hachage concurrent.
    with _guard:
        entry = _inflight.get(key)
        if entry is not None and entry[0] == id(loop):
            fut = entry[1]
        else:
            fut = loop.create_future()
            worker = loop.create_task(
                _run_attestation(
                    key=key,
                    declared=declared,
                    model_id=model_id,
                    path=path,
                    artifact_label=artifact_label,
                    fut=fut,
                )
            )
            _inflight[key] = (id(loop), fut, worker)

    # shield : l'annulation d'un appelant ne doit pas annuler le résultat
    # partagé ni le worker de hachage dont dépendent les autres appelants.
    return await asyncio.shield(fut)


async def attest_gguf(model) -> str:
    """Vérifie l'empreinte SHA-256 du GGUF principal d'un modèle."""
    return await attest_file(
        model.path,
        getattr(model, "sha256", None),
        model_id=getattr(model, "id", "?"),
        artifact_label="GGUF",
    )


async def attest_model_artifacts(model) -> None:
    """
    Atteste tous les artefacts nécessaires au modèle avant son chargement.

    Les modèles texte gardent le comportement historique : un ``sha256`` absent
    signifie que l'attestation du GGUF est opt-in. Une définition ``vision`` est
    toutefois structurellement tenue de fournir un projecteur et son empreinte;
    le parseur du registre l'impose, et cette fonction conserve le garde-fou pour
    les objets construits hors registre (tests, adaptateurs ou code tiers).
    Un modèle draft (speculative.type='draft') doté d'un ``draft_sha256`` est
    également attesté fail-closed avant le lancement de llama-server.
    """
    await attest_gguf(model)

    capabilities = getattr(model, "capabilities", ()) or ()
    if "vision" in capabilities:
        mmproj_path = getattr(model, "mmproj_path", None)
        mmproj_sha256 = getattr(model, "mmproj_sha256", None)
        if mmproj_path is None or mmproj_sha256 is None:
            raise IntegrityError(
                f"[{getattr(model, 'id', '?')}] Projecteur multimodal (mmproj) incomplet : "
                "chemin et empreinte SHA-256 requis pour la capability vision."
            )
        await attest_file(
            mmproj_path,
            mmproj_sha256,
            model_id=getattr(model, "id", "?"),
            artifact_label="projecteur multimodal (mmproj)",
        )

    speculative = getattr(model, "speculative", None)
    if (
        speculative is not None
        and getattr(speculative, "type", None) in DRAFT_CAPABLE_SPEC_TYPES
        and getattr(speculative, "draft_sha256", None) is not None
    ):
        draft_path = getattr(speculative, "draft_path", None)
        if draft_path is None:
            raise IntegrityError(
                f"[{getattr(model, 'id', '?')}] Modèle draft (speculative) incomplet : "
                "draft_path requis avec draft_sha256."
            )
        await attest_file(
            draft_path,
            speculative.draft_sha256,
            model_id=getattr(model, "id", "?"),
            artifact_label="modèle draft (speculative)",
        )
