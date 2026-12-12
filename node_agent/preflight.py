"""Préflight opératoire du node-agent, sans jamais afficher ses secrets."""
from __future__ import annotations

import argparse
import asyncio
import errno
import os
import ssl
import stat
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import httpx
from pydantic_settings import DotEnvSettingsSource

# Le préflight est exécuté directement depuis node_agent/ par les scripts de
# déploiement. Garder node_agent en premier évite de charger gateway/config.py,
# puis exposer les modules partagés de la gateway (dont llama_version).
_AGENT_DIR = Path(__file__).resolve().parent
_GATEWAY_DIR = _AGENT_DIR.parent / "gateway"
if str(_AGENT_DIR) not in sys.path:
    sys.path.insert(0, str(_AGENT_DIR))
if str(_GATEWAY_DIR) not in sys.path:
    sys.path.insert(1, str(_GATEWAY_DIR))

from config import AgentSettings, retired_settings_in
from llama_version import enforce_llama_min_build


def _read_env_file(env_file: Path) -> dict:
    """Valeurs brutes de l'EnvironmentFile, clés inconnues comprises."""
    return DotEnvSettingsSource(
        AgentSettings,
        env_file=env_file,
        env_file_encoding="utf-8",
    )()


def retired_settings_warning(env_file: Path) -> str | None:
    """Une ligne si l'EnvironmentFile définit encore des réglages retirés (CLU-008)."""
    retired = retired_settings_in(_read_env_file(env_file))
    if not retired:
        return None
    return (
        f"réglage(s) ignoré(s) par le node-agent : {', '.join(retired)} "
        f"(CLU-008, pas d'idle unload sur l'agent) ; retirez-les de {env_file}"
    )


def load_settings_file(env_file: Path) -> AgentSettings:
    """Charge exactement EnvironmentFile, sans override accidentel du shell appelant."""
    raw = _read_env_file(env_file)
    missing = [
        name for name, field in AgentSettings.model_fields.items()
        if field.is_required() and name not in raw
    ]
    if missing:
        raise ValueError(f"variables obligatoires absentes : {', '.join(missing)}")
    # Fournir explicitement tous les defaults en kwargs leur donne priorité sur
    # os.environ dans BaseSettings. Ainsi, même une variable ambiante invalide
    # ne peut ni remplacer ni compléter silencieusement le fichier ciblé.
    values = {
        name: field.get_default(call_default_factory=True)
        for name, field in AgentSettings.model_fields.items()
        if not field.is_required()
    }
    values.update(raw)
    return AgentSettings(_env_file=None, **values)


def validate_sensitive_file(path: Path, label: str) -> list[str]:
    """Refuse les secrets lisibles par tous ou modifiables par le groupe."""
    if not path.is_file():
        return [f"{label} introuvable : {path}"]
    mode = stat.S_IMODE(path.stat().st_mode)
    if mode & 0o027:
        return [
            f"permissions trop ouvertes pour {label} ({path}, mode {mode:04o}); "
            "attendu 0600 ou 0640 (jamais group-writable/world-readable)"
        ]
    return []


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _der_element(data: bytes, offset: int) -> tuple[int, int, int]:
    """Retourne (tag, début du contenu, fin du contenu) d'un élément DER."""
    tag = data[offset]
    length = data[offset + 1]
    start = offset + 2
    if length & 0x80:
        count = length & 0x7F
        length = int.from_bytes(data[start:start + count], "big")
        start += count
    if start + length > len(data):
        raise ValueError("DER tronqué")
    return tag, start, start + length


def certificate_not_after(cert_path: Path) -> datetime | None:
    """
    `notAfter` du premier certificat d'un PEM, ou None s'il est illisible
    (la sonde TLS signale déjà un certificat inutilisable). Lecture DER minimale
    en stdlib : ni dépendance ni API privée de `ssl`.
    """
    try:
        pem = cert_path.read_text(encoding="ascii")
        begin = pem.index("-----BEGIN CERTIFICATE-----")
        end = pem.index("-----END CERTIFICATE-----", begin)
        der = ssl.PEM_cert_to_DER_cert(pem[begin:end + 25])
        _, cert_start, _ = _der_element(der, 0)          # Certificate
        _, tbs_start, tbs_end = _der_element(der, cert_start)  # TBSCertificate
        offset = tbs_start
        tag, _, end_of = _der_element(der, offset)
        if tag == 0xA0:                                  # [0] version
            offset = end_of
        for _ in range(3):  # serial, signature, issuer; validity vient ensuite
            _, _, offset = _der_element(der, offset)
        tag, validity_start, _ = _der_element(der, offset)
        if tag != 0x30:
            return None
        _, _, offset = _der_element(der, validity_start)  # notBefore
        tag, start, end_of = _der_element(der, offset)    # notAfter
        text = der[start:end_of].decode("ascii")
        if tag == 0x17:    # UTCTime
            value = datetime.strptime(text, "%y%m%d%H%M%SZ")
        elif tag == 0x18:  # GeneralizedTime
            value = datetime.strptime(text, "%Y%m%d%H%M%SZ")
        else:
            return None
        return value.replace(tzinfo=timezone.utc)
    except (OSError, ValueError, IndexError, UnicodeError):
        return None


CERT_WARNING_DAYS = 30


def certificate_warnings(
    cert_path: Path | None, now: datetime | None = None
) -> list[str]:
    """
    Avertissements d'expiration du certificat TLS. Jamais une erreur : l'unité
    systemd exécute le préflight en ExecStartPre, et un nœud dont l'orchestrateur
    n'a pas `tls_verify` fonctionne avec un certificat expiré.
    """
    if cert_path is None:
        return []
    not_after = certificate_not_after(cert_path)
    if not_after is None:
        return []
    now = now or _utcnow()
    days = (not_after - now).days
    if not_after <= now:
        return [
            f"certificat TLS expiré depuis le {not_after:%Y-%m-%d} "
            f"({-days} jour(s)) : régénérez-le avant que l'orchestrateur "
            "n'impose la vérification TLS"
        ]
    if days < CERT_WARNING_DAYS:
        return [
            f"certificat TLS expire le {not_after:%Y-%m-%d} "
            f"(dans {days} jour(s)) : prévoyez son renouvellement"
        ]
    return []


def validate_runtime_files(configured: AgentSettings) -> list[str]:
    """Retourne les problèmes de fichiers/périphériques détectables avant systemd."""
    errors: list[str] = []
    try:
        configured.validate_runtime_security()
    except RuntimeError as exc:
        errors.append(str(exc))

    binary = configured.llama_server_bin
    if not binary.is_file():
        errors.append(f"llama-server introuvable : {binary}")
    elif not os.access(binary, os.X_OK):
        errors.append(f"llama-server non exécutable : {binary}")

    if configured.agent_tls_cert is not None and not configured.agent_tls_cert.is_file():
        errors.append(f"certificat TLS introuvable : {configured.agent_tls_cert}")
    if configured.agent_tls_key is not None:
        errors.extend(validate_sensitive_file(configured.agent_tls_key, "clé TLS"))

    for directory in configured.allowed_model_dirs_list():
        model_dir = Path(directory)
        if not model_dir.is_dir():
            errors.append(f"répertoire de modèles introuvable : {model_dir}")
        elif not os.access(model_dir, os.R_OK | os.X_OK):
            errors.append(f"répertoire de modèles non lisible : {model_dir}")

    return errors


async def validate_runtime_version(configured: AgentSettings) -> list[str]:
    """Atteste le plancher de build avant toute activation du service."""
    minimum = configured.llama_server_min_build
    if minimum <= 0:
        return [
            "LLAMA_SERVER_MIN_BUILD doit être un entier strictement positif en "
            "production; fournissez le build minimal patché validé par votre "
            "procédure de qualification"
        ]

    binary = configured.llama_server_bin
    # Les erreurs de présence/permissions sont déjà précises dans
    # validate_runtime_files ; ne pas ajouter un second diagnostic trompeur.
    if not binary.is_file() or not os.access(binary, os.X_OK):
        return []

    if await enforce_llama_min_build(binary, minimum):
        return []
    return [
        f"version de llama-server non attestable ou inférieure au build minimal "
        f"{minimum} : {binary}"
    ]


def _local_agent_client(configured: AgentSettings, timeout: float) -> httpx.AsyncClient:
    """Client vers l'agent local : certificat épinglé, aucun proxy d'environnement."""
    # Le certificat est ÉPINGLÉ plutôt que non vérifié : la sonde porte
    # AGENT_SECRET, le secret partagé qui contrôle tous les nœuds. Avec
    # `verify=False`, n'importe quel processus local capable de se lier au port
    # (agent arrêté, port libre) recevait ce secret — la sonde prouvait qu'un
    # serveur répondait, pas que c'était le bon.
    #
    # `check_hostname=False` est volontaire et sans perte ici : l'appel vise
    # 127.0.0.1/::1 (cf. local_health_url) alors que le certificat est émis pour
    # le nom du nœud. Ce qu'on authentifie, c'est la clé publique épinglée, pas
    # le nom d'hôte de la boucle locale.
    #
    # Les réglages par défaut de `create_default_context` changent avec Python et
    # visent une PKI publique, pas un certificat épinglé. Sans PARTIAL_CHAIN,
    # Python < 3.13 exige une chaîne jusqu'à une racine auto-signée : un certificat
    # d'AC (feuille seule, fullchain sans racine) échouait. Avec X509_STRICT,
    # actif dès 3.13, une racine sans keyUsage ou un auto-signé sans identifiant
    # de clé échouait. Dans les deux cas, chaque sonde ratait et `update-agent.sh`
    # repartait en rollback sur un nœud sain.
    context = ssl.create_default_context(cafile=str(configured.agent_tls_cert))
    context.check_hostname = False
    context.verify_flags |= ssl.VERIFY_X509_PARTIAL_CHAIN
    context.verify_flags &= ~ssl.VERIFY_X509_STRICT
    # trust_env=False : la sonde porte AGENT_SECRET vers 127.0.0.1/::1. Un
    # HTTPS_PROXY d'environnement la détournerait vers un proxy (httpx route
    # aussi le loopback) et casserait la mise à jour, avec un risque de fuite
    # si le proxy peut intercepter TLS.
    return httpx.AsyncClient(verify=context, timeout=timeout, trust_env=False)


def _auth_headers(configured: AgentSettings, secret: str | None = None) -> dict[str, str]:
    return {"Authorization": f"Bearer {secret or configured.agent_secret}"}


async def _get_health(client: httpx.AsyncClient, url: str, headers: dict) -> dict:
    response = await client.get(url, headers=headers)
    response.raise_for_status()
    body = response.json()
    if body.get("status") != "ok" or body.get("loaded_model_ids") is None:
        raise RuntimeError(f"réponse health invalide sur {url}")
    return body


async def check_local_health(
    configured: AgentSettings, timeout: float, *, secret: str | None = None
) -> None:
    """
    Vérifie l'agent local après restart sans exposer AGENT_SECRET à `ps`.

    `secret` : jeton à présenter à la place d'AGENT_SECRET (preuve que l'agent
    en service accepte AGENT_SECRET_NEXT, SEC-023).
    """
    async with _local_agent_client(configured, timeout) as client:
        await _get_health(
            client, local_health_url(configured), _auth_headers(configured, secret)
        )


# Code de sortie de `--wait-idle` quand des générations tournent encore au
# terme de --drain-timeout (update-agent.sh le reprend tel quel).
EXIT_BUSY = 3
# Activité de l'agent impossible à établir alors qu'il écoute (secret refusé,
# certificat différent, réponse illisible, délai dépassé) : ne pas l'arrêter.
EXIT_ACTIVITY_UNKNOWN = 4


def _exception_chain(exc: BaseException):
    """Exceptions liées (cause, contexte, groupes), sans boucle."""
    seen: set[int] = set()
    stack = [exc]
    while stack:
        current = stack.pop()
        if current is None or id(current) in seen:
            continue
        seen.add(id(current))
        yield current
        stack.extend((current.__cause__, current.__context__))
        stack.extend(getattr(current, "exceptions", ()) or ())


def _nothing_listening(exc: BaseException) -> bool:
    """
    Vrai SEULEMENT pour un refus de connexion : aucun agent n'écoute, donc
    aucune génération à interrompre. Une erreur TLS est aussi un ConnectError
    pour httpx : elle ne compte pas.
    """
    if not isinstance(exc, httpx.ConnectError):
        return False
    chain = list(_exception_chain(exc))
    if any(isinstance(item, ssl.SSLError) for item in chain):
        return False
    return any(
        isinstance(item, ConnectionRefusedError)
        or getattr(item, "errno", None) == errno.ECONNREFUSED
        for item in chain
    )


def _unknown_activity_reason(exc: BaseException, configured: AgentSettings) -> str:
    """Cause lisible, sans jamais citer le secret ni le corps de la réponse."""
    if isinstance(exc, httpx.HTTPStatusError):
        code = exc.response.status_code
        if code in (401, 403):
            return (
                f"l'agent refuse l'AGENT_SECRET de l'EnvironmentFile (HTTP {code}) : "
                "fichier modifié sans redémarrer l'agent (rotation en cours ?)"
            )
        return f"réponse HTTP {code} de l'agent"
    chain = list(_exception_chain(exc))
    if any(isinstance(item, ssl.SSLError) for item in chain):
        return (
            "le certificat présenté par l'agent n'est pas AGENT_TLS_CERT "
            f"({configured.agent_tls_cert}) : certificat renouvelé sans redémarrer "
            "l'agent, ou autre processus sur le port"
        )
    if isinstance(exc, httpx.TimeoutException):
        return "l'agent ne répond pas dans le délai imparti"
    if isinstance(exc, ValueError):
        return "réponse illisible de l'agent"
    return f"erreur {type(exc).__name__}"


def _busy_models(loaded: list, metrics: object) -> list[str]:
    """
    Modèles dont l'activité n'est pas PROUVÉE nulle. Inconnu = occupé : un
    modèle absent de /agent/metrics est en chargement ou son llama-server ne
    répond plus ; un compteur absent (runtime sans `--metrics`) ne prouve rien.
    """
    samples = metrics if isinstance(metrics, dict) else {}
    busy = []
    for model_id in map(str, loaded):
        sample = samples.get(model_id)
        counters = (
            [sample.get("requests_processing"), sample.get("requests_deferred")]
            if isinstance(sample, dict) else [None]
        )
        if not all(
            isinstance(value, (int, float)) and not isinstance(value, bool) and value == 0
            for value in counters
        ):
            busy.append(model_id)
    return busy


async def wait_until_idle(
    configured: AgentSettings,
    *,
    drain_timeout: float,
    poll_interval: float,
    timeout: float,
) -> int:
    """
    Attend qu'aucun llama-server de l'agent local ne traite de requête (OPS-032).

    Lit `loaded_model_ids` (/agent/health) puis `requests_processing` et
    `requests_deferred` (/agent/metrics, llama-server lancé avec `--metrics`) :
    deux routes que servent déjà les agents en place, donc la mise à jour depuis
    une version antérieure est protégée elle aussi. Le secret est lu dans
    l'EnvironmentFile par ce processus : jamais en ligne de commande.

    0 : inactif, ou connexion refusée (rien n'écoute, donc rien à
    interrompre) ; EXIT_BUSY : toujours occupé au terme de `drain_timeout` ;
    EXIT_ACTIVITY_UNKNOWN : toute autre erreur (secret refusé, certificat
    différent, réponse illisible, délai) — on n'arrête pas un agent qui sert
    peut-être.
    """
    health_url = local_health_url(configured)
    metrics_url = health_url.rsplit("/", 1)[0] + "/metrics"
    headers = _auth_headers(configured)
    deadline = time.monotonic() + drain_timeout
    async with _local_agent_client(configured, timeout) as client:
        while True:
            try:
                loaded = (await _get_health(client, health_url, headers))[
                    "loaded_model_ids"
                ]
                busy: list[str] = []
                if loaded:
                    response = await client.get(metrics_url, headers=headers)
                    response.raise_for_status()
                    busy = _busy_models(loaded, response.json())
            except Exception as exc:
                if _nothing_listening(exc):
                    # Rien n'écoute : agent arrêté ou pas encore démarré, aucune
                    # génération à interrompre (comportement historique).
                    print(
                        "[AVERTISSEMENT] Agent local injoignable (connexion "
                        "refusée) : aucune génération à attendre."
                    )
                    return 0
                # L'agent écoute peut-être et sert peut-être : ne pas conclure
                # « inactif » sur une réponse qu'on ne sait pas lire.
                print(
                    "[ERREUR] Activité de l'agent local inconnue : "
                    f"{_unknown_activity_reason(exc, configured)}. Rien n'a été "
                    "modifié ; corrigez la cause, ou --force pour arrêter l'agent "
                    "quand même (générations interrompues)."
                )
                return EXIT_ACTIVITY_UNKNOWN
            if not busy:
                print("[OK] Aucune génération en cours sur l'agent local.")
                return 0
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                print(
                    "[ERREUR] Générations toujours en cours après "
                    f"{drain_timeout:g} s : {', '.join(busy)}"
                )
                return EXIT_BUSY
            print(
                f"[INFO] Générations en cours ({', '.join(busy)}) : "
                f"attente encore {remaining:.0f} s au plus."
            )
            await asyncio.sleep(min(poll_interval, remaining))


def local_health_url(configured: AgentSettings) -> str:
    """Construit une sonde valide pour wildcard, bind précis, IPv4 ou IPv6."""
    host = configured.agent_host
    if host == "0.0.0.0":
        host = "127.0.0.1"
    elif host == "::":
        host = "::1"
    if ":" in host:
        host = f"[{host}]"
    return f"https://{host}:{configured.agent_port}/agent/health"


def main() -> int:
    parser = argparse.ArgumentParser(description="Valide le déploiement node-agent")
    parser.add_argument("--env", type=Path, required=True, help="EnvironmentFile systemd")
    parser.add_argument("--check-health", action="store_true", help="sonde aussi l'agent local")
    parser.add_argument("--timeout", type=float, default=10.0)
    parser.add_argument(
        "--use-next-secret",
        action="store_true",
        help=(
            "avec --check-health : s'authentifier avec AGENT_SECRET_NEXT, pour "
            "prouver que l'agent en service l'accepte avant de basculer la gateway"
        ),
    )
    parser.add_argument(
        "--wait-idle",
        action="store_true",
        help=(
            "attend qu'aucune génération ne tourne sur l'agent local, puis sort "
            f"(0 ; {EXIT_BUSY} si toujours occupé après --drain-timeout ; "
            f"{EXIT_ACTIVITY_UNKNOWN} si l'activité ne peut pas être établie)"
        ),
    )
    parser.add_argument("--drain-timeout", type=float, default=300.0)
    parser.add_argument("--poll-interval", type=float, default=5.0)
    args = parser.parse_args()

    if not args.env.is_file():
        parser.error(f"fichier env introuvable : {args.env}")
    if args.use_next_secret and not args.check_health:
        parser.error("--use-next-secret exige --check-health")

    if args.wait_idle:
        if args.drain_timeout < 0 or args.poll_interval <= 0:
            parser.error("--drain-timeout doit être >= 0 et --poll-interval > 0")
        try:
            configured = load_settings_file(args.env)
        except Exception as exc:
            print(f"[ERREUR] Configuration invalide : {exc}")
            return 1
        return asyncio.run(
            wait_until_idle(
                configured,
                drain_timeout=args.drain_timeout,
                poll_interval=args.poll_interval,
                timeout=args.timeout,
            )
        )

    try:
        configured = load_settings_file(args.env)
        errors = validate_runtime_files(configured)
        errors.extend(asyncio.run(validate_runtime_version(configured)))
        errors.extend(validate_sensitive_file(args.env, "EnvironmentFile"))
    except Exception as exc:
        print(f"[ERREUR] Configuration invalide : {exc}")
        return 1

    # Informatifs : n'affectent jamais le code de sortie (cf. certificate_warnings).
    retired = retired_settings_warning(args.env)
    if retired is not None:
        print(f"[AVERTISSEMENT] {retired}")
    for warning in certificate_warnings(configured.agent_tls_cert):
        print(f"[AVERTISSEMENT] {warning}")

    if errors:
        for error in errors:
            print(f"[ERREUR] {error}")
        return 1

    if args.check_health:
        probe_secret = None
        if args.use_next_secret:
            if not configured.agent_secret_next_enabled():
                print(
                    f"[ERREUR] --use-next-secret : AGENT_SECRET_NEXT absent de {args.env}."
                )
                return 1
            probe_secret = configured.agent_secret_next
        try:
            asyncio.run(
                check_local_health(configured, args.timeout, secret=probe_secret)
            )
        except httpx.HTTPStatusError as exc:
            if args.use_next_secret and exc.response.status_code in (401, 403):
                # Agent antérieur à SEC-023 (il ignore AGENT_SECRET_NEXT) ou
                # pas redémarré depuis l'ajout de la variable.
                print(
                    "[ERREUR] L'agent en service refuse AGENT_SECRET_NEXT "
                    f"(HTTP {exc.response.status_code}) : agent antérieur à la "
                    "rotation sans coupure, ou pas redémarré depuis l'ajout. "
                    "Ne basculez pas la gateway vers ce secret."
                )
            else:
                print(f"[ERREUR] Health-check node-agent : {exc}")
            return 1
        except Exception as exc:
            print(f"[ERREUR] Health-check node-agent : {exc}")
            return 1
        if args.use_next_secret:
            print("[OK] L'agent en service accepte AGENT_SECRET_NEXT.")

    last_port = configured.base_llama_port + configured.max_loaded_models - 1
    print(
        "[OK] node-agent valide : "
        f"node={configured.node_id}, control={configured.agent_host}:{configured.agent_port}, "
        f"data={configured.llama_server_host}:{configured.base_llama_port}-{last_port}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
