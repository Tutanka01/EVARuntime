"""Préflight opératoire du node-agent, sans jamais afficher ses secrets."""
from __future__ import annotations

import argparse
import asyncio
import os
import ssl
import stat
import sys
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


async def check_local_health(configured: AgentSettings, timeout: float) -> None:
    """Vérifie l'agent local après restart sans exposer AGENT_SECRET à `ps`."""
    url = local_health_url(configured)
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
    async with httpx.AsyncClient(
        verify=context, timeout=timeout, trust_env=False
    ) as client:
        response = await client.get(
            url,
            headers={"Authorization": f"Bearer {configured.agent_secret}"},
        )
    response.raise_for_status()
    body = response.json()
    if body.get("status") != "ok" or body.get("loaded_model_ids") is None:
        raise RuntimeError(f"réponse health invalide sur {url}")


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
    args = parser.parse_args()

    if not args.env.is_file():
        parser.error(f"fichier env introuvable : {args.env}")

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
        try:
            asyncio.run(check_local_health(configured, args.timeout))
        except Exception as exc:
            print(f"[ERREUR] Health-check node-agent : {exc}")
            return 1

    last_port = configured.base_llama_port + configured.max_loaded_models - 1
    print(
        "[OK] node-agent valide : "
        f"node={configured.node_id}, control={configured.agent_host}:{configured.agent_port}, "
        f"data={configured.llama_server_host}:{configured.base_llama_port}-{last_port}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
