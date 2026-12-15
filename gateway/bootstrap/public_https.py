"""Transport HTTPS public épinglé, commun aux artefacts runtime et modèles."""
from __future__ import annotations

import http.client
import ipaddress
import socket
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Protocol
from urllib.parse import urlsplit


class PublicHttpsError(ValueError):
    """L'URL, sa résolution ou sa destination n'est pas publiquement routable."""


AddressInfo = tuple[int, int, int, str, tuple[Any, ...]]
Resolver = Callable[[str, int], Sequence[AddressInfo]]


def require_public_ip(
    address: ipaddress.IPv4Address | ipaddress.IPv6Address,
    label: str,
) -> None:
    """Refuse toute adresse qui n'est pas routable sur l'Internet public."""
    if (
        not address.is_global
        or address.is_private
        or address.is_loopback
        or address.is_link_local
        or address.is_multicast
        or address.is_unspecified
        or address.is_reserved
    ):
        raise PublicHttpsError(
            f"destination d'artefact refusée ({label}) : adresse privée, locale, "
            "réservée ou non routable"
        )


def validate_url(url: Any) -> str:
    """Valide une URL HTTPS sans identifiants ni destination littérale locale."""
    if not isinstance(url, str) or not url.strip():
        raise PublicHttpsError("URL d'artefact absente : rien à télécharger")
    try:
        parts = urlsplit(url.strip())
        parts.port
    except ValueError as exc:
        raise PublicHttpsError(
            "URL d'artefact refusée : autorité ou port invalide"
        ) from exc
    if parts.scheme != "https":
        raise PublicHttpsError(
            f"URL d'artefact refusée ({parts.scheme or 'sans schéma'}://…) : "
            "seul HTTPS est admis"
        )
    if not parts.hostname:
        raise PublicHttpsError("URL d'artefact refusée : autorité HTTPS absente")
    if parts.username is not None or parts.password is not None:
        raise PublicHttpsError(
            "URL d'artefact refusée : elle porte des identifiants. Un secret dans "
            "une URL se retrouve dans les journaux et les rapports d'exécution."
        )
    hostname = parts.hostname.rstrip(".").lower()
    if hostname == "localhost" or hostname.endswith(".localhost"):
        raise PublicHttpsError(
            "URL d'artefact refusée : une destination locale n'est pas admise"
        )
    try:
        address = ipaddress.ip_address(hostname)
    except ValueError:
        pass
    else:
        require_public_ip(address, hostname)
    return url.strip()


def system_resolve(host: str, port: int) -> Sequence[AddressInfo]:
    """Résolution système isolée derrière une interface injectable."""
    return socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)


def resolve_public_addresses(
    host: str,
    port: int,
    resolver: Resolver = system_resolve,
) -> tuple[AddressInfo, ...]:
    """
    Résout une fois et refuse toute réponse DNS vide, invalide ou mixte.

    Connexion directe seulement : derrière un proxy, c'est lui qui résout. Un nom
    public introuvable est le symptôme ordinaire d'un hôte qui n'a qu'un proxy
    pour sortir : le message dit alors comment en désigner un.
    """
    try:
        candidates = tuple(resolver(host, port))
    except (OSError, UnicodeError) as exc:
        raise PublicHttpsError(
            f"résolution DNS impossible pour la source d'artefact {host!r}{connection_hint(None)}"
        ) from exc
    if not candidates:
        raise PublicHttpsError(
            f"résolution DNS vide pour la source d'artefact {host!r}"
        )

    validated: list[AddressInfo] = []
    seen: set[tuple[int, tuple[Any, ...]]] = set()
    for candidate in candidates:
        try:
            family, socktype, proto, canonname, sockaddr = candidate
            address = ipaddress.ip_address(sockaddr[0])
        except (IndexError, TypeError, ValueError) as exc:
            raise PublicHttpsError(
                f"réponse DNS invalide pour la source d'artefact {host!r}"
            ) from exc
        require_public_ip(address, f"{host} → {address}")
        key = (family, sockaddr)
        if key not in seen:
            validated.append((family, socktype, proto, canonname, sockaddr))
            seen.add(key)
    return tuple(validated)


class PinnedHTTPSConnection(http.client.HTTPSConnection):
    """Connexion TCP épinglée, avec certificat et SNI sur le hostname initial."""

    def __init__(
        self,
        host: str,
        port: int,
        addresses: Sequence[AddressInfo],
        timeout: float,
    ) -> None:
        super().__init__(host, port=port, timeout=timeout)
        self._addresses = tuple(addresses)

    def connect(self) -> None:
        sock: socket.socket | None = None
        last_error: OSError | None = None
        for family, socktype, proto, _canonname, sockaddr in self._addresses:
            candidate: socket.socket | None = None
            try:
                candidate = socket.socket(family, socktype, proto)
                candidate.settimeout(self.timeout)
                if self.source_address:
                    candidate.bind(self.source_address)
                candidate.connect(sockaddr)
            except OSError as exc:
                last_error = exc
                if candidate is not None:
                    candidate.close()
                continue
            sock = candidate
            break
        if sock is None:
            raise last_error or OSError("aucune adresse publique joignable")

        try:
            self.sock = sock
            if self._tunnel_host:
                self._tunnel()
            self.sock = self._context.wrap_socket(
                self.sock,
                server_hostname=self.host,
            )
        except BaseException:
            sock.close()
            self.sock = None
            raise


class HTTPSConnectionLike(Protocol):
    def request(self, method: str, url: str, *, headers: dict[str, str]) -> None:
        ...

    def getresponse(self) -> Any:
        ...

    def close(self) -> None:
        ...


ConnectionFactory = Callable[
    [str, int, Sequence[AddressInfo], float],
    HTTPSConnectionLike,
]


def pinned_connection_factory(
    host: str,
    port: int,
    addresses: Sequence[AddressInfo],
    timeout: float,
) -> HTTPSConnectionLike:
    return PinnedHTTPSConnection(host, port, addresses, timeout)


# ── Proxy sortant désigné par l'opérateur ─────────────────────────────────────
#
# Derrière un proxy d'entreprise, la connexion directe et épinglée ci-dessus est
# impossible : l'hôte ne joint (et souvent ne résout) rien d'externe. Le proxy
# n'est jamais lu dans l'environnement par ce module : l'appelant le désigne.
# Ce qui tient toujours : `validate_url` à chaque saut, TLS de bout en bout
# (certificat et SNI de la destination, le proxy ne voit qu'un tunnel) et
# l'empreinte épinglée du contenu. Ce qui est délégué au proxy : la résolution
# du nom, donc le refus d'une destination qui résoudrait vers une adresse privée.

@dataclass(frozen=True)
class Proxy:
    """Proxy HTTP (`http://hôte:port`), sans identifiants : affichable et journalisable."""
    host: str
    port: int

    def __str__(self) -> str:
        host = f"[{self.host}]" if ":" in self.host else self.host
        return f"http://{host}:{self.port}"


def parse_proxy(value: Any) -> Proxy:
    """`http://hôte:port` ou `hôte:port`. Le message d'erreur ne recopie jamais la valeur."""
    text = value.strip() if isinstance(value, str) else ""
    if not text:
        raise PublicHttpsError("proxy absent")
    if "://" not in text:
        text = f"http://{text}"
    try:
        parts = urlsplit(text)
        port = parts.port
    except ValueError as exc:
        raise PublicHttpsError("proxy invalide : hôte ou port illisible") from exc
    if parts.scheme.lower() != "http":
        raise PublicHttpsError(
            f"proxy {parts.scheme}:// non pris en charge : seul un proxy HTTP (http://hôte:port) l'est"
        )
    if parts.username is not None or parts.password is not None:
        raise PublicHttpsError(
            "proxy avec identifiants non pris en charge : un secret dans une URL finit "
            "dans les journaux"
        )
    if not parts.hostname or port is None:
        raise PublicHttpsError("proxy invalide : attendu http://hôte:port, port compris")
    if parts.path not in ("", "/") or parts.query or parts.fragment:
        raise PublicHttpsError("proxy invalide : attendu http://hôte:port, sans chemin")
    return Proxy(parts.hostname, port)


def tunnel_connection(proxy: Proxy, host: str, port: int, timeout: float) -> HTTPSConnectionLike:
    """
    Connexion HTTPS vers `host:port` par un tunnel `CONNECT` ouvert sur le proxy.

    Bibliothèque standard telle quelle : TCP vers le proxy, `CONNECT`, puis TLS
    avec le certificat et le SNI de la destination, vérifiés comme en direct.
    """
    connection = http.client.HTTPSConnection(proxy.host, proxy.port, timeout=timeout)
    connection.set_tunnel(host, port)
    return connection


def connection_hint(proxy: Proxy | None) -> str:
    """Suffixe d'un message d'échec de connexion : le proxy employé, ou comment en désigner un."""
    if proxy is not None:
        return f" (via le proxy {proxy})"
    return (
        " — hôte derrière un proxy sortant ? Renseignez DOWNLOAD_PROXY=http://hôte:port "
        "dans le fichier d'environnement du service, puis redémarrez-le : la console "
        "d'administration ne voit pas le proxy du shell"
    )


__all__ = [
    "AddressInfo",
    "ConnectionFactory",
    "HTTPSConnectionLike",
    "PinnedHTTPSConnection",
    "Proxy",
    "PublicHttpsError",
    "Resolver",
    "connection_hint",
    "parse_proxy",
    "pinned_connection_factory",
    "tunnel_connection",
    "require_public_ip",
    "resolve_public_addresses",
    "system_resolve",
    "validate_url",
]
