"""
Proxy sortant des téléchargements de l'opérateur (`public_https`, les deux transports, `quickstart`).

Le tunnel est exercé pour de vrai, contre un faux proxy local en socket : ce qui
est prouvé, c'est que la connexion TCP part vers le proxy, que la destination
n'est jamais résolue sur l'hôte, et que TLS commence après le `CONNECT` avec le
SNI de la destination. La vérification du certificat est celle de la
bibliothèque standard ; elle n'est pas rejouée ici.
"""
from __future__ import annotations

import asyncio
import socket
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from bootstrap import downloader, public_https
from bootstrap import quickstart as qs
from bootstrap import runtime_installer as ri

DESTINATION = "objects.example.test"


class FakeProxy:
    """Un proxy HTTP d'une seule connexion : note le `CONNECT`, répond, note ce qui suit, ferme."""

    def __init__(self, status: str = "200 Connection established") -> None:
        self._status = status
        self._server = socket.create_server(("127.0.0.1", 0))
        self.port = self._server.getsockname()[1]
        self.request = b""
        self.after = b""
        self._thread = threading.Thread(target=self._serve, daemon=True)

    def __enter__(self) -> "FakeProxy":
        self._thread.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        self._thread.join(timeout=5)
        self._server.close()

    @property
    def proxy(self) -> public_https.Proxy:
        return public_https.Proxy("127.0.0.1", self.port)

    def _serve(self) -> None:
        self._server.settimeout(5)
        try:
            client, _ = self._server.accept()
        except OSError:
            return
        with client:
            client.settimeout(2)
            try:
                while b"\r\n\r\n" not in self.request:
                    block = client.recv(4096)
                    if not block:
                        return
                    self.request += block
                client.sendall(f"HTTP/1.1 {self._status}\r\n\r\n".encode())
                while DESTINATION.encode() not in self.after:
                    block = client.recv(4096)
                    if not block:
                        return
                    self.after += block
            except OSError:
                return


def _never_resolve(host: str, port: int):
    raise AssertionError(f"résolution locale de {host}:{port} : derrière un proxy, c'est lui qui résout")


def _never_connect(*_args: object):
    raise AssertionError("connexion directe ouverte alors qu'un proxy est désigné")


# ── Désignation ───────────────────────────────────────────────────────────────

@pytest.mark.parametrize("value, expected", [
    ("http://proxy.example.test:3128", "http://proxy.example.test:3128"),
    ("http://proxy.example.test:3128/", "http://proxy.example.test:3128"),
    ("  proxy.example.test:8080 ", "http://proxy.example.test:8080"),
    ("http://10.0.0.5:3128", "http://10.0.0.5:3128"),             # un proxy d'entreprise est privé
    ("http://[fd00::5]:3128", "http://[fd00::5]:3128"),
])
def test_parse_proxy_accepts_the_usual_forms(value, expected):
    assert str(public_https.parse_proxy(value)) == expected


@pytest.mark.parametrize("value, reason", [
    ("", "absent"),
    ("http://proxy.example.test", "port compris"),
    ("https://proxy.example.test:3128", "https://"),
    ("socks5://proxy.example.test:1080", "socks5://"),
    ("http://alice:s3cret@proxy.example.test:3128", "identifiants"),
    ("http://proxy.example.test:3128/chemin", "sans chemin"),
    ("http://proxy.example.test:port", "illisible"),
])
def test_parse_proxy_refuses_without_echoing_the_value(value, reason):
    with pytest.raises(public_https.PublicHttpsError) as exc:
        public_https.parse_proxy(value)
    assert reason in str(exc.value)
    assert "s3cret" not in str(exc.value) and "alice" not in str(exc.value)


# ── Tunnel ────────────────────────────────────────────────────────────────────

def test_tunnel_reaches_the_proxy_then_starts_tls_for_the_destination():
    with FakeProxy() as fake:
        connection = public_https.tunnel_connection(fake.proxy, DESTINATION, 443, 5)
        # Le faux proxy ne relaie rien : la poignée de main TLS échoue, après le CONNECT.
        with pytest.raises(OSError):
            connection.request("GET", "/fichier", headers={})
        connection.close()

    assert fake.request.startswith(f"CONNECT {DESTINATION}:443 HTTP/1.".encode())
    assert fake.after[:1] == b"\x16", "un ClientHello TLS doit suivre le CONNECT, jamais du HTTP en clair"
    assert DESTINATION.encode() in fake.after, "SNI de la destination, pas du proxy"
    assert b"GET /fichier" not in fake.request + fake.after


def test_tunnel_refused_by_the_proxy_is_reported_with_its_status():
    with FakeProxy("407 Proxy Authentication Required") as fake:
        connection = public_https.tunnel_connection(fake.proxy, DESTINATION, 443, 5)
        with pytest.raises(OSError, match="407"):
            connection.request("GET", "/fichier", headers={})
        connection.close()
    assert fake.after == b""


# ── Transports ────────────────────────────────────────────────────────────────

class _Response:
    def __init__(self, status: int, body: bytes = b"", location: str | None = None) -> None:
        self.status = status
        self.headers = {} if location is None else {"Location": location}
        self._body = body

    def getheader(self, name: str):
        return self.headers.get(name)

    def read(self, _size: int = -1) -> bytes:
        body, self._body = self._body, b""
        return body

    def close(self) -> None:
        pass


class _Tunnels:
    """Remplace `tunnel_connection` : note chaque tunnel demandé et sert des réponses prêtes."""

    def __init__(self, responses: list[_Response]) -> None:
        self.responses = responses
        self.calls: list[tuple[str, str, int]] = []
        self.requests: list[str] = []

    def __call__(self, proxy, host, port, timeout):
        self.calls.append((str(proxy), host, port))
        tunnels = self

        class Connection:
            def request(self, method, url, *, headers):
                tunnels.requests.append(f"{method} {url}")

            def getresponse(self):
                return tunnels.responses.pop(0)

            def close(self):
                pass
        return Connection()


PROXY = public_https.Proxy("proxy.example.test", 3128)


def test_model_transport_tunnels_and_never_resolves_locally(monkeypatch):
    tunnels = _Tunnels([_Response(200, b"modele")])
    monkeypatch.setattr(public_https, "tunnel_connection", tunnels)
    transport = downloader.UrllibTransport(
        proxy=PROXY, resolver=_never_resolve, connection_factory=_never_connect,
    )

    async def exercise() -> bytes:
        opened = await transport.open(f"https://{DESTINATION}/a.gguf?sig=x", {})
        body = b"".join([chunk async for chunk in opened.chunks()])
        await opened.close()
        return body

    assert asyncio.run(exercise()) == b"modele"
    assert tunnels.calls == [("http://proxy.example.test:3128", DESTINATION, 443)]
    assert tunnels.requests == ["GET /a.gguf?sig=x"]


def test_runtime_transport_tunnels_each_hop_and_still_refuses_a_private_redirect(tmp_path, monkeypatch):
    tunnels = _Tunnels([
        _Response(302, location="https://cdn.example.test/archive.tar.gz"),
        _Response(200, b"archive"),
        _Response(302, location="https://169.254.169.254/latest/meta-data"),
    ])
    monkeypatch.setattr(public_https, "tunnel_connection", tunnels)
    transport = ri.UrllibTransport(proxy=PROXY, resolver=_never_resolve, connection_factory=_never_connect)

    written = asyncio.run(transport.fetch(f"https://{DESTINATION}/a.tar.gz", tmp_path / "a", max_bytes=100))
    assert written == 7 and (tmp_path / "a").read_bytes() == b"archive"
    assert [(host, port) for _proxy, host, port in tunnels.calls] == [
        (DESTINATION, 443), ("cdn.example.test", 443),
    ]

    # Le contrôle de l'URL reste appliqué à chaque saut : le proxy n'ouvre pas le réseau interne.
    with pytest.raises(ri.InstallError, match="privée"):
        asyncio.run(transport.fetch(f"https://{DESTINATION}/b.tar.gz", tmp_path / "b", max_bytes=100))
    assert len(tunnels.calls) == 3, "aucun tunnel vers la destination privée"


def test_without_proxy_the_transports_stay_direct_and_pinned(monkeypatch):
    """Contrôle : sans proxy désigné, aucun tunnel — la résolution épinglée reste le seul chemin."""
    monkeypatch.setattr(public_https, "tunnel_connection", _never_connect)
    resolved: list[str] = []

    def resolve(host: str, port: int):
        resolved.append(host)
        return ((socket.AF_INET, socket.SOCK_STREAM, 6, "", ("10.0.0.7", port)),)

    with pytest.raises(downloader.DownloadError, match="privée"):
        asyncio.run(downloader.UrllibTransport(resolver=resolve).open(f"https://{DESTINATION}/a", {}))
    assert resolved == [DESTINATION]


def test_connection_failure_names_the_proxy_or_says_how_to_set_one(tmp_path):
    with FakeProxy("403 Forbidden") as fake:
        transport = downloader.UrllibTransport(proxy=fake.proxy)
        with pytest.raises(downloader.DownloadError) as through:
            asyncio.run(transport.open(f"https://{DESTINATION}/a", {}))
    assert f"via le proxy http://127.0.0.1:{fake.port}" in str(through.value)

    def unreachable(*_args: object, **_kwargs: object):
        raise TimeoutError(110, "Connection timed out")

    direct = downloader.UrllibTransport(
        resolver=lambda _h, port: ((socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", port)),),
        connection_factory=lambda *_a: SimpleNamespace(request=unreachable, close=lambda: None),
    )
    with pytest.raises(downloader.DownloadError, match="DOWNLOAD_PROXY=http://hôte:port"):
        asyncio.run(direct.open(f"https://{DESTINATION}/a", {}))


def test_unresolvable_name_in_direct_mode_says_how_to_set_a_proxy():
    """Derrière un proxy d'entreprise, le DNS externe ne répond souvent pas : le message mène au proxy."""
    def no_dns(_host: str, _port: int):
        raise socket.gaierror(-2, "Name or service not known")

    direct = downloader.UrllibTransport(resolver=no_dns)
    with pytest.raises(downloader.DownloadError) as exc:
        asyncio.run(direct.open(f"https://{DESTINATION}/a", {}))
    assert "résolution DNS impossible" in str(exc.value)
    assert "DOWNLOAD_PROXY=http://hôte:port" in str(exc.value) and "redémarrez" in str(exc.value)


def test_runtime_download_timeout_says_how_to_set_a_proxy(tmp_path: Path):
    """Le cas relevé sur un hôte derrière un proxy : `[Errno 110] Connection timed out`, sans piste."""
    asset = SimpleNamespace(name="llama.tar.gz", url=f"https://{DESTINATION}/llama.tar.gz", size=1, sha256="0" * 64)

    class TimedOut:
        proxy = None

        async def fetch(self, url, destination, *, max_bytes):
            raise TimeoutError(110, "Connection timed out")

    with pytest.raises(qs.QuickstartError) as exc:
        qs._fetch_verified(asset, tmp_path, TimedOut())
    assert "Connection timed out" in str(exc.value) and "DOWNLOAD_PROXY" in str(exc.value)

    TimedOut.proxy = PROXY
    with pytest.raises(qs.QuickstartError) as exc:
        qs._fetch_verified(asset, tmp_path, TimedOut())
    assert "via le proxy http://proxy.example.test:3128" in str(exc.value)
    assert "DOWNLOAD_PROXY" not in str(exc.value)


# ── D'où vient le proxy ───────────────────────────────────────────────────────

def test_outbound_proxy_prefers_the_service_setting_then_the_environment():
    env = {"https_proxy": "http://env.example.test:3128", "HTTPS_PROXY": "http://upper.example.test:3128"}

    proxy, source = qs.outbound_proxy("http://conf.example.test:8080", env)
    assert (str(proxy), source) == ("http://conf.example.test:8080", "DOWNLOAD_PROXY")

    proxy, source = qs.outbound_proxy("", env)
    assert (str(proxy), source) == ("http://env.example.test:3128", "https_proxy de l'environnement")

    proxy, source = qs.outbound_proxy("  ", {"HTTPS_PROXY": "upper.example.test:3128"})
    assert (str(proxy), source) == ("http://upper.example.test:3128", "HTTPS_PROXY de l'environnement")

    # http_proxy ne concerne pas des téléchargements tous en HTTPS ; rien = connexion directe.
    assert qs.outbound_proxy("", {"http_proxy": "http://env.example.test:3128"}) is None
    assert qs.runtime_transport(None) is None and qs.model_transport(None) is None


def test_unusable_proxy_stops_with_a_remedy_and_no_secret():
    with pytest.raises(qs.QuickstartError) as from_env:
        qs.outbound_proxy("", {"https_proxy": "http://alice:s3cret@proxy.example.test:3128"})
    message = str(from_env.value)
    assert "https_proxy de l'environnement" in message and "identifiants" in message
    assert "DOWNLOAD_PROXY=http://hôte:port" in message and "s3cret" not in message

    with pytest.raises(qs.QuickstartError, match="DOWNLOAD_PROXY : .*socks5://.*corrigez-la"):
        qs.outbound_proxy("socks5://proxy.example.test:1080", {})
