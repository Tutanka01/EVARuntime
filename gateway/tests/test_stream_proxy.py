"""
Tests du proxy streaming SSE (`proxy._stream_proxy`) et du client HTTP partagé.

Contexte : `_stream_proxy` concentre la logique critique de pin/unpin sous
déconnexion client, la propagation d'erreur upstream en SSE, et le parsing
tolérant des chunks. Depuis COR-013, la connexion upstream est ouverte en
pré-flight par `proxy_request` (via `_open_upstream_stream`) : un 4xx/5xx du
backend est converti en vraie réponse HTTP AVANT le premier octet SSE au lieu
d'être relayé comme un flux 200 contenant un JSON d'erreur brut. Le générateur
ne fait plus que relayer les chunks, et planifie dans son finally la ligne
d'usage terminale — exactement UNE par requête, y compris sur déconnexion
client (ACC-001, 499).

Technique :
  - Un `httpx.MockTransport` est injecté dans un `httpx.AsyncClient` partagé via
    `proxy.set_http_client(...)` → aucun vrai llama-server nécessaire.
  - `_open_upstream` mime le pré-flight de `proxy_request` : injection du
    client de test puis ouverture du contexte upstream, sans consommer le
    corps (pas de pin — le pin de garde est posé par `proxy_request`, les
    tests directs n'en ont pas).
  - Un `FakeManager` minimal expose `pin()/unpin()/llama_url()/auth_headers()`
    et un `.model` avec un `.id`, et compte les pin/unpin pour vérifier l'équilibre.
  - La fixture `usage_recorder` capture les lignes d'usage au lieu de les
    écrire en DB ; `proxy_request` est appelé directement avec un faux Request
    et un faux ModelManager pour couvrir le pré-flight.
"""
from __future__ import annotations

import asyncio
import json
import logging
import time

import anyio
import httpx
import pytest
from fastapi.responses import JSONResponse

import proxy
import telemetry


# ── Doubles de test ───────────────────────────────────────────────────────────

class FakeModel:
    def __init__(self, mid: str = "test-model") -> None:
        self.id = mid


class FakeManager:
    """ServerManager minimal : compte les pin/unpin pour vérifier l'équilibre."""

    def __init__(self, mid: str = "test-model") -> None:
        self.model = FakeModel(mid)
        self.pin_calls = 0
        self.unpin_calls = 0
        self.backend_failure_calls = 0

    def pin(self) -> None:
        self.pin_calls += 1

    def unpin(self) -> None:
        self.unpin_calls += 1

    def llama_url(self, path: str) -> str:
        return f"http://127.0.0.1:8081{path}"

    def auth_headers(self) -> dict[str, str]:
        return {"Authorization": "Bearer test-internal"}

    async def report_backend_failure(self) -> None:
        self.backend_failure_calls += 1


USER = {"user_id": "u1", "key_id": "k1"}


class _FakeRequest:
    """Request minimal : `proxy_request` ne lit que `request.body()`."""

    def __init__(self, body: bytes) -> None:
        self._body = body

    async def body(self) -> bytes:
        return self._body


class _EnsureModelManager:
    """ModelManager minimal : résout toujours vers le ServerManager factice."""

    def __init__(self, manager: FakeManager) -> None:
        self._manager = manager

    async def ensure_model_loaded(self, model_id: str) -> FakeManager:
        return self._manager


def _stream_request_body(**extra) -> bytes:
    """Corps d'une requête /v1/chat/completions en mode stream."""
    payload: dict = {
        "model": "test-model",
        "stream": True,
        "messages": [{"role": "user", "content": "coucou"}],
    }
    payload.update(extra)
    return json.dumps(payload).encode()


class UsageRecorder:
    """Lignes d'usage capturées, avec flush déterministe des tâches planifiées."""

    def __init__(self) -> None:
        self.rows: list[dict] = []
        self._tasks: list[asyncio.Task] = []

    async def flush(self) -> None:
        """Laisse l'ordonnanceur exécuter les tâches d'usage planifiées."""
        tasks, self._tasks = self._tasks, []
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)


@pytest.fixture(autouse=True)
def _no_db_logging(monkeypatch):
    """Neutralise le log d'usage fire-and-forget (pas d'accès DB en test)."""
    def _swallow(coro, name=None):
        # Ferme le coroutine non planifié pour éviter le RuntimeWarning.
        if asyncio.iscoroutine(coro):
            coro.close()
        return None

    monkeypatch.setattr(proxy, "fire_and_forget", _swallow)
    telemetry.reset_all()
    yield
    telemetry.reset_all()


@pytest.fixture
def usage_recorder(monkeypatch, _no_db_logging) -> UsageRecorder:
    """
    Capture les lignes d'usage au lieu de les écrire en DB.

    Surcharge le monkeypatch de la fixture autouse `_no_db_logging` (posé avant)
    : `fire_and_forget` planifie réellement la coroutine et `db.log_usage`
    enregistre ses kwargs. `recorder.flush()` attend les tâches planifiées pour
    rendre les lignes observables de façon déterministe.
    """
    recorder = UsageRecorder()

    async def _capture_log_usage(**kwargs) -> None:
        recorder.rows.append(dict(kwargs))

    def _plan(coro, name=None):
        task = asyncio.get_running_loop().create_task(coro, name=name or "log_usage")
        recorder._tasks.append(task)
        return task

    monkeypatch.setattr(proxy.db, "log_usage", _capture_log_usage)
    monkeypatch.setattr(proxy, "fire_and_forget", _plan)
    return recorder


def _inject_client(transport: httpx.MockTransport) -> httpx.AsyncClient:
    client = httpx.AsyncClient(transport=transport, timeout=proxy._INFERENCE_TIMEOUT)
    proxy.set_http_client(client)
    return client


async def _open_upstream(
    transport: httpx.MockTransport,
    manager: FakeManager,
    path: str = "/v1/chat/completions",
    body: dict | None = None,
) -> proxy._OpenedStream:
    """
    Mime le pré-flight de `proxy_request` : injecte le client de test puis
    ouvre le contexte upstream sans consommer le corps, comme le fait
    `_open_upstream_stream` en production (sans pin de garde ici).
    """
    _inject_client(transport)
    return await proxy._open_upstream_stream(
        manager,
        path,
        {**(body or {}), "stream_options": {"include_usage": True}},
    )


def _sse_stream(*events: str) -> bytes:
    """
    Construit un corps SSE : chaque événement (ligne `data: ...`) est suivi d'une
    ligne vide. httpx.Response(content=...) le rejoue et `aiter_lines()` le
    redécoupe comme le ferait un vrai llama-server.
    """
    return ("".join(f"{ev}\n\n" for ev in events)).encode()


def _json_events(stream: bytes | str) -> list[dict]:
    """Extrait les objets JSON d'un flux SSE collecté."""
    text = stream.decode() if isinstance(stream, bytes) else stream
    return [
        json.loads(line[6:])
        for line in text.splitlines()
        if line.startswith("data: ") and line != "data: [DONE]"
    ]


class GatedSSEStream(httpx.AsyncByteStream):
    """Backend SSE qui attend un signal après son premier événement."""

    def __init__(self) -> None:
        self.waiting_for_release = asyncio.Event()
        self.release = asyncio.Event()

    async def __aiter__(self):
        yield _sse_stream(
            'data: {"model":"upstream","choices":[{"delta":'
            '{"reasoning_content":"Je réfléchis"}}]}',
        )
        self.waiting_for_release.set()
        await self.release.wait()
        yield _sse_stream(
            'data: {"model":"upstream","choices":[{"delta":{"tool_calls":['
            '{"index":0,"id":"call-1","type":"function","function":'
            '{"name":"search","arguments":"{}"}}]}}]}',
            'data: {"choices":[],"usage":{"prompt_tokens":3,"completion_tokens":7}}',
            "data: [DONE]",
        )


class TimeoutAfterFirstChunk(httpx.AsyncByteStream):
    """Backend SSE qui lève un timeout en plein milieu du flux (pas au connect)."""

    def __init__(self, captured: list[httpx.Request]) -> None:
        self._captured = captured

    async def __aiter__(self):
        yield _sse_stream('data: {"choices":[{"delta":{"content":"a"}}]}')
        raise httpx.ReadTimeout("timeout simulé", request=self._captured[0])


# ── 0. Raisonnement et tools : streaming réel, sans réécriture ──────────────────

@pytest.mark.anyio
async def test_stream_with_tools_emits_reasoning_before_backend_finishes(
    restore_http_client,
):
    """
    Un harness agentique envoie presque toujours ``tools``. Le premier delta de
    raisonnement doit lui parvenir pendant que le backend produit encore la
    suite, et garder son champ DeepSeek ``reasoning_content`` distinct.

    Le verrou du faux backend est un contrôle positif : un proxy qui lirait
    tout le flux avant son premier yield atteint ``waiting_for_release`` avant
    que ``first_chunk`` soit disponible et fait donc échouer ce test sans
    dépendre d'un sleep ou de la vitesse de la machine.
    """
    upstream = GatedSSEStream()

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, stream=upstream)

    manager = FakeManager("deepseek-reasoner")
    opened = await _open_upstream(httpx.MockTransport(handler), manager)
    gen = proxy._stream_proxy(
        user=USER,
        request_id="req-reasoning-tools",
        start_time=time.monotonic(),
        manager=manager,
        opened=opened,
    )

    first_chunk = asyncio.create_task(anext(gen))
    backend_blocked = asyncio.create_task(upstream.waiting_for_release.wait())
    done, _ = await asyncio.wait(
        {first_chunk, backend_blocked},
        timeout=1,
        return_when=asyncio.FIRST_COMPLETED,
    )
    emitted_before_backend_finished = first_chunk in done

    # Termine toujours proprement le double, y compris avec l'ancien code
    # bufferisé, afin de ne laisser ni tâche ni générateur pendant après l'assert.
    upstream.release.set()
    first = await first_chunk
    remainder = b"".join([chunk async for chunk in gen])
    await backend_blocked

    assert emitted_before_backend_finished, (
        "le proxy a attendu la fin du backend avant d'émettre le raisonnement"
    )
    assert _json_events(first)[0]["choices"][0]["delta"] == {
        "reasoning_content": "Je réfléchis",
    }
    assert _json_events(first)[0]["model"] == "deepseek-reasoner"
    assert _json_events(remainder)[0]["choices"][0]["delta"]["tool_calls"][0][
        "id"
    ] == "call-1"
    assert manager.pin_calls == manager.unpin_calls == 1


@pytest.mark.anyio
async def test_stream_with_tools_preserves_content_and_tool_call_deltas(
    restore_http_client,
):
    """Le proxy ne supprime aucun delta upstream lorsqu'un tool call survient."""
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=_sse_stream(
            'data: {"choices":[{"delta":{"content":"Préambule"}}]}',
            'data: {"choices":[{"delta":{"tool_calls":[{"index":0,'
            '"function":{"name":"search","arguments":""}}]}}]}',
            "data: [DONE]",
        ))

    manager = FakeManager()
    opened = await _open_upstream(httpx.MockTransport(handler), manager)
    gen = proxy._stream_proxy(
        user=USER,
        request_id="req-content-tools",
        start_time=0.0,
        manager=manager,
        opened=opened,
    )

    deltas = [event["choices"][0]["delta"] for event in _json_events(
        b"".join([chunk async for chunk in gen])
    )]

    assert deltas[0] == {"content": "Préambule"}
    assert deltas[1]["tool_calls"][0]["function"]["name"] == "search"


@pytest.mark.anyio
async def test_stream_reasoning_content_is_preserved_and_records_ttft(
    restore_http_client,
):
    """Un delta de raisonnement reste distinct et compte comme premier token."""
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=_sse_stream(
            'data: {"choices":[{"delta":{"reasoning_content":"Analysons"}}]}',
            "data: [DONE]",
        ))

    manager = FakeManager()
    opened = await _open_upstream(httpx.MockTransport(handler), manager)
    gen = proxy._stream_proxy(
        user=USER,
        request_id="req-reasoning-ttft",
        start_time=time.monotonic(),
        manager=manager,
        opened=opened,
    )

    events = _json_events(b"".join([chunk async for chunk in gen]))

    assert events[0]["choices"][0]["delta"] == {
        "reasoning_content": "Analysons",
    }
    assert telemetry.TTFT_SECONDS.snapshot().series[0].count == 1


@pytest.mark.anyio
async def test_non_stream_preserves_reasoning_content(restore_http_client):
    """La variante non-streaming conserve aussi l'extension DeepSeek."""
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={
            "choices": [{
                "message": {
                    "role": "assistant",
                    "reasoning_content": "Calcul interne",
                    "content": "Réponse finale",
                },
            }],
            "usage": {},
        })

    _inject_client(httpx.MockTransport(handler))
    response = await proxy._non_stream_proxy(
        "/v1/chat/completions",
        {},
        USER,
        "req-reasoning-non-stream",
        0.0,
        FakeManager(),
    )

    message = json.loads(response.body)["choices"][0]["message"]
    assert message["reasoning_content"] == "Calcul interne"
    assert message["content"] == "Réponse finale"


@pytest.mark.anyio
async def test_stream_records_ttft_on_first_meaningful_chunk(restore_http_client):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=_sse_stream(
            'data: {"choices":[{"delta":{"role":"assistant"}}]}',
            'data: {"choices":[],"usage":{"prompt_tokens":1}}',
            'data: {"choices":[{"delta":{"content":"bonjour"}}]}',
            "data: [DONE]",
        ))

    manager = FakeManager()
    opened = await _open_upstream(httpx.MockTransport(handler), manager)
    gen = proxy._stream_proxy(
        user=USER,
        request_id="req-ttft",
        start_time=time.monotonic(),
        manager=manager,
        opened=opened,
    )

    _ = b"".join([chunk async for chunk in gen])

    series = telemetry.TTFT_SECONDS.snapshot().series
    assert len(series) == 1
    assert (series[0].model, series[0].node, series[0].count) == (
        "test-model",
        "local",
        1,
    )


# ── 1. Déconnexion client → unpin équilibré + ligne d'usage 499 ───────────────

@pytest.mark.anyio
async def test_stream_client_disconnect_unpins(restore_http_client, usage_recorder):
    """
    Le client se déconnecte en plein stream (générateur fermé → GeneratorExit).
    Le modèle doit être unpin exactement autant de fois qu'il a été pin, et la
    ligne d'usage terminale doit quand même être planifiée avec le statut 499
    (convention « client cancelled ») — elle vivait après le finally avant
    ACC-001 et n'était donc jamais écrite.
    """
    def handler(request: httpx.Request) -> httpx.Response:
        content = _sse_stream(
            'data: {"choices":[{"delta":{"content":"a"}}]}',
            # Chunk suivant jamais consommé : on ferme le générateur avant.
            'data: {"choices":[{"delta":{"content":"b"}}]}',
        )
        return httpx.Response(200, content=content)

    manager = FakeManager()
    opened = await _open_upstream(httpx.MockTransport(handler), manager)

    gen = proxy._stream_proxy(
        user=USER,
        request_id="req-1",
        start_time=0.0,
        manager=manager,
        opened=opened,
        prompt_estimate=7,
    )

    # Consomme un premier chunk puis ferme prématurément le générateur.
    first = await gen.__anext__()
    assert b"data:" in first
    await gen.aclose()  # déclenche GeneratorExit → finally → unpin
    await usage_recorder.flush()

    assert manager.pin_calls == 1
    assert manager.unpin_calls == 1, "pin/unpin doivent rester équilibrés à la déconnexion"
    assert len(usage_recorder.rows) == 1, "exactement UNE ligne d'usage terminale"
    row = usage_recorder.rows[0]
    assert row["status_code"] == 499
    assert row["request_id"] == "req-1"
    assert (row["prompt_tokens"], row["completion_tokens"]) == (7, 1)
    assert row["usage_estimated"] == 1
    # Déconnecté avant le chunk final : aucun chronométrage, jamais un zéro.
    assert usage_recorder.rows[0]["cached_tokens"] is None
    assert usage_recorder.rows[0]["prompt_ms"] is None
    assert usage_recorder.rows[0]["predicted_ms"] is None


# ── 1 bis. Stream illimité interrompu : fast-path compté sans décodage ────────

@pytest.mark.anyio
async def test_fast_path_counts_spaced_and_multi_choice_chunks(
    restore_http_client, usage_recorder,
):
    """JSON espacé et choix multiples : le chemin rapide compte chaque contenu."""
    body = _sse_stream(
        'data: {"choices":[{"delta":{"content":"a"}}]}',
        'data: {"choices":[{"delta": {"content": "b"}},'
        ' {"delta": {"content": "c"}}]}',
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=body)

    manager = FakeManager()
    opened = await _open_upstream(httpx.MockTransport(handler), manager)
    gen = proxy._stream_proxy(
        user=USER,
        request_id="req-fast-spaced",
        start_time=0.0,
        manager=manager,
        opened=opened,
        prompt_estimate=3,
    )
    first = await anext(gen)
    second = await anext(gen)
    await gen.aclose()
    await usage_recorder.flush()

    assert b'"content": "b"' in first + second
    [row] = usage_recorder.rows
    assert (row["status_code"], row["prompt_tokens"], row["completion_tokens"]) == (499, 3, 3)
    assert row["usage_estimated"] == 1


@pytest.mark.anyio
async def test_interrupted_unlimited_stream_counts_fast_path_chunks(
    restore_http_client, usage_recorder, monkeypatch,
):
    """
    Un compte illimité (sans bail de quota) coupé après plusieurs chunks garde
    une ligne non nulle : seul le premier chunk (TTFT) est décodé, les suivants
    sont comptés sur le chemin rapide sans json.loads.
    """
    content = _sse_stream(
        'data: {"choices":[{"delta":{"content":"a"}}]}',
        'data: {"choices":[{"delta":{}}]}',
        'data: {"choices":[{"delta":{"content":""}},{"delta":{"content":"b"}}]}',
        'data: {"choices":[{"delta":{"tool_calls":[]}}]}',
        'data: {"choices":[{"delta":{"tool_calls":null}}]}',
        'data: {"choices":[{"delta":{"tool_calls":[]}},'
        '{"delta":{"tool_calls":[{"function":{"name":"lookup","arguments":""}}]}}]}',
        'data: {"choices":[{"delta":{"tool_calls":[{"function":{"name":"lookup","arguments":""}}]}}]}',
        'data: {"choices":[{"delta":{"tool_calls":[{"function":{"name":"","arguments":""}}]}}]}',
        'data: {"choices":[{"delta":{"content":""}}]}',
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=content)

    decoded: list[str] = []
    real_loads = proxy.json.loads

    def _counting_loads(text, *args, **kwargs):
        if '"choices"' in text:
            decoded.append(text)
        return real_loads(text, *args, **kwargs)

    monkeypatch.setattr(proxy.json, "loads", _counting_loads)
    manager = FakeManager()
    opened = await _open_upstream(httpx.MockTransport(handler), manager)
    gen = proxy._stream_proxy(
        user=USER,
        request_id="req-fast-count",
        start_time=0.0,
        manager=manager,
        opened=opened,
        prompt_estimate=5,
    )
    for _ in range(9):
        await anext(gen)
    await gen.aclose()
    await usage_recorder.flush()
    monkeypatch.setattr(proxy.json, "loads", real_loads)

    [row] = usage_recorder.rows
    # Premier chunk décodé (+1), choix multiples non vide (+1), tool_calls avec
    # nom non vide (+1, y compris après un tool_calls vide dans un autre choix) ;
    # tool_calls [], null ou vides et content vide = 0.
    assert (row["status_code"], row["prompt_tokens"], row["completion_tokens"]) == (499, 5, 4)
    assert row["usage_estimated"] == 1
    assert len(decoded) == 1, "seul le premier chunk doit être décodé"


# ── 2. Erreur upstream en plein stream → chunk SSE d'erreur + unpin ───────────

@pytest.mark.anyio
async def test_stream_upstream_error_yields_sse_error_and_unpins(
    restore_http_client, usage_recorder,
):
    """
    Le transport lève une RequestError (ex. ReadTimeout) en plein stream —
    après les premiers chunks : un chunk d'erreur SSE propre est émis
    (+ [DONE]), unpin est appelé, et la ligne d'usage porte le statut 504.

    Un ReadTimeout ne prouve PAS un backend injoignable (génération plus
    longue que le timeout de lecture) : le placement n'est pas invalidé.
    """
    captured: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        return httpx.Response(200, stream=TimeoutAfterFirstChunk(captured))

    manager = FakeManager()
    opened = await _open_upstream(httpx.MockTransport(handler), manager)

    gen = proxy._stream_proxy(
        user=USER,
        request_id="req-2",
        start_time=0.0,
        manager=manager,
        opened=opened,
        prompt_estimate=7,
    )

    collected = b"".join([chunk async for chunk in gen])
    await usage_recorder.flush()

    text = collected.decode()
    assert '"error"' in text, "un chunk d'erreur SSE doit être émis"
    assert "data: [DONE]" in text, "le stream d'erreur doit se terminer par [DONE]"
    assert manager.pin_calls == 1
    assert manager.unpin_calls == 1, "unpin doit être appelé malgré l'exception upstream"
    assert manager.backend_failure_calls == 0
    assert len(usage_recorder.rows) == 1
    row = usage_recorder.rows[0]
    assert row["status_code"] == 504
    assert (row["prompt_tokens"], row["completion_tokens"]) == (7, 1)
    assert row["usage_estimated"] == 1


@pytest.mark.anyio
async def test_non_stream_upstream_error_reports_backend_failure(restore_http_client):
    """Le chemin non-stream invalide lui aussi immédiatement le placement cluster."""
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connexion refusée", request=request)

    _inject_client(httpx.MockTransport(handler))
    manager = FakeManager()

    response = await proxy._non_stream_proxy(
        "/v1/chat/completions", {}, USER, "req-2b", 0.0, manager
    )

    assert response.status_code == 502
    assert manager.backend_failure_calls == 1


# ── 3. Chunk JSON malformé ignoré, flux non interrompu ────────────────────────

@pytest.mark.anyio
async def test_stream_malformed_json_chunk_skipped(restore_http_client):
    """
    Une ligne `data: {json invalide` ne doit pas interrompre le flux : elle est
    forwardée telle quelle (best-effort) et la ligne valide suivante est émise
    normalement, réécrite avec le bon model id.
    """
    def handler(request: httpx.Request) -> httpx.Response:
        content = _sse_stream(
            "data: {json invalide",
            'data: {"model":"x","choices":[{"delta":{"content":"ok"}}]}',
            "data: [DONE]",
        )
        return httpx.Response(200, content=content)

    manager = FakeManager("real-model")
    opened = await _open_upstream(httpx.MockTransport(handler), manager)
    gen = proxy._stream_proxy(
        user=USER,
        request_id="req-3",
        start_time=0.0,
        manager=manager,
        opened=opened,
    )

    collected = b"".join([chunk async for chunk in gen]).decode()

    # La ligne invalide est présente (non fatale) …
    assert "{json invalide" in collected
    # … et la ligne valide est bien émise, avec le model id réécrit.
    assert '"content": "ok"' in collected or '"content":"ok"' in collected
    assert '"real-model"' in collected
    assert manager.unpin_calls == 1


# ── 4. Le client partagé n'est PAS fermé après une requête ────────────────────

@pytest.mark.anyio
async def test_shared_client_not_closed_after_request(restore_http_client):
    """
    Après une requête stream ET une requête non-stream, le client partagé reste
    ouvert et réutilisable (invariant du correctif perf : jamais fermé/recréé
    par requête). Fermer le contexte du stream ne ferme que la connexion
    empruntée, pas le client.
    """
    def handler(request: httpx.Request) -> httpx.Response:
        if b'"stream"' in request.content:
            content = _sse_stream(
                'data: {"choices":[{"delta":{"content":"a"}}]}',
                "data: [DONE]",
            )
            return httpx.Response(200, content=content)
        return httpx.Response(
            200, json={"choices": [{"message": {"content": "hi"}}], "usage": {}}
        )

    client = _inject_client(httpx.MockTransport(handler))
    manager = FakeManager()

    # ── Stream ────────────────────────────────────────────────────────────────
    opened = await proxy._open_upstream_stream(
        manager,
        "/v1/chat/completions",
        {"stream": True, "stream_options": {"include_usage": True}},
    )
    gen = proxy._stream_proxy(
        user=USER,
        request_id="req-4a",
        start_time=0.0,
        manager=manager,
        opened=opened,
    )
    async for _ in gen:
        pass

    assert not client.is_closed, "le client partagé ne doit pas être fermé après un stream"
    assert proxy.get_http_client() is client, "le client partagé doit rester le même"

    # ── Non-stream ────────────────────────────────────────────────────────────
    manager2 = FakeManager()
    resp = await proxy._non_stream_proxy(
        "/v1/chat/completions", {}, USER, "req-4b", 0.0, manager2
    )
    assert resp.status_code == 200
    assert not client.is_closed, "le client partagé ne doit pas être fermé après un non-stream"
    assert proxy.get_http_client() is client

    # Toujours utilisable pour une requête supplémentaire.
    followup = await client.get("http://127.0.0.1:8081/anything")
    assert followup.status_code == 200


# ── 5. Pré-flight COR-013 : erreurs upstream AVANT le premier octet SSE ───────
#
# Ces tests passent par `proxy_request` avec un faux Request et un faux
# ModelManager : c'est le pré-flight qui décide désormais du sort d'un 4xx/5xx
# upstream, avant la création de la StreamingResponse.

@pytest.mark.anyio
async def test_preflight_upstream_500_json_sanitized_as_http_error(
    restore_http_client, usage_recorder, caplog,
):
    """
    COR-013 : un 500 upstream ne doit PAS être relayé comme un flux SSE 200.
    Le pré-flight voit le statut avant le premier octet et renvoie une vraie
    réponse HTTP application/json sanitisée : le corps amont ne fuit pas.
    """
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"error": {"message": "boom"}})

    _inject_client(httpx.MockTransport(handler))
    manager = FakeManager()
    with caplog.at_level(logging.WARNING, logger="proxy"):
        response = await proxy.proxy_request(
            _FakeRequest(_stream_request_body()),
            "/v1/chat/completions",
            USER,
            _EnsureModelManager(manager),
        )
    await usage_recorder.flush()

    assert isinstance(response, JSONResponse), "pas de StreamingResponse pour une erreur upstream"
    assert response.headers["content-type"].startswith("application/json")
    assert response.status_code == 500
    assert json.loads(response.body) == {
        "error": {
            "message": "Erreur du backend d'inférence.",
            "type": "server_error",
            "code": "500",
        }
    }
    rid = usage_recorder.rows[0]["request_id"]
    logged = "\n".join(r.getMessage() for r in caplog.records if r.name == "proxy")
    assert "boom" in logged and rid in logged
    # Le pin de garde a été relâché malgré l'erreur.
    assert manager.pin_calls == manager.unpin_calls == 1
    assert len(usage_recorder.rows) == 1
    assert usage_recorder.rows[0]["status_code"] == 500


@pytest.mark.anyio
async def test_preflight_upstream_400_non_json_becomes_502(
    restore_http_client, usage_recorder,
):
    """
    Corps d'erreur non-JSON du backend (ex. page HTML d'un proxy intermédiaire)
    → enveloppe `_openai_error` 502, mêmes sémantiques que _non_stream_proxy.
    """
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            400, content=b"<html>Bad Gateway</html>",
            headers={"content-type": "text/html"},
        )

    _inject_client(httpx.MockTransport(handler))
    manager = FakeManager()
    response = await proxy.proxy_request(
        _FakeRequest(_stream_request_body()),
        "/v1/chat/completions",
        USER,
        _EnsureModelManager(manager),
    )
    await usage_recorder.flush()

    assert isinstance(response, JSONResponse)
    assert response.status_code == 502
    error = json.loads(response.body)["error"]
    assert error["message"] == "Réponse invalide du backend d'inférence."
    assert error["type"] == "server_error"
    assert error["code"] == "502"
    assert len(usage_recorder.rows) == 1
    assert usage_recorder.rows[0]["status_code"] == 502
    assert usage_recorder.rows[0]["prompt_tokens"] == 2
    assert usage_recorder.rows[0]["usage_estimated"] == 1


@pytest.mark.anyio
async def test_preflight_upstream_429_sanitized_and_logged(
    restore_http_client, usage_recorder, caplog,
):
    """Un 429 upstream est sanitisé et journalisé avec son vrai statut."""
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, json={"error": {"message": "slow down"}})

    _inject_client(httpx.MockTransport(handler))
    manager = FakeManager()
    with caplog.at_level(logging.WARNING, logger="proxy"):
        response = await proxy.proxy_request(
            _FakeRequest(_stream_request_body()),
            "/v1/chat/completions",
            USER,
            _EnsureModelManager(manager),
        )
    await usage_recorder.flush()

    assert isinstance(response, JSONResponse)
    assert response.status_code == 429
    assert json.loads(response.body) == {
        "error": {
            "message": "Le backend d'inférence est temporairement surchargé.",
            "type": "rate_limit_error",
            "code": "429",
        }
    }
    rid = usage_recorder.rows[0]["request_id"]
    logged = "\n".join(r.getMessage() for r in caplog.records if r.name == "proxy")
    assert "slow down" in logged and rid in logged
    assert len(usage_recorder.rows) == 1
    assert usage_recorder.rows[0]["status_code"] == 429


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("status", "expected_message"),
    [
        (400, "Requête invalide refusée par le backend d'inférence."),
        (500, "Erreur du backend d'inférence."),
    ],
)
async def test_preflight_upstream_error_sanitized_never_leaks_path(
    restore_http_client, usage_recorder, caplog, status, expected_message,
):
    """
    Le corps amont (chemin de modèle secret, message libre) n'atteint jamais
    le client : seuls les `type`/`code` sûrs sont préservés ; le corps complet
    reste dans les journaux serveur avec le rid.
    """
    upstream_error = {
        "error": {
            "message": f"impossible de charger /models/secret.gguf (HTTP {status})",
            "type": "invalid_request_error",
            "code": "model_load_failed",
        }
    }

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(status, json=upstream_error)

    _inject_client(httpx.MockTransport(handler))
    manager = FakeManager()
    with caplog.at_level(logging.WARNING, logger="proxy"):
        response = await proxy.proxy_request(
            _FakeRequest(_stream_request_body()),
            "/v1/chat/completions",
            USER,
            _EnsureModelManager(manager),
        )
    await usage_recorder.flush()

    assert response.status_code == status
    assert b"/models" not in response.body and b"secret.gguf" not in response.body
    assert json.loads(response.body) == {
        "error": {
            "message": expected_message,
            "type": "invalid_request_error",
            "code": "model_load_failed",
        }
    }
    [row] = usage_recorder.rows
    assert row["status_code"] == status
    logged = "\n".join(r.getMessage() for r in caplog.records if r.name == "proxy")
    assert "secret.gguf" in logged
    assert row["request_id"] in logged


@pytest.mark.anyio
async def test_preflight_upstream_error_unsafe_type_and_code_fall_back(
    restore_http_client, usage_recorder,
):
    """Un `type`/`code` amont ressemblant à un hôte ou contenant un espace est remplacé."""
    upstream_error = {
        "error": {
            "message": "boom",
            "type": "gpu-node-03.cluster.internal",
            "code": "code avec espace",
        }
    }

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, json=upstream_error)

    _inject_client(httpx.MockTransport(handler))
    manager = FakeManager()
    response = await proxy.proxy_request(
        _FakeRequest(_stream_request_body()),
        "/v1/chat/completions",
        USER,
        _EnsureModelManager(manager),
    )
    await usage_recorder.flush()

    assert response.status_code == 503
    assert b"gpu-node-03" not in response.body
    assert b"boom" not in response.body
    assert json.loads(response.body) == {
        "error": {
            "message": "Le backend d'inférence est temporairement indisponible.",
            "type": "server_error",
            "code": "503",
        }
    }
    assert usage_recorder.rows[0]["status_code"] == 503


@pytest.mark.anyio
async def test_preflight_context_size_error_gets_dedicated_generic_message(
    restore_http_client, usage_recorder,
):
    """Type sûr conservé pour les clients programmatiques, message générique dédié."""
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            400,
            json={
                "error": {
                    "message": "prompt too long /models/secret.gguf",
                    "type": "exceed_context_size_error",
                    "code": "context_length_exceeded",
                }
            },
        )

    _inject_client(httpx.MockTransport(handler))
    response = await proxy.proxy_request(
        _FakeRequest(_stream_request_body()),
        "/v1/chat/completions",
        USER,
        _EnsureModelManager(FakeManager()),
    )
    await usage_recorder.flush()

    assert response.status_code == 400
    assert b"secret.gguf" not in response.body
    assert json.loads(response.body) == {
        "error": {
            "message": "Le contexte de la requête dépasse la taille maximale du modèle.",
            "type": "exceed_context_size_error",
            "code": "context_length_exceeded",
        }
    }


@pytest.mark.anyio
async def test_preflight_upstream_json_error_keeps_usage_counters(
    restore_http_client, usage_recorder,
):
    """Usage : compteurs amont extraits avant sanification, statut réel conservé."""
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            400,
            json={
                "error": {"message": "contexte trop long /models/secret.gguf"},
                "usage": {"prompt_tokens": 42, "completion_tokens": 3},
            },
        )

    _inject_client(httpx.MockTransport(handler))
    manager = FakeManager()
    response = await proxy.proxy_request(
        _FakeRequest(_stream_request_body()),
        "/v1/chat/completions",
        USER,
        _EnsureModelManager(manager),
    )
    await usage_recorder.flush()

    assert response.status_code == 400
    assert b"secret.gguf" not in response.body
    [row] = usage_recorder.rows
    assert row["status_code"] == 400
    assert (row["prompt_tokens"], row["completion_tokens"]) == (42, 3)
    assert row["usage_estimated"] == 0


@pytest.mark.anyio
async def test_preflight_upstream_non_json_error_logs_body_and_rid(
    restore_http_client, usage_recorder, caplog,
):
    """Corps non-JSON : toujours 502, log enrichi du corps brut et du rid."""
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            400, content=b"<html>/srv/models/secret.gguf</html>",
            headers={"content-type": "text/html"},
        )

    _inject_client(httpx.MockTransport(handler))
    manager = FakeManager()
    with caplog.at_level(logging.ERROR, logger="proxy"):
        response = await proxy.proxy_request(
            _FakeRequest(_stream_request_body()),
            "/v1/chat/completions",
            USER,
            _EnsureModelManager(manager),
        )
    await usage_recorder.flush()

    assert response.status_code == 502
    assert b"secret.gguf" not in response.body
    rid = usage_recorder.rows[0]["request_id"]
    logged = "\n".join(r.getMessage() for r in caplog.records if r.name == "proxy")
    assert "secret.gguf" in logged and rid in logged


@pytest.mark.anyio
async def test_preflight_connect_error_returns_502_and_logs_usage(
    restore_http_client, usage_recorder,
):
    """
    Erreur de transport au pré-flight (backend pas encore prêt, port fermé) →
    502 JSON, placement cluster invalidé, et UNE ligne d'usage 502 journalisée
    bien qu'aucun octet n'ait été envoyé au client.
    """
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connexion refusée", request=request)

    _inject_client(httpx.MockTransport(handler))
    manager = FakeManager()
    response = await proxy.proxy_request(
        _FakeRequest(_stream_request_body()),
        "/v1/chat/completions",
        USER,
        _EnsureModelManager(manager),
    )
    await usage_recorder.flush()

    assert isinstance(response, JSONResponse)
    assert response.status_code == 502
    error = json.loads(response.body)["error"]
    assert error["message"] == "Impossible de joindre le backend d'inférence."
    assert manager.backend_failure_calls == 1
    assert manager.pin_calls == manager.unpin_calls == 1
    assert len(usage_recorder.rows) == 1
    row = usage_recorder.rows[0]
    assert row["status_code"] == 502
    assert (row["prompt_tokens"], row["completion_tokens"]) == (0, 0)
    assert row["usage_estimated"] == 0


# ── 6. ACC-001 : exactement UNE ligne d'usage terminale par requête ───────────

@pytest.mark.anyio
async def test_stream_normal_completion_logs_exactly_one_usage_row(
    restore_http_client, usage_recorder,
):
    """
    Fin normale : UNE seule ligne, statut 200, tokens issus du chunk usage
    injecté par `stream_options.include_usage`.
    """
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=_sse_stream(
            'data: {"choices":[{"delta":{"content":"a"}}]}',
            'data: {"choices":[],"usage":{"prompt_tokens":3,"completion_tokens":7}}',
            "data: [DONE]",
        ))

    manager = FakeManager()
    opened = await _open_upstream(httpx.MockTransport(handler), manager)
    gen = proxy._stream_proxy(
        user=USER,
        request_id="req-usage-ok",
        start_time=0.0,
        manager=manager,
        opened=opened,
    )

    collected = b"".join([chunk async for chunk in gen])
    await usage_recorder.flush()

    assert "data: [DONE]" in collected.decode()
    assert manager.pin_calls == manager.unpin_calls == 1
    assert len(usage_recorder.rows) == 1, "une seule ligne terminale, pas de doublon"
    row = usage_recorder.rows[0]
    assert row["status_code"] == 200
    assert row["prompt_tokens"] == 3
    assert row["completion_tokens"] == 7
    assert row["usage_estimated"] == 0
    assert row["request_id"] == "req-usage-ok"
    assert row["user_id"] == "u1"
    assert row["key_id"] == "k1"


# ── 7. Annulation anyio (uvicorn spec 2.3) : le finally doit survivre ─────────

class CancellableSSEStream(httpx.AsyncByteStream):
    """
    Backend SSE à déconnexion client : premier chunk immédiat, puis blocage
    définitif. ``aclose`` suspend volontairement un cycle de boucle, comme la
    fermeture d'une vraie connexion réseau : c'est ce point de suspension qui
    laisse anyio RE-livrer l'annulation pendant le finally du générateur
    (re-livraison par ``call_soon`` tant que la scope reste annulée) —
    exactement la condition qui faisait fuir le pin et la ligne 499.
    """

    def __init__(self) -> None:
        self.release = asyncio.Event()

    async def __aiter__(self):
        yield _sse_stream('data: {"choices":[{"delta":{"content":"a"}}]}')
        await self.release.wait()

    async def aclose(self) -> None:
        await asyncio.sleep(0)


@pytest.mark.anyio
async def test_stream_client_disconnect_under_cancelled_anyio_scope(
    restore_http_client, usage_recorder,
):
    """
    Sous uvicorn (spec_version 2.3), Starlette itère la réponse dans un task
    group anyio et ANNULE la scope à la déconnexion client. anyio re-livre
    alors CancelledError à chaque await de la scope (boucle call_soon tant
    que la scope reste annulée) : sans bouclier dans le finally, le premier
    await y échouait, sautait manager.unpin() (fuite de _active_requests —
    modèle plus jamais idle-évictable) et la ligne 499.

    Fidélité à la production : on consomme d'abord le premier événement
    (relayé en UN chunk, terminateur compris) — sinon le générateur se
    re-parque sur son propre yield sans jamais retomber dans l'attente
    upstream, et l'annulation n'est jamais livrée. Une fois le buffer vide,
    le générateur est suspendu DANS release.wait() : c'est là
    que la re-livraison anyio doit le rattraper, pendant que le finally
    nettoie (fermeture du contexte suspendue un cycle de boucle, comme une
    vraie fermeture de socket).
    """
    upstream = CancellableSSEStream()

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, stream=upstream)

    manager = FakeManager()
    opened = await _open_upstream(httpx.MockTransport(handler), manager)
    gen = proxy._stream_proxy(
        user=USER,
        request_id="req-anyio-cancel",
        start_time=0.0,
        manager=manager,
        opened=opened,
    )

    first = await gen.__anext__()
    assert first.startswith(b"data:") and first.endswith(b"\n\n")
    # À partir d'ici, le prochain __anext__ suspend dans release.wait().

    with anyio.CancelScope() as scope:
        scope.cancel()
        try:
            await gen.__anext__()
        except (asyncio.CancelledError, GeneratorExit):
            pass
    await usage_recorder.flush()

    assert manager.pin_calls == 1
    assert manager.unpin_calls == 1, (
        "le finally doit survivre à la re-livraison anyio : pas de fuite de pin"
    )
    assert len(usage_recorder.rows) == 1, (
        "la ligne d'usage 499 doit être écrite malgré l'annulation"
    )
    assert usage_recorder.rows[0]["status_code"] == 499


@pytest.mark.anyio
async def test_preflight_connect_timeout_returns_504(
    restore_http_client, usage_recorder,
):
    """
    ConnectTimeout (⊂ TimeoutException) au pré-flight → 504 enveloppe OpenAI,
    placement cluster invalidé, et UNE ligne d'usage 504 journalisée alors
    qu'aucun octet n'a atteint le client.
    """
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectTimeout("connexion trop lente", request=request)

    _inject_client(httpx.MockTransport(handler))
    manager = FakeManager()
    response = await proxy.proxy_request(
        _FakeRequest(_stream_request_body()),
        "/v1/chat/completions",
        USER,
        _EnsureModelManager(manager),
    )
    await usage_recorder.flush()

    assert isinstance(response, JSONResponse)
    assert response.status_code == 504
    error = json.loads(response.body)["error"]
    assert error["message"] == "Timeout : le modèle n'a pas répondu à temps."
    assert manager.backend_failure_calls == 1
    assert manager.pin_calls == manager.unpin_calls == 1
    assert len(usage_recorder.rows) == 1
    row = usage_recorder.rows[0]
    assert row["status_code"] == 504
    assert (row["prompt_tokens"], row["completion_tokens"]) == (0, 0)
    assert row["usage_estimated"] == 0


# ── 8. Cadrage SSE : un événement upstream = un chunk ─────────────────────────

async def _relay(body: bytes, manager: FakeManager | None = None) -> list[bytes]:
    """Relaie `body` (flux SSE brut du backend) et retourne les chunks émis."""
    manager = manager or FakeManager()

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=body, headers={"content-type": "text/event-stream"})

    opened = await _open_upstream(httpx.MockTransport(handler), manager)
    return [
        chunk
        async for chunk in proxy._stream_proxy(
            user=USER, request_id="req-frame", start_time=0.0,
            manager=manager, opened=opened,
        )
    ]


@pytest.mark.anyio
async def test_each_upstream_event_is_relayed_as_one_chunk(restore_http_client):
    """
    Un token = un envoi ASGI. Avant : la ligne `data:` puis un « \\n » isolé
    (deux envois), et trois sauts de ligne au client au lieu de deux.
    """
    events = [
        'data: {"model":"upstream","choices":[{"delta":{"content":"%d"}}]}' % i
        for i in range(5)
    ]
    chunks = await _relay(_sse_stream(*events, "data: [DONE]"))

    assert len(chunks) == 6
    for chunk in chunks:
        assert chunk.endswith(b"\n\n") and not chunk.endswith(b"\n\n\n"), chunk
        assert chunk.count(b"\n\n") == 1, chunk
    assert chunks[-1] == b"data: [DONE]\n\n"
    assert [e["model"] for e in _json_events(b"".join(chunks))] == ["test-model"] * 5


@pytest.mark.anyio
async def test_multiline_event_is_kept_whole(restore_http_client):
    """`event:` + `data:` forment UN événement : ni coupé en deux, ni réordonné."""
    body = (
        b'event: delta\ndata: {"model":"upstream","choices":[]}\n\n'
        b": commentaire keep-alive\n\n"
        b"data: [DONE]\n\n"
    )
    chunks = await _relay(body)

    assert chunks == [
        b'event: delta\ndata: {"model": "test-model", "choices": []}\n\n',
        b": commentaire keep-alive\n\n",
        b"data: [DONE]\n\n",
    ]


@pytest.mark.anyio
async def test_trailing_event_without_blank_line_is_flushed(restore_http_client):
    """Fin de flux sans ligne vide finale : le dernier événement n'est pas perdu."""
    chunks = await _relay(b'data: {"choices":[]}\n\ndata: [DONE]')
    # Rien à réécrire : les octets du backend, tels quels.
    assert chunks == [b'data: {"choices":[]}\n\n', b"data: [DONE]\n\n"]


@pytest.mark.anyio
async def test_crlf_and_extra_blank_lines_are_normalised(restore_http_client):
    """CRLF et lignes vides surnuméraires : aucun chunk vide relayé."""
    chunks = await _relay(b'\r\n\r\ndata: {"choices":[]}\r\n\r\n\r\ndata: [DONE]\r\n\r\n')
    assert chunks == [b'data: {"choices":[]}\n\n', b"data: [DONE]\n\n"]


@pytest.mark.anyio
async def test_usage_and_ttft_still_captured_with_event_framing(
    restore_http_client, usage_recorder,
):
    body = _sse_stream(
        'data: {"choices":[{"delta":{"content":"a"}}]}',
        'data: {"choices":[],"usage":{"prompt_tokens":4,"completion_tokens":9}}',
        "data: [DONE]",
    )
    await _relay(body)
    await usage_recorder.flush()

    assert usage_recorder.rows[0]["prompt_tokens"] == 4
    assert usage_recorder.rows[0]["completion_tokens"] == 9
    assert telemetry.TTFT_SECONDS.snapshot().series, "TTFT enregistré"


# ── 8 ter. Relais sans décodage quand le backend répond sous l'id public ──────

def _public_stream(tokens: int) -> bytes:
    """Flux d'un llama-server lancé avec `--alias test-model` (JSON compact)."""
    events = [
        'data: {"model":"test-model","choices":[{"delta":{"content":"t%d"}}]}' % i
        for i in range(tokens)
    ]
    events.append(
        'data: {"model":"test-model","choices":[],'
        '"usage":{"prompt_tokens":7,"completion_tokens":%d}}' % tokens
    )
    return _sse_stream(*events, "data: [DONE]")


@pytest.mark.anyio
async def test_public_model_stream_is_relayed_byte_for_byte(
    restore_http_client, usage_recorder, monkeypatch,
):
    """
    Backend sous l'identifiant public : chaque événement repart avec les octets
    du backend, et seuls le premier token (TTFT) et le chunk d'usage sont
    décodés. Avant : `json.loads` + `json.dumps` sur chaque token.
    """
    decoded: list[str] = []
    real_loads = proxy.json.loads

    def _counting_loads(text, *args, **kwargs):
        decoded.append(text)
        return real_loads(text, *args, **kwargs)

    body = _public_stream(50)
    monkeypatch.setattr(proxy.json, "loads", _counting_loads)
    chunks = await _relay(body)
    monkeypatch.setattr(proxy.json, "loads", real_loads)
    await usage_recorder.flush()

    assert b"".join(chunks) == body
    assert len(decoded) == 2, decoded
    assert '"usage"' in decoded[-1]
    assert usage_recorder.rows[0]["prompt_tokens"] == 7
    assert usage_recorder.rows[0]["completion_tokens"] == 50
    assert usage_recorder.rows[0]["usage_estimated"] == 0
    assert isinstance(usage_recorder.rows[0]["ttft_ms"], int)


@pytest.mark.anyio
async def test_internal_model_name_never_leaks_after_first_token(restore_http_client):
    """
    Contrôle négatif du relais brut : un backend qui répond sous un autre nom
    voit ce nom réécrit sur CHAQUE événement, y compris après le TTFT, même
    quand le nom public figure dans le texte ou que `"model"` apparaît deux fois.
    """
    events = [
        'data: {"model":"internal.gguf","choices":[{"delta":{"content":"a"}}]}',
        'data: {"model":"internal.gguf","choices":[{"delta":{"content":"b"}}]}',
        'data: {"model":"internal.gguf","choices":[{"delta":{"content":"\\"model\\":\\"test-model\\""}}]}',
        'data: {"model":"test-model","x":{"model":"internal.gguf"},"choices":[]}',
        'data: {"model" : "internal.gguf","choices":[]}',
    ]
    chunks = await _relay(_sse_stream(*events, "data: [DONE]"))
    relayed = b"".join(chunks).decode()

    # Seul le `model` de premier niveau est réécrit, comme avant ; l'objet
    # imbriqué du 4e événement n'en est pas un et repart inchangé.
    assert relayed.count("internal.gguf") == 1
    assert '"x":{"model":"internal.gguf"}' in relayed
    models = [event["model"] for event in _json_events(relayed)]
    assert models == ["test-model"] * len(events)


@pytest.mark.anyio
async def test_usage_in_a_public_model_chunk_is_never_skipped(
    restore_http_client, usage_recorder,
):
    """`usage` arrive sur un chunk par ailleurs relayable tel quel : il est lu."""
    body = _sse_stream(
        'data: {"model":"test-model","choices":[{"delta":{"content":"a"}}]}',
        'data: {"model":"test-model","choices":[{"delta":{"content":"usage"}}]}',
        'data: {"model":"test-model","choices":[{"delta":{"content":"b"}}],'
        '"usage":{"prompt_tokens":3,"completion_tokens":2}}',
        "data: [DONE]",
    )
    chunks = await _relay(body)
    await usage_recorder.flush()

    assert b"".join(chunks) == body
    assert usage_recorder.rows[0]["prompt_tokens"] == 3
    assert usage_recorder.rows[0]["completion_tokens"] == 2


# ── 8 bis. Forme de la requête (`timings` de llama-server) dans usage_log ─────

_SHAPE_KEYS = ("cached_tokens", "prompt_ms", "predicted_ms", "ttft_ms")


async def _relay_shape(timings_json: str | None, usage_recorder) -> tuple[dict, bytes]:
    """Relaie un stream complet dont le chunk final porte `timings_json` ; rend (ligne, octets)."""
    final = '{"choices":[],"usage":{"prompt_tokens":100,"completion_tokens":20}'
    if timings_json is not None:
        final += f',"timings":{timings_json}'
    final += "}"
    body = _sse_stream(
        'data: {"choices":[{"delta":{"content":"a"}}]}',
        "data: " + final,
        "data: [DONE]",
    )
    manager = FakeManager()
    opened = await _open_upstream(
        httpx.MockTransport(lambda request: httpx.Response(200, content=body)), manager,
    )
    chunks = [
        chunk
        async for chunk in proxy._stream_proxy(
            user=USER, request_id="req-shape", start_time=time.monotonic(),
            manager=manager, opened=opened,
        )
    ]
    await usage_recorder.flush()
    assert len(usage_recorder.rows) == 1
    return usage_recorder.rows[0], b"".join(chunks)


@pytest.mark.anyio
async def test_stream_records_request_shape_from_final_timings(restore_http_client, usage_recorder):
    row, relayed = await _relay_shape(
        '{"cache_n":80,"prompt_n":20,"prompt_ms":120.4,"predicted_n":20,'
        '"predicted_ms":700.6,"predicted_per_second":28.5}',
        usage_recorder,
    )
    assert row["cached_tokens"] == 80
    assert row["prompt_ms"] == 120
    assert row["predicted_ms"] == 701
    assert isinstance(row["ttft_ms"], int) and 0 <= row["ttft_ms"] < 60_000
    # Les tokens facturés restent ceux de `usage` (qui COMPTE les tokens en cache).
    assert row["prompt_tokens"] == 100 and row["completion_tokens"] == 20
    # Le client reçoit le chunk final tel quel, timings compris (sans `model`
    # à réécrire, ce sont les octets mêmes du backend).
    assert '"timings":{"cache_n":80,"prompt_n":20,"prompt_ms":120.4' in relayed.decode()


@pytest.mark.anyio
async def test_stream_without_timings_records_none_but_keeps_ttft(
    restore_http_client, usage_recorder,
):
    row, relayed = await _relay_shape(None, usage_recorder)
    assert row["cached_tokens"] is None
    assert row["prompt_ms"] is None
    assert row["predicted_ms"] is None
    assert isinstance(row["ttft_ms"], int)  # le premier token est vu sans `timings`
    assert row["prompt_tokens"] == 100
    assert "timings" not in relayed.decode()


@pytest.mark.anyio
@pytest.mark.parametrize(
    "timings_json",
    [
        '{"cache_n":-5,"prompt_ms":"abc","predicted_ms":null}',
        '{"cache_n":true,"prompt_ms":NaN,"predicted_ms":Infinity}',
        '{"cache_n":1e99,"prompt_ms":[1],"predicted_ms":{"a":1}}',
        "[1,2,3]",
        '"texte"',
        "12",
    ],
)
async def test_stream_malformed_timings_become_none_never_an_error(
    restore_http_client, usage_recorder, timings_json,
):
    row, relayed = await _relay_shape(timings_json, usage_recorder)
    assert (row["cached_tokens"], row["prompt_ms"], row["predicted_ms"]) == (None, None, None)
    assert row["status_code"] == 200 and row["prompt_tokens"] == 100
    assert "data: [DONE]" in relayed.decode()


# ── 9. Invalidation du placement : seulement sur backend injoignable ─────────

class ErrorAfterFirstChunk(httpx.AsyncByteStream):
    def __init__(self, captured: list[httpx.Request], exc_type: type[httpx.RequestError]) -> None:
        self._captured = captured
        self._exc_type = exc_type

    async def __aiter__(self):
        yield _sse_stream('data: {"choices":[{"delta":{"content":"a"}}]}')
        raise self._exc_type("panne simulée", request=self._captured[0])


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("exc_type", "status", "reported"),
    [
        (httpx.ReadTimeout, 504, 0),
        (httpx.ReadError, 502, 1),
        (httpx.RemoteProtocolError, 502, 1),
    ],
)
async def test_mid_stream_failure_reports_only_unreachable_backend(
    restore_http_client, usage_recorder, exc_type, status, reported,
):
    captured: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        return httpx.Response(200, stream=ErrorAfterFirstChunk(captured, exc_type))

    manager = FakeManager()
    chunks = await _relay_with(handler, manager)
    await usage_recorder.flush()

    text = b"".join(chunks).decode()
    assert text.startswith("data: ") and '"error"' in text and "data: [DONE]" in text
    assert manager.backend_failure_calls == reported
    row = usage_recorder.rows[0]
    assert row["status_code"] == status
    assert row["completion_tokens"] == 1
    assert row["usage_estimated"] == 1


async def _relay_with(handler, manager: FakeManager) -> list[bytes]:
    opened = await _open_upstream(httpx.MockTransport(handler), manager)
    return [
        chunk
        async for chunk in proxy._stream_proxy(
            user=USER, request_id="req-fail", start_time=0.0,
            manager=manager, opened=opened,
        )
    ]


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("exc_type", "status", "reported", "charged"),
    [
        (httpx.ConnectError, 502, 1, False),
        (httpx.ConnectTimeout, 504, 1, False),
        (httpx.ReadTimeout, 504, 0, True),
        (httpx.PoolTimeout, 504, 0, False),
        (httpx.ReadError, 502, 1, True),
        (httpx.WriteError, 502, 1, True),
        (httpx.RemoteProtocolError, 502, 1, True),
    ],
)
async def test_preflight_failure_reports_only_unreachable_backend(
    restore_http_client, usage_recorder, exc_type, status, reported, charged,
):
    """
    Pré-flight du stream : statut client inchangé (504 timeout, 502 sinon),
    mais un ReadTimeout (génération longue) ou un PoolTimeout (pool de la
    GATEWAY saturé) n'invalident plus le placement cluster.
    """
    def handler(request: httpx.Request) -> httpx.Response:
        raise exc_type("panne simulée", request=request)

    _inject_client(httpx.MockTransport(handler))
    manager = FakeManager()
    response = await proxy.proxy_request(
        _FakeRequest(_stream_request_body()),
        "/v1/chat/completions",
        USER,
        _EnsureModelManager(manager),
    )
    await usage_recorder.flush()

    assert response.status_code == status
    assert manager.backend_failure_calls == reported
    assert manager.pin_calls == manager.unpin_calls == 1
    prompt = proxy._estimate_prompt_tokens(
        json.loads(_stream_request_body()), "/v1/chat/completions"
    )
    row = usage_recorder.rows[0]
    assert (row["prompt_tokens"], row["completion_tokens"]) == (
        prompt if charged else 0,
        0,
    )
    assert row["usage_estimated"] == int(charged)


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("exc_type", "status", "reported"),
    [
        (httpx.ConnectError, 502, 1),
        (httpx.ConnectTimeout, 504, 1),
        (httpx.ReadTimeout, 504, 0),
        (httpx.PoolTimeout, 504, 0),
        (httpx.RemoteProtocolError, 502, 1),
    ],
)
async def test_non_stream_failure_reports_only_unreachable_backend(
    restore_http_client, exc_type, status, reported,
):
    def handler(request: httpx.Request) -> httpx.Response:
        raise exc_type("panne simulée", request=request)

    _inject_client(httpx.MockTransport(handler))
    manager = FakeManager()
    response = await proxy._non_stream_proxy(
        "/v1/chat/completions", {}, USER, "req-ns", 0.0, manager
    )
    assert response.status_code == status
    assert manager.backend_failure_calls == reported
