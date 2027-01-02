"""Débit réel d'un llama-server : fins de requête, redémarrages, slots réutilisés."""
from __future__ import annotations

import json
import random
from types import SimpleNamespace

import httpx
import pytest

import llama_metrics
import llama_telemetry
from llama_telemetry import LlamaProbe, LlamaProbeError, SlotSample, ThroughputTracker


def _slot(slot_id: int, task: int, decoded: int = 0, processed: int = 0, busy: bool = True):
    return SlotSample(slot_id, busy, task, 32768, 100 + decoded, processed, 0, decoded)


def _counters(predicted: float = 0, prompt: float = 0, decodes: float = 0, **extra: float):
    return {
        llama_metrics.TOKENS_PREDICTED_TOTAL: predicted,
        llama_metrics.PROMPT_TOKENS_TOTAL: prompt,
        llama_metrics.N_DECODE_TOTAL: decodes,
        **extra,
    }


def _run(*steps):
    tracker = ThroughputTracker()
    return [
        tracker.update(at, counters, positions, slots)
        for at, counters, positions, slots in steps
    ]


def test_generation_en_cours_visible_alors_que_le_compteur_est_fige() -> None:
    first, second = _run(
        (0, _counters(1000, decodes=10), [], [_slot(0, 7, 50), _slot(1, 8, 20)]),
        (5, _counters(1000, decodes=60), [], [_slot(0, 7, 150), _slot(1, 8, 120)]),
    )
    assert first["decode_tps"] is None  # une seule lecture ne fait pas un débit
    assert second["decode_tps"] == 40
    assert second["tokens_per_decode"] == 4
    assert [slot["tokens_per_second"] for slot in second["slots"]] == [20, 20]
    assert second["slots"][0]["busy_seconds"] == 5


def test_requete_finie_entre_deux_releves_sans_pic() -> None:
    """Le compteur absorbe d'un coup 550 tokens, dont 500 déjà comptés dans le slot."""
    _, second = _run(
        (0, _counters(0), [], [_slot(0, 7, 500)]),
        (5, _counters(550), [], [_slot(0, 9, 30)]),  # slot aussitôt réutilisé
    )
    assert second["decode_tps"] == (50 + 30) / 5
    assert second["slots"][0]["tokens_per_second"] is None  # autre tâche


def test_requete_finie_entre_metrics_et_slots_ni_negatif_ni_pic() -> None:
    """/metrics lu juste avant la fin, /slots juste après : elle n'est dans aucun."""
    rates = [step["decode_tps"] for step in _run(
        (0, _counters(0), [], [_slot(0, 7, 500), _slot(1, 8, 100)]),
        (5, _counters(0), [], [_slot(0, 7, 0, busy=False), _slot(1, 8, 200)]),
        (10, _counters(520), [], [_slot(0, 7, 0, busy=False), _slot(1, 8, 300)]),
    )]
    assert rates[1:] == [20, 24]  # les 20 derniers tokens arrivent au relevé suivant


def test_redemarrage_du_compteur_repart_d_une_base() -> None:
    results = _run(
        (0, _counters(9000), [], [_slot(0, 7, 10)]),
        (5, _counters(3), [], [_slot(0, 1, 40)]),
        (10, _counters(3), [], [_slot(0, 1, 90)]),
    )
    assert [step["decode_tps"] for step in results] == [None, None, 10]


def test_trou_de_collecte_ne_devient_pas_un_debit_instantane() -> None:
    results = _run((0, _counters(0), [], []), (600, _counters(60000), [], []))
    assert results[1]["decode_tps"] is None


def test_prompt_long_visible_avant_que_son_compteur_bouge() -> None:
    """`prompt_tokens_total` n'augmente qu'à la passe qui produit une sortie."""
    results = _run(
        (0, _counters(prompt=100), [], []),
        (5, _counters(prompt=100), [], [_slot(0, 3, processed=5000)]),
        (10, _counters(prompt=100), [], [_slot(0, 3, processed=10000)]),
        (15, _counters(prompt=12100), [], [_slot(0, 3, 10, processed=12000)]),
        (20, _counters(prompt=12100), [], [_slot(0, 3, 90, processed=12000)]),
    )
    assert [step["prefill_tps"] for step in results] == [None, 1000, 1000, 400, 0]


def test_avance_du_prompt_resorbee_sans_recompter() -> None:
    """Requête n = 2 : le slot enfant recopie 1000 tokens que personne n'a évalués."""
    results = _run(
        (0, _counters(prompt=0), [], []),
        (5, _counters(prompt=1000), [], [
            _slot(0, 3, 5, processed=1000), _slot(1, 4, 5, processed=1000),
        ]),
        (10, _counters(prompt=1000), [], []),
        (15, _counters(prompt=1000), [], []),
        (20, _counters(prompt=1500), [], []),
    )
    assert [step["prefill_tps"] for step in results][2:] == [0, 0, 100]


def test_sans_slots_le_debit_reste_inconnu() -> None:
    results = _run((0, _counters(0), [], None), (5, _counters(500), [], None))
    assert results[1]["decode_tps"] is None and results[1]["slots"] == []


def test_ratios_recents_et_oubli_apres_la_fenetre() -> None:
    draft, accepted, drafts, cached = (
        llama_metrics.SPEC_DRAFT_TOKENS_TOTAL, llama_metrics.SPEC_ACCEPTED_TOKENS_TOTAL,
        llama_metrics.SPEC_DRAFTS_TOTAL, llama_metrics.PROMPT_TOKENS_CACHED_TOTAL,
    )
    gauge = llama_metrics.PREDICTED_TOKENS_SECONDS
    before = _counters(100, 1000, **{draft: 900, accepted: 0, drafts: 300, cached: 0, gauge: 0})
    after = _counters(400, 1250, **{draft: 1200, accepted: 210, drafts: 400, cached: 750, gauge: 25})
    results = _run(
        (0, before, [10.0, 0.0], []),
        (5, after, [100.0, 70.0, 50.0], []),
        # La jauge est remise à zéro par la lecture précédente : la valeur tient.
        (10, {**after, gauge: 0}, [100.0, 70.0, 50.0], []),
        (55, {**after, gauge: 0}, [100.0, 70.0, 50.0], []),
        (100, {**after, gauge: 0}, [100.0, 70.0, 50.0], []),
        (150, {**after, gauge: 0}, [100.0, 70.0, 50.0], []),
    )
    # Rien de récent au premier relevé : le cumul historique n'est pas présenté.
    assert results[0]["acceptance_ratio"] is None and results[0]["cache_hit_ratio"] is None
    for step in results[1:5]:
        assert step["acceptance_ratio"] == 0.7
        assert step["acceptance_by_position"] == [0.9, 0.7, 0.5]
        assert step["cache_hit_ratio"] == 0.75
        assert step["per_request_tps"] == 25
    assert results[5]["acceptance_ratio"] is None
    assert results[5]["per_request_tps"] is None
    assert results[5]["acceptance_by_position"] == []


@pytest.mark.parametrize("seed", range(5))
def test_charge_simulee_cumul_exact_et_debit_borne(seed: int) -> None:
    """
    Six slots à 10 tokens/s chacun, requêtes de longueur aléatoire, relevés non
    atomiques : le débit ne sort jamais de ce que la machine produit, et la
    somme des débits redonne les tokens réellement générés.
    """
    rng = random.Random(seed)
    slots = [{"task": i, "decoded": 0, "left": rng.randint(20, 400)} for i in range(6)]
    finished = produced = 0
    next_task = 6

    def advance() -> None:
        nonlocal finished, produced, next_task
        for slot in slots:
            slot["decoded"] += 1
            produced += 1
            if slot["decoded"] >= slot["left"]:
                finished += slot["decoded"]
                slot.update(task=next_task, decoded=0, left=rng.randint(20, 400))
                next_task += 1

    def slots_now() -> list[SlotSample]:
        return [_slot(i, slot["task"], slot["decoded"]) for i, slot in enumerate(slots)]

    tracker = ThroughputTracker()
    tracker.update(0.0, _counters(finished), [], slots_now())
    baseline, total, at = produced, 0.0, 0.0
    for _ in range(300):
        for _ in range(49):
            advance()
        counters = _counters(finished)
        advance()  # une passe se glisse entre /metrics et /slots
        at += 5.0
        rate = tracker.update(at, counters, [], slots_now())["decode_tps"]
        # 60 tokens/s réels, plus au pire le rattrapage d'une fin par slot.
        assert 0 <= rate <= 120
        total += rate * 5
    assert total == pytest.approx(produced - baseline, abs=6 * 50)


# ── Confidentialité et transport ──────────────────────────────────────────────

_METRICS = """\
llamacpp:prompt_tokens_total 3000
llamacpp:tokens_predicted_total 800
llamacpp:n_decode_total 400
llamacpp:n_tokens_max 6144
llamacpp:requests_processing 1
llamacpp:requests_deferred 2
llamacpp:spec_decode_num_accepted_tokens_per_pos_total{position="1"} 40
llamacpp:spec_decode_num_accepted_tokens_per_pos_total{position="0"} 90
"""
_SECRET = "SECRET-DU-PROMPT"
_SLOTS = [
    {
        "id": 0, "n_ctx": 131072, "speculative": True, "is_processing": True, "id_task": 12,
        "n_prompt_tokens": 1500, "n_prompt_tokens_processed": 900, "n_prompt_tokens_cache": 500,
        "params": {"grammar": _SECRET, "stop": [_SECRET]},
        "next_token": [{"has_next_token": True, "n_decoded": 100, "text": _SECRET}],
        "prompt": _SECRET, "generated": _SECRET,
    },
    {"id": 1, "n_ctx": 131072, "is_processing": False, "id_task": _SECRET, "n_prompt_tokens": 80},
]


class _Manager:
    model = SimpleNamespace(llama_params=SimpleNamespace(ctx_size=131072, parallel=6))

    def llama_url(self, path: str) -> str:
        return f"http://llama{path}"

    def auth_headers(self) -> dict[str, str]:
        return {"Authorization": "Bearer interne"}


def _probe(handler) -> LlamaProbe:
    return LlamaProbe(_Manager(), httpx.AsyncClient(transport=httpx.MockTransport(handler)))


@pytest.mark.anyio
async def test_slots_projetes_par_liste_blanche() -> None:
    order: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        order.append(request.url.path)
        assert request.headers["Authorization"] == "Bearer interne"
        if request.url.path == "/metrics":
            return httpx.Response(200, text=_METRICS)
        return httpx.Response(200, json=_SLOTS)

    sample = await _probe(handler).sample()
    assert order == ["/metrics", "/slots"]  # l'ordre dont dépend le calcul du débit
    assert _SECRET in json.dumps(_SLOTS)  # contrôle positif
    assert _SECRET not in json.dumps(sample)

    model = sample["model"]
    assert (model["slots_busy"], model["slots_total"]) == (1, 2)
    assert model["context_used_tokens"] == 1500
    assert model["context_total_tokens"] == model["ctx_per_request"] == 131072
    assert model["longest_sequence"] == 6144
    busy, idle = model["slots"]
    assert (busy["phase"], busy["decoded"], busy["prompt_cached"]) == ("generation", 100, 500)
    assert (idle["phase"], idle["context_tokens"], idle["decoded"]) == ("idle", 80, None)
    # Clés historiques conservées, nouvelles clés présentes.
    assert sample["llama"]["requests_deferred"] == 2
    assert {"decode_tokens_per_second", "prefill_tokens_per_second"} <= sample["llama"].keys()
    assert (sample["llama"]["slots_busy"], sample["llama"]["slots_total"]) == (1, 2)


@pytest.mark.anyio
async def test_slots_desactive_garde_les_metriques() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/metrics":
            return httpx.Response(200, text=_METRICS)
        return httpx.Response(501, json={"error": "no slots"})

    model = (await _probe(handler).sample())["model"]
    assert (model["slots_busy"], model["slots_total"]) == (1, 6)
    assert model["slots"] == [] and model["context_used_tokens"] is None


@pytest.mark.anyio
async def test_serveur_muet_rend_un_code_stable() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("lent", request=request)

    with pytest.raises(LlamaProbeError) as caught:
        await _probe(handler).sample()
    assert caught.value.code == "timeout"


def test_positions_etiquetees_dans_l_ordre() -> None:
    assert llama_metrics.accepted_per_position(_METRICS) == [90, 40]
    assert llama_metrics.accepted_per_position("") == []


def test_projection_refuse_un_format_inattendu() -> None:
    with pytest.raises(ValueError):
        llama_telemetry.project_slots({"error": "x"})
    (slot,) = llama_telemetry.project_slots(["x", {"id": 3, "n_ctx": True, "next_token": []}])
    assert slot.n_ctx is None and slot.decoded is None and slot.phase == "idle"


@pytest.mark.anyio
async def test_slots_trop_volumineux_ignore_sans_perdre_metrics(monkeypatch) -> None:
    monkeypatch.setattr(llama_telemetry, "MAX_SLOTS_RESPONSE_BYTES", 256)
    oversized = json.dumps([{"id": 0, "is_processing": True, "prompt": "x" * 1024}])

    # 1) Refusé via Content-Length.
    def by_header(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/metrics":
            return httpx.Response(200, text=_METRICS)
        return httpx.Response(200, content=oversized.encode(), headers={"Content-Length": "10000"})

    sample = await _probe(by_header).sample()
    assert sample["model"]["slots"] == []
    assert sample["model"]["slots_busy"] == 1  # repli sur /metrics

    # 2) Refusé pendant le streaming sans Content-Length.
    class _ChunkedStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b"[" + b" " * 200
            yield b" " * 200 + b"]"

    def by_stream(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/metrics":
            return httpx.Response(200, text=_METRICS)
        return httpx.Response(200, stream=_ChunkedStream())

    sample_stream = await _probe(by_stream).sample()
    assert sample_stream["model"]["slots"] == []
    assert sample_stream["model"]["slots_busy"] == 1

# ── Métriques llama-server (noms du runtime épinglé b13079) ──────────────────

_B13079_METRICS = """\
# HELP llamacpp:prompt_tokens_total Number of prompt tokens processed, excluding cached tokens
# TYPE llamacpp:prompt_tokens_total counter
llamacpp:prompt_tokens_total 3000
# HELP llamacpp:prompt_tokens_cached_total Number of prompt tokens reused from the cache
# TYPE llamacpp:prompt_tokens_cached_total counter
llamacpp:prompt_tokens_cached_total 1000
llamacpp:prompt_seconds_total 2.5
llamacpp:tokens_predicted_total 800
llamacpp:tokens_predicted_seconds_total 10
llamacpp:n_decode_total 400
llamacpp:n_tokens_max 6144
llamacpp:spec_decode_num_draft_tokens_total 600
llamacpp:spec_decode_num_accepted_tokens_total 420
llamacpp:spec_decode_num_drafts_total 100
llamacpp:spec_decode_num_accepted_tokens_per_pos_total{position="0"} 90
llamacpp:prompt_tokens_seconds 1200.5
llamacpp:predicted_tokens_seconds 80.25
llamacpp:requests_processing 1
llamacpp:requests_deferred 2
llamacpp:n_busy_slots_per_decode 1.75
"""


def test_shape_lit_les_noms_du_runtime_epingle() -> None:
    shaped = llama_metrics.shape(llama_metrics.parse_prometheus(_B13079_METRICS))

    assert shaped["predicted_tokens_seconds"] == 80.25
    assert shaped["tokens_per_second"] == 80.25
    assert shaped["prompt_tokens_seconds"] == 1200.5
    assert shaped["requests_processing"] == 1
    assert shaped["requests_deferred"] == 2
    assert shaped["n_tokens_max"] == 6144
    assert shaped["busy_slots_per_decode"] == 1.75
    assert shaped["speculative_acceptance_ratio"] == 0.7
    assert shaped["speculative_drafts_total"] == 100
    assert shaped["speculative_mean_accepted"] == 4.2
    # 1000 tokens repris du cache sur 4000 tokens de prompt au total.
    assert shaped["prompt_cache_hit_ratio"] == 0.25


def test_kv_cache_usage_absent_du_runtime_epingle_vaut_none() -> None:
    shaped = llama_metrics.shape(llama_metrics.parse_prometheus(_B13079_METRICS))
    assert shaped["kv_cache_usage_ratio"] is None
    assert shaped["kv_cache_tokens"] is None


def test_series_etiquetees_ignorees() -> None:
    raw = llama_metrics.parse_prometheus(_B13079_METRICS)
    assert not any("{" in name for name in raw)
    assert "llamacpp:spec_decode_num_accepted_tokens_per_pos_total" not in raw


def test_noms_anciens_lus_en_repli_seulement() -> None:
    legacy = llama_metrics.parse_prometheus(
        "llamacpp:tokens_per_second 12\n"
        "llamacpp:n_tokens_drafted_total 200\n"
        "llamacpp:n_tokens_drafted_accepted_total 150\n"
    )
    shaped = llama_metrics.shape(legacy)
    assert shaped["tokens_per_second"] == 12
    assert shaped["speculative_acceptance_ratio"] == 0.75

    # Le nom courant prime toujours sur l'ancien.
    both = dict(legacy)
    both["llamacpp:predicted_tokens_seconds"] = 40.0
    assert llama_metrics.shape(both)["tokens_per_second"] == 40.0


def test_sans_speculative_ni_trafic_aucun_ratio_invente() -> None:
    shaped = llama_metrics.shape(
        llama_metrics.parse_prometheus("llamacpp:predicted_tokens_seconds 0\n")
    )
    assert shaped["speculative_acceptance_ratio"] is None
    assert shaped["speculative_mean_accepted"] is None
    assert shaped["prompt_cache_hit_ratio"] is None


def test_ligne_illisible_sautee() -> None:
    raw = llama_metrics.parse_prometheus("llamacpp:requests_processing abc\nbroken\n")
    assert raw == {}


def test_parse_prometheus_rejette_nan_et_inf() -> None:
    raw = llama_metrics.parse_prometheus(
        "llamacpp:requests_processing NaN\n"
        "llamacpp:requests_deferred +Inf\n"
        "llamacpp:predicted_tokens_seconds -Inf\n"
        "llamacpp:prompt_tokens_seconds 1e309\n"
        "llamacpp:tokens_predicted_total 42.5\n"
    )
    assert raw == {"llamacpp:tokens_predicted_total": 42.5}


def test_accepted_per_position_notation_scientifique_et_valeurs_invalides() -> None:
    text = (
        '# HELP llamacpp:spec_decode_num_accepted_tokens_per_pos_total test\n'
        '# llamacpp:spec_decode_num_accepted_tokens_per_pos_total{position="0"} 999\n'
        'llamacpp:spec_decode_num_accepted_tokens_per_pos_total{position="0"} 1.5e+06\n'
        'llamacpp:spec_decode_num_accepted_tokens_per_pos_total{position="1"} 2E+03 1700000000\n'
        'llamacpp:spec_decode_num_accepted_tokens_per_pos_total{position="2"} 1.5invalide\n'
        'llamacpp:spec_decode_num_accepted_tokens_per_pos_total{position="3"} 1e500\n'
    )
    assert llama_metrics.accepted_per_position(text) == [1_500_000.0, 2000.0]

