"""Relevé mémoire tiré du journal de chargement de llama-server (b13079)."""
from __future__ import annotations

import asyncio
import sys
from collections import deque

import pytest

import load_report
import server_manager
from load_report import LoadReportParser

# Transcription conforme aux formats du runtime épinglé (src/llama-model.cpp,
# src/llama-kv-cache.cpp, src/llama-context.cpp, common/speculative.cpp,
# tools/server/server.cpp). Préfixes et bruit mêlés, comme dans un vrai journal.
_TARGET_AND_DRAFT = """\
build: 13079 (b8d5e84) with cc for aarch64-linux-gnu
load_tensors: offloaded 37/37 layers to GPU
load_tensors:        CUDA0 model buffer size =  4403.49 MiB
load_tensors:   CPU_Mapped model buffer size =   315.30 MiB
llama_context: constructing llama_context
llama_context: n_seq_max             = 4
llama_context: n_ctx                 = 32768
llama_context: n_ctx_seq             = 32768
llama_kv_cache:      CUDA0 KV buffer size =  2448.00 MiB
llama_kv_cache: size = 2448.00 MiB ( 32768 cells,  36 layers,  4/1 seqs), K (q8_0): 1224.00 MiB, V (q8_0): 1224.00 MiB
sched_reserve:      CUDA0 compute buffer size =   304.75 MiB
sched_reserve:  CUDA_Host compute buffer size =    72.01 MiB
common_speculative_init_from_params: loading draft model '/models/hub/draft.gguf'
load_tensors: offloaded 29/29 layers to GPU
load_tensors:        CUDA0 model buffer size =   604.00 MiB
llama_context: n_ctx                 = 32768
llama_context: n_ctx_seq             = 32768
llama_kv_cache:      CUDA0 KV buffer size =  3584.00 MiB
llama_kv_cache: size = 3584.00 MiB ( 32768 cells,  28 layers,  4/1 seqs), K (f16): 1792.00 MiB, V (f16): 1792.00 MiB
sched_reserve:      CUDA0 compute buffer size =   120.00 MiB
srv    load_model: initializing slots, n_slots = 4
main: model loaded
"""


def _parse(text: str) -> LoadReportParser:
    parser = LoadReportParser()
    for line in text.splitlines():
        parser.feed(line)
    return parser


def test_releve_separe_cible_et_draft() -> None:
    parser = _parse(_TARGET_AND_DRAFT)
    assert parser.complete
    report = parser.report()
    assert report is not None

    target = report["target"]
    assert target["weights_device_mib"] == 4403.49
    assert target["weights_host_mib"] == 315.3
    assert target["kv_device_mib"] == 2448.0
    assert target["compute_device_mib"] == 304.75
    assert target["compute_host_mib"] == 72.01
    assert target["layers_offloaded"] == 37 and target["layers_total"] == 37
    assert target["n_ctx"] == 32768
    # 2448 Mio pour 32768 cellules : coût exact d'un token de contexte.
    assert target["kv_bytes_per_token"] == pytest.approx(2448 * 1024 * 1024 / 32768, rel=1e-6)

    draft = report["draft"]
    assert draft["weights_device_mib"] == 604.0
    assert draft["kv_device_mib"] == 3584.0
    assert draft["kv_caches"][0]["type_k"] == "f16"
    assert draft["n_ctx"] == 32768

    assert report["device_total_mib"] == pytest.approx(4403.49 + 2448 + 304.75 + 604 + 3584 + 120)


def test_le_releve_ne_retient_aucun_chemin() -> None:
    report = _parse(_TARGET_AND_DRAFT).report()
    assert "/models" not in repr(report)
    assert "draft.gguf" not in repr(report)
    # Contrôle positif : le relevé contient bien des noms de périphériques.
    assert "CUDA0" in repr(report)


def test_kv_non_unifie_cout_par_token_sur_tous_les_flux() -> None:
    # 4 slots sans --kv-unified : 4 flux de 8192 cellules pour n_ctx = 32768.
    parser = _parse(
        "llama_context: n_ctx                 = 32768\n"
        "llama_context: n_ctx_seq             = 8192\n"
        "load_tensors:        CUDA0 model buffer size =  1000.00 MiB\n"
        "llama_kv_cache: size = 2048.00 MiB (  8192 cells,  32 layers,  4/4 seqs), "
        "K (f16): 1024.00 MiB, V (f16): 1024.00 MiB\n"
    )
    report = parser.report()
    assert report is not None
    assert report["target"]["kv_bytes_per_token"] == pytest.approx(2048 * 1024 * 1024 / 32768)


def test_cache_swa_de_taille_fixe_exclu_du_cout_par_token() -> None:
    # iSWA (Gemma 3, gpt-oss) : le cache global suit le contexte, le cache SWA
    # reste à la taille de la fenêtre et ne grandit pas avec ctx_size.
    parser = _parse(
        "llama_context: n_ctx                 = 65536\n"
        "llama_context: n_ctx_seq             = 65536\n"
        "load_tensors:        CUDA0 model buffer size = 15000.00 MiB\n"
        "llama_kv_cache: size =  1360.00 MiB ( 65536 cells,  10 layers,  1/1 seqs), "
        "K (q8_0):  680.00 MiB, V (q8_0):  680.00 MiB\n"
        "llama_kv_cache: size =   210.00 MiB (  1536 cells,  52 layers,  1/1 seqs), "
        "K (q8_0):  105.00 MiB, V (q8_0):  105.00 MiB\n"
    )
    report = parser.report()
    assert report is not None
    target = report["target"]
    assert len(target["kv_caches"]) == 2
    assert target["kv_bytes_per_token"] == pytest.approx(1360 * 1024 * 1024 / 65536)


def test_etats_recurrents_comptes_a_part() -> None:
    parser = _parse(
        "load_tensors:        CUDA0 model buffer size =  9000.00 MiB\n"
        "llama_memory_recurrent:      CUDA0 RS buffer size =   150.50 MiB\n"
    )
    report = parser.report()
    assert report is not None
    assert report["target"]["recurrent_device_mib"] == 150.5


def test_kv_hybride_et_indexeur_k_seul_sommes() -> None:
    # Format réel llama-server b13671 (-lv 4) sur NemoChonk (8 couches MQA +
    # 8 couches indexeur K-only + 32 couches SSM récurrentes).
    parser = _parse(
        "0.03.149.465 I load_tensors:        CUDA0 model buffer size = 50075.51 MiB\n"
        "0.03.149.466 I load_tensors:    CUDA_Host model buffer size =   816.00 MiB\n"
        "0.10.400.000 I llama_context: n_ctx                 = 131072\n"
        "0.10.400.001 I llama_context: n_ctx_seq             = 131072\n"
        "0.10.456.362 I llama_kv_cache:      CUDA0 KV buffer size =  1024.00 MiB\n"
        "0.10.456.369 I llama_kv_cache: size = 1024.00 MiB (131072 cells,   8 layers,  4/1 seqs), "
        "K (f16):  512.00 MiB, V (f16):  512.00 MiB\n"
        "0.10.464.955 I llama_memory_recurrent:      CUDA0 RS buffer size =   216.75 MiB\n"
        "0.10.475.738 I llama_kv_cache:      CUDA0 KV buffer size =   256.00 MiB\n"
        "0.10.475.742 I llama_kv_cache: size =  256.00 MiB (131072 cells,   8 layers,  4/1 seqs), "
        "K (f16):  256.00 MiB\n"
        "0.11.599.000 I srv  server_run_i: model loaded\n"
    )
    assert parser.complete
    report = parser.report()
    assert report is not None
    target = report["target"]
    assert target["kv_device_mib"] == pytest.approx(1280.0)
    assert target["recurrent_device_mib"] == pytest.approx(216.75)
    assert target["kv_bytes_per_token"] == pytest.approx(1280 * 1024 * 1024 / 131072)
    assert target["kv_caches"][1]["type_v"] == "none"


def test_rien_alloue_pas_de_releve() -> None:
    parser = _parse("build: 13079\nmain: model loaded\n")
    assert parser.complete
    assert parser.report() is None


def test_nom_de_peripherique_hors_format_neutralise() -> None:
    parser = _parse("load_tensors: /etc/passwd model buffer size =  10.00 MiB\n")
    report = parser.report()
    assert report is not None
    assert "/etc/passwd" not in repr(report)
    assert report["target"]["weights_by_buffer_mib"] == {"other": 10.0}


def test_plafond_de_lignes_epuise_le_parseur() -> None:
    parser = LoadReportParser()
    for _ in range(load_report.MAX_LINES):
        parser.feed("srv  log: bruit")
    assert parser.exhausted and not parser.complete


def test_registre_garde_le_dernier_releve_avec_sa_configuration() -> None:
    load_report.forget("m")
    load_report.remember(
        "m", {"target": {}}, llama_params={"ctx_size": 4096}, speculative=None,
        measured_at="2026-12-11T00:00:00+00:00",
    )
    stored = load_report.latest("m")
    assert stored is not None
    assert stored.llama_params == {"ctx_size": 4096}
    assert stored.to_dict()["measured_at"] == "2026-12-11T00:00:00+00:00"
    load_report.forget("m")
    assert load_report.latest("m") is None


# ── Drainage réel des pipes de llama-server ──────────────────────────────────

_JOURNAL = (
    "load_tensors: offloaded 29/29 layers to GPU\\n"
    "load_tensors:        CUDA0 model buffer size =  1234.50 MiB\\n"
    "llama_context: n_ctx                 = 8192\\n"
    "llama_context: n_ctx_seq             = 8192\\n"
    "llama_kv_cache: size =  448.00 MiB (  8192 cells,  28 layers,  1/1 seqs), "
    "K (q8_0):  224.00 MiB, V (q8_0):  224.00 MiB\\n"
    "main: model loaded\\n"
    # Après le chargement : le trafic n'est plus analysé.
    "load_tensors:        CUDA0 model buffer size =  9999.00 MiB\\n"
)


class _Modele:
    id = "releve-drain"

    def to_dict(self) -> dict:
        return {"llama_params": {"ctx_size": 8192}, "speculative": None}


class _Serveur:
    """État minimal lu par `_drain_stream` ; les méthodes sont celles livrées."""

    _append_tail = server_manager.ServerManager._append_tail
    _store_load_report = server_manager.ServerManager._store_load_report

    def __init__(self) -> None:
        self._stderr_tail: deque[str] = deque(maxlen=30)
        self._model = _Modele()
        self._load_parser = LoadReportParser()


def test_le_drainage_fige_le_releve_a_la_fin_du_chargement() -> None:
    load_report.forget(_Modele.id)

    async def scenario() -> _Serveur:
        faux = _Serveur()
        process = await asyncio.create_subprocess_exec(
            sys.executable, "-c", f"import sys; sys.stdout.write('{_JOURNAL}'); sys.stdout.flush()",
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
        )
        drain = asyncio.create_task(
            server_manager.ServerManager._drain_stream(faux, process.stdout)
        )
        await asyncio.wait_for(process.wait(), timeout=20)
        await asyncio.wait_for(drain, timeout=5)
        return faux

    faux = asyncio.run(scenario())

    assert faux._load_parser is None, "le parseur doit s'arrêter à « model loaded »"
    stored = load_report.latest(_Modele.id)
    assert stored is not None
    target = stored.report["target"]
    assert target["weights_device_mib"] == 1234.5, "la ligne d'après chargement a été comptée"
    assert target["kv_bytes_per_token"] == 448 * 1024 * 1024 / 8192
    assert stored.llama_params == {"ctx_size": 8192}
    load_report.forget(_Modele.id)

