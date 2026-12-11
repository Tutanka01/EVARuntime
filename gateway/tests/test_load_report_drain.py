"""Le relevé mémoire passe par le VRAI drainage des pipes de llama-server."""
from __future__ import annotations

import asyncio
import sys
from collections import deque

import load_report
import server_manager
from load_report import LoadReportParser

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
