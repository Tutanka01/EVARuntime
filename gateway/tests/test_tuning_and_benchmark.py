"""Tests Phase 2 : détection MTP GGUF, presets de tuning, inspection admin et benchmark 1-clic."""
from __future__ import annotations

import asyncio
import struct
from pathlib import Path

import httpx
from fastapi.testclient import TestClient

import admin
import benchmark
import main
from advisor.rules import MTP_DRAFT_MAX
from bootstrap.gguf_meta import GgufHeader, TensorInventory, inspect_gguf
from config import settings
from gpu_inventory import GpuVramMeasurement, GpuVramSample
from model_registry import LlamaParams, ModelRegistry, SpeculativeParams
from tuning import HardwareProfile, _kv_bytes_per_token, build_tuning_presets
from tests.fake_llama import FakeLlama, FakeServerMgr, Rates


def _pack_str(s: str) -> bytes:
    raw = s.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _write_synthetic_gguf(
    path: Path,
    *,
    arch: str = "qwen3",
    name: str = "Qwen3-32B",
    block_count: int = 64,
    ctx: int = 65536,
    nextn_predict_layers: int | None = None,
    include_mtp_tensor: bool = False,
) -> Path:
    """Fabrique un petit GGUF v3 minimal mais conforme au format ggml."""
    kvs: list[tuple[str, int, bytes]] = [
        ("general.architecture", 8, _pack_str(arch)),
        ("general.name", 8, _pack_str(name)),
        (f"{arch}.block_count", 4, struct.pack("<I", block_count)),
        (f"{arch}.embedding_length", 4, struct.pack("<I", 5120)),
        (f"{arch}.context_length", 4, struct.pack("<I", ctx)),
        (f"{arch}.attention.head_count", 4, struct.pack("<I", 40)),
        (f"{arch}.attention.head_count_kv", 4, struct.pack("<I", 8)),
    ]
    if nextn_predict_layers is not None:
        kvs.append((f"{arch}.nextn_predict_layers", 4, struct.pack("<I", nextn_predict_layers)))

    tensors = [("blk.0.attn_q.weight", (64, 64), 12)]  # Q4_K
    if include_mtp_tensor:
        tensors.append(("blk.0.mtp.proj.weight", (64, 64), 12))

    buf = bytearray()
    buf += b"GGUF"
    buf += struct.pack("<IQQ", 3, len(tensors), len(kvs))
    for k, t, v in kvs:
        buf += _pack_str(k)
        buf += struct.pack("<I", t)
        buf += v
    for tname, dims, gtype in tensors:
        buf += _pack_str(tname)
        buf += struct.pack("<I", len(dims))
        for d in dims:
            buf += struct.pack("<Q", d)
        buf += struct.pack("<IQ", gtype, 0)

    path.write_bytes(bytes(buf))
    return path


# ── 1. Détection MTP dans gguf_meta ───────────────────────────────────────────

def test_gguf_meta_detects_mtp_from_metadata_and_tensors(tmp_path: Path):
    plain = _write_synthetic_gguf(tmp_path / "plain.gguf")
    h_plain = inspect_gguf(plain)
    assert h_plain.has_mtp is False
    assert h_plain.architecture == "qwen3"
    assert h_plain.context_length == 65536

    mtp_meta = _write_synthetic_gguf(tmp_path / "mtp-meta.gguf", nextn_predict_layers=1)
    h_meta = inspect_gguf(mtp_meta)
    assert h_meta.has_mtp is True
    assert h_meta.nextn_predict_layers == 1

    mtp_tensor = _write_synthetic_gguf(tmp_path / "mtp-tensor.gguf", include_mtp_tensor=True)
    h_tensor = inspect_gguf(mtp_tensor)
    assert h_tensor.has_mtp is True
    assert h_tensor.tensors is not None
    assert h_tensor.tensors.mtp_tensor_count == 1


# ── 2. Presets de tuning (DGX Spark / MTP / MoE) ──────────────────────────────

def test_tuning_presets_valid_for_dgx_spark_and_mtp():
    header = GgufHeader(
        path="/models/qwen3-32b.gguf",
        file_size=20 * 1024**3,
        version=3,
        tensor_count=400,
        kv_count=30,
        architecture="qwen3",
        model_name="Qwen3-32B",
        block_count=64,
        embedding_length=5120,
        head_count=40,
        head_count_kv=8,
        context_length=131072,
        nextn_predict_layers=1,
        tensors=TensorInventory(count=400, total_elements=32_000_000_000),
    )
    hw_spark = HardwareProfile(
        budget_net_gb=96.0,
        total_vram_gb=102.4,
        unified_memory=True,
        cpu_cores=20,
        gpu_name="NVIDIA GB10",
        platform_system="linux",
    )
    presets = build_tuning_presets(header, hw_spark)
    assert [p["id"] for p in presets] == ["balanced", "max_speed", "max_quality"]
    for preset in presets:
        # Tous les presets doivent être acceptés sans erreur par LlamaParams/SpeculativeParams
        lp = LlamaParams(**preset["llama_params"])
        assert lp.kv_unified is True
        assert lp.jinja is True
        assert lp.flash_attn is True
        # Avec une tête MTP, chaque preset porte un bloc MTP à la longueur du conseiller.
        sp = SpeculativeParams(**preset["speculative"])
        assert sp.type == "mtp"
        assert sp.draft_max == MTP_DRAFT_MAX
    assert f"draft_max={MTP_DRAFT_MAX}" in presets[1]["summary"]


def test_tuning_presets_suggest_partial_or_full_cpu_moe_when_oversized():
    moe_header = GgufHeader(
        path="/models/huge-moe.gguf",
        file_size=60 * 1024**3,
        version=3,
        tensor_count=1200,
        kv_count=30,
        architecture="qwen3moe",
        model_name="Huge-MoE",
        block_count=48,
        embedding_length=4096,
        head_count=32,
        head_count_kv=4,
        context_length=32768,
        expert_count=128,
        expert_used_count=8,
    )
    hw_l40s = HardwareProfile(
        budget_net_gb=43.0,
        total_vram_gb=48.0,
        unified_memory=False,
        cpu_cores=32,
        gpu_name="NVIDIA L40S",
        platform_system="linux",
    )
    presets = build_tuning_presets(moe_header, hw_l40s)
    bal_lp = LlamaParams(**presets[0]["llama_params"])
    # Doit choisir un offload partiel n_cpu_moe avant cpu_moe=True
    assert bal_lp.n_cpu_moe is not None
    assert bal_lp.cpu_moe is False
    # Sans MTP, max_speed propose la config de référence llama.cpp (--spec-default)
    spd = SpeculativeParams(**presets[1]["speculative"])
    assert (spd.type, spd.ngram_n, spd.draft_min, spd.draft_max) == ("ngram-mod", 24, 48, 64)


def test_tuning_presets_nemochonk_hybrid_kv_not_overestimated():
    """
    NemoChonk (40 couches = 8 MQA + 32 SSM, indexeur K=128) : le coût KV par
    token suit `kv_heads_total` + `indexer_key_length`, pas 40 × 16 têtes.
    """
    header = GgufHeader(
        path="/models/NemoChonk-UD-Q4_K_XL-00001-of-00002.gguf",
        file_size=int(49.7 * 1024**3),
        version=3,
        tensor_count=500,
        kv_count=40,
        architecture="nemochonk",
        model_name="NemoChonk-Nano-95B-A7B",
        block_count=40,
        embedding_length=4096,
        head_count=16,
        head_count_kv=1,
        kv_layer_count_meta=8,
        kv_heads_total=8,
        key_length=256,
        value_length=256,
        indexer_key_length=128,
        context_length=131072,
        expert_count=128,
        expert_used_count=8,
        tensors=TensorInventory(count=500, total_elements=90_000_000_000, kv_layer_count=38),
    )
    assert _kv_bytes_per_token(header, "f16", "f16") == 10240.0
    assert _kv_bytes_per_token(header, "q8_0", "q8_0") == 5440.0
    assert _kv_bytes_per_token(header, "f16", "f16") * 131072 == 1280 * 1024**2
    assert _kv_bytes_per_token(header, "q8_0", "q8_0") * 131072 == 680 * 1024**2

    hw_spark = HardwareProfile(
        budget_net_gb=110.0,
        total_vram_gb=128.0,
        unified_memory=True,
        cpu_cores=20,
        gpu_name="NVIDIA GB10",
        platform_system="linux",
    )
    presets = {p["id"]: p for p in build_tuning_presets(header, hw_spark)}
    qual = presets["max_quality"]
    assert qual["llama_params"]["ctx_size"] == 131072
    assert qual["llama_params"]["cpu_moe"] is False
    assert qual["llama_params"]["n_cpu_moe"] is None
    assert qual["fits_budget"] is True
    assert qual["estimated_vram_gb"] < 65.0


# ── 3. Endpoints /admin/models/inspect, /admin/models/files, /admin/system/hardware

def test_admin_inspect_and_files_respect_allowed_model_dirs(tmp_path: Path, monkeypatch):
    allowed = tmp_path / "allowed"
    outside = tmp_path / "outside"
    allowed.mkdir()
    outside.mkdir()
    good_gguf = _write_synthetic_gguf(allowed / "model.gguf", nextn_predict_layers=1)
    evil_gguf = _write_synthetic_gguf(outside / "evil.gguf")
    # Lien symbolique sortant de l'allowlist : ne doit JAMAIS être listé ni inspectable
    escape_link = allowed / "escape.gguf"
    escape_link.symlink_to(evil_gguf)

    cfg = tmp_path / "models.yaml"
    cfg.write_text("models: []\n", encoding="utf-8")
    reg = ModelRegistry(config_path=cfg, allowed_model_dirs=[str(allowed)])

    class _FakeMM:
        def __init__(self, r):
            self.registry = r

        def status(self):
            return {
                "vram_budget": {
                    "total_gb": 48.0,
                    "overhead_gb": 2.0,
                    "safety_margin": 0.05,
                    "used_gb": 0.0,
                    "available_gb": 43.6,
                    "budget_net_gb": 43.6,
                    "gpu_measurement": {
                        "status": "unavailable",
                        "reason": "no_gpu",
                        "devices": [],
                    },
                },
                "models": [],
            }

    monkeypatch.setattr(settings, "admin_secret", "A" * 40)
    monkeypatch.setattr(settings, "cluster_mode", "local")
    monkeypatch.setattr(settings, "allowed_model_dirs", [str(allowed)])
    monkeypatch.setattr(admin, "model_manager", _FakeMM(reg))

    client = TestClient(main.app)
    headers = {"Authorization": f"Bearer {'A' * 40}"}

    # Liste des fichiers : contrôle positif (model.gguf présent) + négatif (escape.gguf exclu)
    r_files = client.get("/admin/models/files", headers=headers)
    assert r_files.status_code == 200
    paths = [f["path"] for f in r_files.json()["files"]]
    assert str(good_gguf.resolve()) in paths
    assert str(evil_gguf.resolve()) not in paths
    assert all("escape.gguf" not in p for p in paths)

    # Inspection positive
    r_ok = client.post("/admin/models/inspect", json={"path": str(good_gguf)}, headers=headers)
    assert r_ok.status_code == 200
    data = r_ok.json()
    assert data["gguf"]["has_mtp"] is True
    assert len(data["presets"]) == 3

    # Inspection refusée hors allowlist (directe et via symlink)
    r_bad = client.post("/admin/models/inspect", json={"path": str(evil_gguf)}, headers=headers)
    assert r_bad.status_code == 422
    r_link = client.post("/admin/models/inspect", json={"path": str(escape_link)}, headers=headers)
    assert r_link.status_code == 422

    # Hardware endpoint
    r_hw = client.get("/admin/system/hardware", headers=headers)
    assert r_hw.status_code == 200
    assert r_hw.json()["cluster_mode"] == "local"
    assert r_hw.json()["hardware"]["total_vram_gb"] == 48.0


# ── 4. Benchmark asynchrone 1-clic contre un faux llama-server (MockTransport) ─

def test_admin_benchmark_runs_against_local_server_and_pins(tmp_path: Path, monkeypatch):
    fake = FakeLlama(rates=Rates(decode_tps=84.5, prefill_tps=1420.0, draft_n=40, draft_accepted=30))
    runner = benchmark.BenchmarkRunner(client_factory=fake.client)

    gguf = _write_synthetic_gguf(tmp_path / "m.gguf")
    cfg = tmp_path / "models.yaml"
    cfg.write_text(
        f"models:\n  - id: m1\n    path: {gguf}\n    vram_gb: 10.0\n    enabled: true\n",
        encoding="utf-8",
    )
    reg = ModelRegistry(config_path=cfg)
    model_def = reg.get("m1")
    server = FakeServerMgr(model_def)
    loaded: set[str] = set()

    class _FakeMM:
        registry = reg

        def is_model_loaded(self, model_id: str) -> bool:
            return model_id in loaded

        async def ensure_model_loaded(self, model_id: str):
            assert model_id == "m1"
            loaded.add(model_id)
            return server

    async def _fake_probe(*, cuda_visible_devices=None, **_kwargs):
        return GpuVramMeasurement(
            status="measured",
            reason="ok",
            measured_at="2026-12-10T00:00:00Z",
            cuda_visible_devices=cuda_visible_devices,
            devices=(
                GpuVramSample(
                    index=0,
                    uuid="GPU-TEST-0",
                    name="NVIDIA L40S",
                    memory_used_mb=12288.0,
                    memory_total_mb=49152.0,
                    visible=True,
                ),
            ),
            visible_uuids=("GPU-TEST-0",),
        )

    monkeypatch.setattr(benchmark, "probe_gpu_memory", _fake_probe)
    persisted: list[dict] = []
    runner.on_finished = persisted.append

    async def _run_twice():
        j1 = runner.start(_FakeMM(), "m1", representative_prompt=3000)
        await runner._active_task
        assert j1.status == "completed", j1.error
        assert j1.decode_tokens_per_second == 84.5
        assert j1.decode_spread_pct == 0.0
        assert j1.prefill_tokens_per_second == 1420.0
        # Prefill mesuré à 512 tokens puis à la taille médiane du trafic.
        assert [p["tokens"] for p in j1.workload["prefill"]] == [512, 3000]
        assert all(p["exact"] for p in j1.workload["prefill"])
        assert j1.prompt_tokens_measured == 3000
        # Acceptation de CETTE mesure (timings par requête), pas du cumul.
        assert j1.speculative_acceptance_ratio == 0.75
        # parallel=4 par défaut : 4 flux simultanés.
        assert j1.concurrency_streams == 4
        assert j1.aggregate_tokens_per_second and j1.aggregate_tokens_per_second > 0
        assert j1.foreign_requests == 0 and j1.notes == []
        assert j1.vram_peak_gb == 12.0
        assert j1.recommended_vram_gb == 13.2  # 12.0 * 1.10
        assert j1.delta_decode_pct is None
        assert j1.cold_start_seconds == 1.25  # chargé par ce run

        j2 = runner.start(_FakeMM(), "m1")
        await runner._active_task
        assert j2.status == "completed"
        assert j2.delta_decode_pct == 0.0
        # Relance : modèle déjà chargé, aucun démarrage à froid à rapporter
        # (et surtout pas le last_load_seconds du chargement précédent).
        assert j2.cold_start_seconds is None
        assert len(runner.list_for_model("m1")) == 2

    asyncio.run(_run_twice())
    assert server.pins == ["pin", "unpin", "pin", "unpin"]
    # Prompts identiques d'un run à l'autre : le cache de prompt doit être
    # désactivé, sinon le 2e run ne mesure plus le prefill (1 token recalculé).
    assert fake.chat_payloads and all(p["cache_prompt"] is False for p in fake.chat_payloads)
    assert all(p["cache_prompt"] is False for p in fake.completion_payloads)
    # Longueur de génération imposée : un arrêt précoce ne fausse plus le débit.
    decode = [p for p in fake.chat_payloads if p["max_tokens"] == 256]
    assert len(decode) == 6 and all(p["ignore_eos"] is True for p in decode)
    # Prefill à taille exacte : la liste de tokens, pas un texte approché. Le
    # 2e run, sans trafic connu, mesure à 4 096 tokens par défaut.
    assert sorted({len(p["prompt"]) for p in fake.completion_payloads}) == [512, 3000, 4096]
    assert [p["status"] for p in persisted] == ["completed", "completed"]


def test_benchmark_without_tokenize_falls_back_to_text_prompt(tmp_path: Path):
    """Runtime sans /tokenize : prefill en texte, signalé comme approché."""
    fake = FakeLlama(tokenize=False)
    runner = benchmark.BenchmarkRunner(client_factory=fake.client)
    gguf = _write_synthetic_gguf(tmp_path / "m.gguf")
    cfg = tmp_path / "models.yaml"
    cfg.write_text(
        f"models:\n  - id: m1\n    path: {gguf}\n    vram_gb: 10.0\n    enabled: true\n"
        "    llama_params:\n      parallel: 1\n      ctx_size: 4096\n",
        encoding="utf-8",
    )
    reg = ModelRegistry(config_path=cfg)
    server = FakeServerMgr(reg.get("m1"), active_requests=3)

    class _FakeMM:
        registry = reg

        def is_model_loaded(self, model_id: str) -> bool:
            return True

        async def ensure_model_loaded(self, model_id: str):
            return server

    async def _run():
        job = runner.start(_FakeMM(), "m1")
        await runner._active_task
        return job

    job = asyncio.run(_run())
    assert job.status == "completed", job.error
    assert fake.completion_payloads == []
    assert job.workload["prefill"] and not any(p["exact"] for p in job.workload["prefill"])
    # Un seul slot : pas de passe concurrente.
    assert job.concurrency_streams is None
    # Deux requêtes de clients pendant la mesure : le résultat le dit.
    assert job.foreign_requests == 2
    assert any("requête(s) de clients" in note for note in job.notes)
    assert any("Prompt de prefill en texte" in note for note in job.notes)


def test_benchmark_refused_while_lab_measures(tmp_path: Path):
    gguf = _write_synthetic_gguf(tmp_path / "m.gguf")
    cfg = tmp_path / "models.yaml"
    cfg.write_text(
        f"models:\n  - id: m1\n    path: {gguf}\n    vram_gb: 10.0\n    enabled: true\n",
        encoding="utf-8",
    )

    class _FakeMM:
        registry = ModelRegistry(config_path=cfg)

    runner = benchmark.BenchmarkRunner()
    runner.exclusive_check = lambda: "Une expérience du labo est en cours."
    try:
        runner.start(_FakeMM(), "m1")
    except RuntimeError as exc:
        assert "labo" in str(exc)
    else:
        raise AssertionError("le benchmark aurait dû être refusé")
    assert runner.is_running is False


def test_benchmark_failure_shows_llama_server_diagnostic_to_admin(tmp_path: Path):
    """Un chargement raté expose la cause llama-server au job (route admin)."""
    from server_manager import build_load_failure

    gguf = _write_synthetic_gguf(tmp_path / "m.gguf")
    cfg = tmp_path / "models.yaml"
    cfg.write_text(
        f"models:\n  - id: m1\n    path: {gguf}\n    vram_gb: 10.0\n    enabled: true\n",
        encoding="utf-8",
    )
    reg = ModelRegistry(config_path=cfg)
    failure = build_load_failure(
        "m1",
        1,
        [
            "ggml_cuda_init: found 1 CUDA devices",
            "0.00.282.969 E srv    load_model: failed to create MTP context",
        ],
    )

    class _FailingMM:
        registry = reg

        def is_model_loaded(self, model_id: str) -> bool:
            return False

        async def ensure_model_loaded(self, model_id: str):
            raise failure

    runner = benchmark.BenchmarkRunner()

    async def _run():
        job = runner.start(_FailingMM(), "m1")
        await runner._active_task
        return job

    job = asyncio.run(_run())
    assert job.status == "failed"
    assert "speculative MTP non pris en charge" in job.error
    assert "Détail llama-server : srv    load_model: failed to create MTP context" in job.error
    # Le runner est libéré : une relance est acceptée.
    assert runner.is_running is False


def test_benchmark_reports_llama_server_crash_during_a_pass(tmp_path: Path, monkeypatch):
    """Coupure en pleine passe (log terrain DGX) : cause et code, pas l'erreur httpx brute."""
    def _disconnect(request: httpx.Request) -> httpx.Response:
        raise httpx.RemoteProtocolError("Server disconnected without sending a response.")

    monkeypatch.setattr(benchmark, "CRASH_CONFIRM_INTERVAL_SECONDS", 0.0)
    runner = benchmark.BenchmarkRunner(
        client_factory=lambda: httpx.AsyncClient(transport=httpx.MockTransport(_disconnect))
    )
    gguf = _write_synthetic_gguf(tmp_path / "m.gguf")
    cfg = tmp_path / "models.yaml"
    cfg.write_text(
        f"models:\n  - id: m1\n    path: {gguf}\n    vram_gb: 10.0\n    enabled: true\n",
        encoding="utf-8",
    )
    reg = ModelRegistry(config_path=cfg)
    model_def = reg.get("m1")
    reaped: list[bool] = []

    class _CrashingServerMgr:
        model = model_def
        last_load_seconds = 1.0
        last_crash_returncode = None
        last_crash_diagnostic = None

        def pin(self):
            pass

        def unpin(self):
            pass

        def llama_url(self, path: str) -> str:
            return f"http://127.0.0.1:8082{path}"

        def auth_headers(self) -> dict[str, str]:
            return {}

        async def reap_if_crashed(self) -> bool:
            # Le processus met un instant à disparaître : constaté au 2e essai.
            reaped.append(True)
            if len(reaped) < 2:
                return False
            self.last_crash_returncode = -6
            self.last_crash_diagnostic = "GGML_ASSERT(n_tokens > 0) failed"
            return True

    class _FakeMM:
        registry = reg

        def is_model_loaded(self, model_id: str) -> bool:
            return True

        async def ensure_model_loaded(self, model_id: str):
            return _CrashingServerMgr()

    async def _no_probe(*, cuda_visible_devices=None, **_kwargs):
        raise RuntimeError("pas de GPU en test")

    monkeypatch.setattr(benchmark, "probe_gpu_memory", _no_probe)

    async def _run():
        job = runner.start(_FakeMM(), "m1")
        await runner._active_task
        return job

    job = asyncio.run(_run())
    assert job.status == "failed"
    assert job.error == (
        "llama-server s'est arrêté pendant le benchmark (code -6, signal SIGABRT) ; "
        "le modèle sera rechargé au prochain run. "
        "Détail llama-server : GGML_ASSERT(n_tokens > 0) failed"
    )
    assert len(reaped) == 2
