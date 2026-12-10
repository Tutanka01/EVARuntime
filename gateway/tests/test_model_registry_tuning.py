"""Tests de tuning llama.cpp, Speculative Decoding étendu (MTP/Draft/N-gram) et DGX Spark."""
from __future__ import annotations

import asyncio
import hashlib
import subprocess
from pathlib import Path

import pytest

from integrity import attest_model_artifacts, reset_integrity_cache
from model_registry import (
    IntegrityError,
    LlamaParams,
    ModelRegistry,
    SpeculativeParams,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
GPU_LIB = REPO_ROOT / "gateway" / "deploy" / "gpu-preflight-lib.sh"


def _make_reg(allowed_dirs: list[Path] | None = None) -> ModelRegistry:
    reg = ModelRegistry.__new__(ModelRegistry)
    reg._allowed_dirs = [d.resolve() for d in (allowed_dirs or [])]
    return reg


def _cmd(model) -> list[str]:
    return model.build_llama_cmd(
        binary=Path("/usr/bin/llama-server"),
        host="127.0.0.1",
        port=8081,
        log_path=Path("/tmp/llama.log"),
    )


# ── LlamaParams étendus ───────────────────────────────────────────────────────

def test_llama_params_new_flags_emitted_when_set():
    reg = _make_reg()
    model = reg._parse_entry({
        "id": "spark-70b",
        "path": "/models/spark-70b.gguf",
        "vram_gb": 48.0,
        "llama_params": {
            "kv_unified": True,
            "jinja": True,
            "reasoning_format": "deepseek",
            "slot_prompt_similarity": 0.5,
            "n_cpu_moe": 12,
            "no_mmap": True,
            "temp": 0.6,
            "top_p": 0.95,
            "top_k": 40,
            "min_p": 0.05,
            "presence_penalty": 0.1,
        },
    })
    cmd = _cmd(model)
    assert "--kv-unified" in cmd
    assert "--jinja" in cmd
    assert cmd[cmd.index("--reasoning-format") + 1] == "deepseek"
    assert cmd[cmd.index("--slot-prompt-similarity") + 1] == "0.5"
    assert cmd[cmd.index("--n-cpu-moe") + 1] == "12"
    assert "--cpu-moe" not in cmd
    assert "--no-mmap" in cmd
    assert cmd[cmd.index("--temp") + 1] == "0.6"
    assert cmd[cmd.index("--top-p") + 1] == "0.95"
    assert cmd[cmd.index("--top-k") + 1] == "40"
    assert cmd[cmd.index("--min-p") + 1] == "0.05"
    assert cmd[cmd.index("--presence-penalty") + 1] == "0.1"
    assert "--context-shift" not in cmd
    assert "--api-key" not in cmd


@pytest.mark.parametrize(
    "kwargs",
    [
        {"cpu_moe": True, "n_cpu_moe": 4},
        {"n_cpu_moe": 0},
        {"n_cpu_moe": True},
        {"kv_unified": "true"},
        {"jinja": 1},
        {"no_mmap": "yes"},
        {"reasoning_format": "unknown"},
        {"slot_prompt_similarity": 1.5},
        {"slot_prompt_similarity": -0.1},
        {"temp": -0.1},
        {"top_p": 0.0},
        {"top_p": 1.2},
        {"top_k": -1},
        {"min_p": 1.1},
        {"presence_penalty": 2.5},
        {"presence_penalty": -2.5},
    ],
)
def test_llama_params_new_fields_validation(kwargs):
    with pytest.raises(ValueError):
        LlamaParams(**kwargs)


# ── SpeculativeParams (draft + ngram) ─────────────────────────────────────────

def test_speculative_draft_cmd_and_allowed_dirs(tmp_path: Path):
    allowed = tmp_path / "models"
    allowed.mkdir()
    main_gguf = allowed / "main.gguf"
    draft_gguf = allowed / "draft.gguf"
    main_gguf.write_bytes(b"GGUF")
    draft_gguf.write_bytes(b"GGUF")

    reg = _make_reg([allowed])
    model = reg._parse_entry({
        "id": "llama-70b",
        "path": str(main_gguf),
        "vram_gb": 42.0,
        "speculative": {
            "type": "draft",
            "draft_path": str(draft_gguf),
            "draft_max": 12,
            "draft_min": 2,
            "draft_p_min": 0.4,
            "draft_gpu_layers": 999,
        },
    })
    cmd = _cmd(model)
    assert cmd[cmd.index("--model-draft") + 1] == str(draft_gguf)
    assert cmd[cmd.index("--draft-max") + 1] == "12"
    assert cmd[cmd.index("--draft-min") + 1] == "2"
    assert cmd[cmd.index("--draft-p-min") + 1] == "0.4"
    assert cmd[cmd.index("-ngld") + 1] == "999"
    assert "--spec-type" not in cmd

    # Un draft hors ALLOWED_MODEL_DIRS est refusé fail-closed
    outside = tmp_path / "evil.gguf"
    outside.write_bytes(b"GGUF")
    with pytest.raises(ValueError, match="répertoire autorisé"):
        reg._parse_entry({
            "id": "llama-70b",
            "path": str(main_gguf),
            "vram_gb": 42.0,
            "speculative": {"type": "draft", "draft_path": str(outside)},
        })


def test_speculative_ngram_cmd_and_cross_field_rejection():
    reg = _make_reg()
    model = reg._parse_entry({
        "id": "coder-32b",
        "path": "/models/coder.gguf",
        "vram_gb": 22.0,
        "speculative": {
            "type": "ngram-cache",
            "draft_max": 16,
            "ngram_n": 12,
            "ngram_m": 48,
        },
    })
    cmd = _cmd(model)
    assert cmd[cmd.index("--spec-type") + 1] == "ngram-cache"
    assert cmd[cmd.index("--spec-draft-n-max") + 1] == "16"
    assert cmd[cmd.index("--spec-ngram-size-n") + 1] == "12"
    assert cmd[cmd.index("--spec-ngram-size-m") + 1] == "48"

    with pytest.raises(ValueError):
        SpeculativeParams(type="draft")  # draft_path manquant
    with pytest.raises(ValueError):
        SpeculativeParams(type="mtp", draft_path=Path("/models/d.gguf"))
    with pytest.raises(ValueError):
        SpeculativeParams(type="mtp", ngram_n=8)


# ── Attestation SHA-256 fail-closed sur le modèle draft ───────────────────────

def test_draft_sha256_integrity_fail_closed(tmp_path: Path):
    reset_integrity_cache()
    main_gguf = tmp_path / "main.gguf"
    draft_gguf = tmp_path / "draft.gguf"
    main_gguf.write_bytes(b"main-weights")
    draft_gguf.write_bytes(b"draft-weights")
    good_sha = hashlib.sha256(b"draft-weights").hexdigest()
    bad_sha = "0" * 64

    reg = _make_reg([tmp_path])
    ok_model = reg._parse_entry({
        "id": "m-ok",
        "path": str(main_gguf),
        "vram_gb": 8.0,
        "speculative": {
            "type": "draft",
            "draft_path": str(draft_gguf),
            "draft_sha256": good_sha,
        },
    })
    asyncio.run(attest_model_artifacts(ok_model))

    bad_model = reg._parse_entry({
        "id": "m-bad",
        "path": str(main_gguf),
        "vram_gb": 8.0,
        "speculative": {
            "type": "draft",
            "draft_path": str(draft_gguf),
            "draft_sha256": bad_sha,
        },
    })
    with pytest.raises(IntegrityError, match="draft"):
        asyncio.run(attest_model_artifacts(bad_model))
    reset_integrity_cache()


# ── Persistance YAML comment-preserving sur update(speculative, capabilities) ─

def test_update_preserves_comments_across_speculative_lifecycle(tmp_path: Path):
    cfg = tmp_path / "models.yaml"
    draft_file = tmp_path / "draft.gguf"
    draft_file.write_bytes(b"GGUF")
    cfg.write_text(
        "# En-tête d'exploitation précieux\n"
        "models:\n"
        "  - id: \"m1\"\n"
        "    path: \"/models/m1.gguf\"\n"
        "    vram_gb: 20.0  # calibré sur GB10\n"
        "    enabled: true\n"
        "    capabilities:\n"
        "      - text_generation\n"
        "    llama_params:\n"
        "      ctx_size: 16384  # contexte initial\n"
        "      parallel: 2\n",
        encoding="utf-8",
    )
    reg = ModelRegistry(config_path=cfg)

    # 1. Ajout de speculative (ngram-cache) + kv_unified + jinja + capabilities
    reg.update(
        "m1",
        llama_params={"ctx_size": 32768, "parallel": 2, "kv_unified": True, "jinja": True},
        speculative={"type": "ngram-cache", "draft_max": 12, "ngram_n": 10},
        capabilities=["text_generation", "streaming", "tool_calls"],
    )
    text1 = cfg.read_text(encoding="utf-8")
    assert "# En-tête d'exploitation précieux" in text1
    assert "# calibré sur GB10" in text1
    assert "# contexte initial" in text1
    reloaded = ModelRegistry(config_path=cfg).get("m1")
    assert reloaded is not None
    assert reloaded.llama_params.kv_unified is True
    assert reloaded.llama_params.jinja is True
    assert reloaded.speculative == SpeculativeParams(type="ngram-cache", draft_max=12, ngram_n=10)
    assert reloaded.capabilities == ["text_generation", "streaming", "tool_calls"]

    # 2. Modification vers draft model
    reg.update(
        "m1",
        speculative={"type": "draft", "draft_path": str(draft_file), "draft_max": 8},
    )
    reloaded2 = ModelRegistry(config_path=cfg).get("m1")
    assert reloaded2.speculative.type == "draft"
    assert reloaded2.speculative.draft_path == draft_file

    # 3. Désactivation explicite (speculative=None)
    reg.update("m1", speculative=None)
    text3 = cfg.read_text(encoding="utf-8")
    assert "# En-tête d'exploitation précieux" in text3
    reloaded3 = ModelRegistry(config_path=cfg).get("m1")
    assert reloaded3.speculative is None


# ── OPS-027 : Budget VRAM mémoire unifiée (DGX Spark / GB10, Jetson) ──────────

def test_unified_memory_vram_budget_dgx_spark(tmp_path: Path):
    probe = tmp_path / "nvidia-smi"
    probe.write_text("#!/bin/sh\necho '0, [N/A]'\n", encoding="utf-8")
    probe.chmod(0o755)
    meminfo = tmp_path / "meminfo"
    # 128 GiB exacts = 134217728 kB → 80 % = 102.4 GiB
    meminfo.write_text("MemTotal:       134217728 kB\nMemFree:        100000000 kB\n", encoding="utf-8")

    res = subprocess.run(
        ["bash", "-c", f'source "{GPU_LIB}"; deploy_gpu_unified_vram_budget "{probe}" "{meminfo}"'],
        capture_output=True, text=True,
    )
    assert res.returncode == 0, res.stderr
    assert res.stdout.strip() == "102.4 0"

    # Un GPU discret numérique est rejeté (géré par deploy_gpu_vram_budget)
    probe_disc = tmp_path / "nvidia-smi-disc"
    probe_disc.write_text("#!/bin/sh\necho '0, 46068'\n", encoding="utf-8")
    probe_disc.chmod(0o755)
    res_disc = subprocess.run(
        ["bash", "-c", f'source "{GPU_LIB}"; deploy_gpu_unified_vram_budget "{probe_disc}" "{meminfo}"'],
        capture_output=True, text=True,
    )
    assert res_disc.returncode == 1
