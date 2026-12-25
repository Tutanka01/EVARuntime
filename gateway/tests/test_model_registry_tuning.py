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
    # --no-mmap a été retiré de llama.cpp : chargement sans mmap = --load-mode none
    assert "--no-mmap" not in cmd
    assert cmd[cmd.index("--load-mode") + 1] == "none"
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
        {"cache_ram_mib": -2},
        {"cache_ram_mib": 1024 * 1024 + 1},
        {"cache_ram_mib": 512.5},
        {"cache_ram_mib": True},
        {"cache_ram_mib": "8192"},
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


def _entry(llama_params: dict | None = None):
    return _make_reg()._parse_entry({
        "id": "ram-cap", "path": "/models/m.gguf", "vram_gb": 8.0,
        **({"llama_params": llama_params} if llama_params is not None else {}),
    })


def test_cache_ram_is_left_to_llama_server_unless_configured():
    model = _entry()
    assert model.llama_params.cache_ram_mib is None
    assert "--cache-ram" not in _cmd(model)
    # Rien n'est écrit dans le YAML tant que le réglage n'existe pas.
    assert "cache_ram_mib" not in model.to_dict()["llama_params"]


@pytest.mark.parametrize("value", [-1, 0, 512, 8192, 1024 * 1024])
def test_cache_ram_is_emitted_and_round_trips(value):
    model = _entry({"cache_ram_mib": value})
    cmd = _cmd(model)
    assert cmd[cmd.index("--cache-ram") + 1] == str(value)
    saved = model.to_dict()["llama_params"]
    assert saved["cache_ram_mib"] == value
    assert _entry(saved).llama_params.cache_ram_mib == value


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
    # Sans --spec-type draft-simple, llama-server charge le draft sans drafter.
    assert cmd[cmd.index("--spec-type") + 1] == "draft-simple"
    assert cmd[cmd.index("--spec-draft-model") + 1] == str(draft_gguf)
    assert cmd[cmd.index("--spec-draft-n-max") + 1] == "12"
    assert cmd[cmd.index("--spec-draft-n-min") + 1] == "2"
    assert cmd[cmd.index("--spec-draft-p-min") + 1] == "0.4"
    assert cmd[cmd.index("--spec-draft-ngl") + 1] == "999"
    # --draft-max/--draft-min sont retirés de llama.cpp (échec au démarrage) ;
    # --model-draft/-ngld restent des alias, la forme canonique est préférée.
    for old_flag in ("--draft-max", "--draft-min", "--model-draft", "-ngld"):
        assert old_flag not in cmd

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


def _spec_cmd(speculative: dict) -> list[str]:
    model = _make_reg()._parse_entry({
        "id": "coder-32b",
        "path": "/models/coder.gguf",
        "vram_gb": 22.0,
        "speculative": speculative,
    })
    cmd = _cmd(model)
    return cmd[cmd.index("--spec-type"):]


def test_speculative_ngram_simple_uses_its_own_size_flags():
    assert _spec_cmd({"type": "ngram-simple", "ngram_n": 12, "ngram_m": 48}) == [
        "--spec-type", "ngram-simple",
        "--spec-ngram-simple-size-n", "12",
        "--spec-ngram-simple-size-m", "48",
    ]
    # Sans réglage : défauts de llama-server, aucun flag de taille.
    assert _spec_cmd({"type": "ngram-simple"}) == ["--spec-type", "ngram-simple"]


def test_speculative_ngram_mod_always_passes_min_and_max_together():
    # Le défaut llama.cpp de n-min (48) dépasserait un n-max plus petit.
    assert _spec_cmd({"type": "ngram-mod"}) == [
        "--spec-type", "ngram-mod",
        "--spec-ngram-mod-n-max", "16",
        "--spec-ngram-mod-n-min", "0",
    ]
    assert _spec_cmd(
        {"type": "ngram-mod", "draft_max": 64, "draft_min": 48, "ngram_n": 24}
    ) == [
        "--spec-type", "ngram-mod",
        "--spec-ngram-mod-n-max", "64",
        "--spec-ngram-mod-n-min", "48",
        "--spec-ngram-mod-n-match", "24",
    ]


def test_speculative_ngram_cache_has_no_tunable_flag():
    assert _spec_cmd({"type": "ngram-cache"}) == ["--spec-type", "ngram-cache"]


@pytest.mark.parametrize(
    ("kwargs", "inert"),
    [
        # --spec-draft-* ne règle que les méthodes à modèle draft.
        ({"type": "ngram-cache", "draft_max": 32}, "draft_max"),
        ({"type": "ngram-cache", "ngram_n": 12}, "ngram_n"),
        ({"type": "ngram-simple", "draft_min": 2}, "draft_min"),
        ({"type": "ngram-simple", "draft_p_min": 0.5}, "draft_p_min"),
        ({"type": "ngram-mod", "ngram_m": 48}, "ngram_m"),
        ({"type": "ngram-mod", "draft_p_min": 0.2}, "draft_p_min"),
    ],
)
def test_speculative_rejects_settings_without_effect(kwargs, inert):
    with pytest.raises(ValueError, match=f"{inert} sans effet"):
        SpeculativeParams(**kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"type": "ngram-simple", "ngram_n": 1025},
        {"type": "ngram-simple", "ngram_m": 2048},
        {"type": "ngram-mod", "draft_max": 1025},
    ],
)
def test_speculative_rejects_ngram_values_llama_server_refuses(kwargs):
    with pytest.raises(ValueError, match="≤ 1024"):
        SpeculativeParams(**kwargs)


def test_speculative_cross_field_rejection():

    with pytest.raises(ValueError):
        SpeculativeParams(type="draft")  # draft_path manquant
    with pytest.raises(ValueError):
        SpeculativeParams(type="dflash2")  # draft_path manquant
    with pytest.raises(ValueError):
        SpeculativeParams(type="mtp", draft_gpu_layers=10)  # draft_path manquant
    with pytest.raises(ValueError):
        SpeculativeParams(type="mtp", draft_sha256="a" * 64)  # draft_path manquant
    with pytest.raises(ValueError):
        SpeculativeParams(type="mtp", draft_cache_type_k="q8_0")  # draft_path manquant
    with pytest.raises(ValueError):
        SpeculativeParams(type="ngram-mod", draft_path=Path("/models/d.gguf"))
    with pytest.raises(ValueError):
        SpeculativeParams(type="mtp", ngram_n=8)


# ── Têtes EAGLE-3, DFlash et DFlash 2 ────────────────────────────────────────

_HEAD_TYPES = {
    "eagle3": "draft-eagle3",
    "dflash": "draft-dflash",
    "dflash2": "draft-dflash2",
}


@pytest.mark.parametrize(("spec_type", "flag"), sorted(_HEAD_TYPES.items()))
def test_head_types_launch_with_their_native_spec_type(tmp_path: Path, spec_type: str, flag: str):
    allowed = tmp_path / "models"
    allowed.mkdir()
    head = allowed / "head.gguf"
    head.write_bytes(b"GGUF")
    model = _make_reg([allowed])._parse_entry({
        "id": "qwen3-4b", "path": str(allowed / "main.gguf"), "vram_gb": 8.0,
        "speculative": {
            "type": spec_type, "draft_path": str(head), "draft_max": 15,
            "draft_gpu_layers": 99, "draft_cache_type_k": "q8_0", "draft_cache_type_v": "q8_0",
        },
    })
    cmd = _cmd(model)
    assert cmd[cmd.index("--spec-type") + 1] == flag
    assert "draft-simple" not in cmd
    assert cmd[cmd.index("--spec-draft-model") + 1] == str(head)
    assert cmd[cmd.index("--spec-draft-n-max") + 1] == "15"
    assert cmd[cmd.index("--spec-draft-ngl") + 1] == "99"
    assert cmd[cmd.index("--spec-draft-type-k") + 1] == "q8_0"
    assert "--spec-draft-n-min" not in cmd and "--spec-draft-p-min" not in cmd
    # Le round-trip YAML garde le type et le chemin.
    saved = model.to_dict()["speculative"]
    assert (saved["type"], saved["draft_path"]) == (spec_type, str(head))


@pytest.mark.parametrize("spec_type", sorted(_HEAD_TYPES))
def test_head_types_keep_the_draft_path_guards(tmp_path: Path, spec_type: str):
    allowed = tmp_path / "models"
    allowed.mkdir()
    outside = tmp_path / "evil.gguf"
    outside.write_bytes(b"GGUF")
    with pytest.raises(ValueError, match="répertoire autorisé"):
        _make_reg([allowed])._parse_entry({
            "id": "m", "path": str(allowed / "main.gguf"), "vram_gb": 8.0,
            "speculative": {"type": spec_type, "draft_path": str(outside)},
        })
    with pytest.raises(ValueError, match="draft_path est obligatoire"):
        SpeculativeParams(type=spec_type)
    # Positif : sans le type, le même chemin reste refusé là où il n'a pas de sens.
    with pytest.raises(ValueError, match="draft_path n'est admis"):
        SpeculativeParams(type="ngram-mod", draft_path=Path("/models/head.gguf"))


@pytest.mark.parametrize(
    ("spec_type", "kwargs", "inert"),
    [
        # La documentation n'associe ni n-min ni p-min à ces types.
        ("eagle3", {"draft_min": 2}, "draft_min"),
        ("eagle3", {"draft_p_min": 0.5}, "draft_p_min"),
        ("dflash", {"draft_min": 2}, "draft_min"),
        ("dflash", {"ngram_n": 4}, "ngram_n"),
    ],
)
def test_head_types_reject_settings_the_doc_does_not_cover(spec_type, kwargs, inert):
    with pytest.raises(ValueError, match=inert):
        SpeculativeParams(type=spec_type, draft_path=Path("/models/head.gguf"), **kwargs)


@pytest.mark.parametrize("spec_type", sorted(_HEAD_TYPES))
def test_head_sha256_integrity_fail_closed(tmp_path: Path, spec_type: str):
    reset_integrity_cache()
    main_gguf = tmp_path / "main.gguf"
    head = tmp_path / "head.gguf"
    main_gguf.write_bytes(b"main-weights")
    head.write_bytes(b"head-weights")
    reg = _make_reg([tmp_path])

    def model(sha: str):
        return reg._parse_entry({
            "id": "m", "path": str(main_gguf), "vram_gb": 8.0,
            "speculative": {"type": spec_type, "draft_path": str(head), "draft_sha256": sha},
        })

    asyncio.run(attest_model_artifacts(model(hashlib.sha256(b"head-weights").hexdigest())))
    with pytest.raises(IntegrityError, match="draft"):
        asyncio.run(attest_model_artifacts(model("0" * 64)))
    reset_integrity_cache()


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

    # 1. Ajout de speculative (ngram-mod) + kv_unified + jinja + capabilities
    reg.update(
        "m1",
        llama_params={"ctx_size": 32768, "parallel": 2, "kv_unified": True, "jinja": True},
        speculative={"type": "ngram-mod", "draft_max": 12, "ngram_n": 10},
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
    assert reloaded.speculative == SpeculativeParams(type="ngram-mod", draft_max=12, ngram_n=10)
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


# ── Schéma admin et registre : mêmes règles speculative ───────────────────────

@pytest.mark.parametrize(
    "payload",
    [
        {"type": "mtp", "draft_max": 8, "draft_min": 2, "draft_p_min": 0.5},
        {"type": "draft", "draft_path": "/models/d.gguf", "draft_gpu_layers": 20},
        {"type": "eagle3", "draft_path": "/models/h.gguf", "draft_max": 8, "draft_gpu_layers": 20},
        {"type": "dflash", "draft_path": "/models/h.gguf", "draft_max": 15},
        {"type": "dflash2", "draft_path": "/models/h.gguf", "draft_max": 7},
        {"type": "eagle3"},
        {"type": "dflash2"},
        {"type": "dflash", "draft_path": "/models/h.gguf", "draft_min": 2},
        {"type": "dflash2", "draft_path": "/models/h.gguf", "draft_min": 2},
        {"type": "eagle3", "draft_path": "/models/h.gguf", "draft_p_min": 0.5},
        {"type": "ngram-simple", "ngram_n": 12, "ngram_m": 48},
        {"type": "ngram-mod", "draft_max": 64, "draft_min": 48, "ngram_n": 24},
        {"type": "ngram-cache"},
        {"type": "ngram-cache", "draft_max": 32},
        {"type": "ngram-cache", "ngram_n": 12},
        {"type": "ngram-simple", "draft_min": 2},
        {"type": "ngram-mod", "ngram_m": 48},
        {"type": "ngram-mod", "draft_max": 2048},
        {"type": "ngram-simple", "ngram_n": 4096},
        {"type": "mtp", "ngram_n": 8},
        {"type": "mtp", "draft_path": "/models/mtp.gguf", "draft_max": 3, "draft_p_min": 0.5},
        {"type": "mtp", "draft_gpu_layers": 20},
        {"type": "mtp", "draft_cache_type_k": "q8_0"},
        {"type": "ngram-mod", "draft_path": "/models/d.gguf"},
    ],
)
def test_admin_schema_and_registry_agree_on_speculative(payload):
    """Un bloc refusé par le registre ne doit jamais passer le schéma admin (et inversement)."""
    from pydantic import ValidationError

    from schemas import SpeculativeParamsSchema

    try:
        SpeculativeParams(**payload)
        registry_ok = True
    except ValueError:
        registry_ok = False
    try:
        SpeculativeParamsSchema(**payload)
        schema_ok = True
    except ValidationError:
        schema_ok = False
    assert schema_ok == registry_ok


@pytest.mark.parametrize("value", [-1, 0, 4096, 1024 * 1024])
def test_admin_schema_and_registry_agree_on_cache_ram(value):
    from schemas import LlamaParamsSchema

    assert LlamaParamsSchema(cache_ram_mib=value).cache_ram_mib == value
    assert LlamaParams(cache_ram_mib=value).cache_ram_mib == value


@pytest.mark.parametrize("value", [-2, 1024 * 1024 + 1, 1.5, "8192", True])
def test_admin_schema_and_registry_refuse_the_same_cache_ram(value):
    from pydantic import ValidationError

    from schemas import LlamaParamsSchema

    with pytest.raises(ValueError):
        LlamaParams(cache_ram_mib=value)
    with pytest.raises(ValidationError):
        LlamaParamsSchema(cache_ram_mib=value)
