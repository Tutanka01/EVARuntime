"""
Garde-fou : toute commande llama-server produite par la gateway doit être
acceptée par le llama-server épinglé (bootstrap/runtime_pins.py).

llama.cpp retire et renomme des flags d'une version à l'autre ; un flag retiré
fait échouer le démarrage de llama-server, donc le chargement du modèle
(régression réelle : --draft-max, --spec-ngram-size-n et --no-mmap émis par la
gateway alors que b13079 les refuse). Les tests unitaires qui comparent la
commande à une liste écrite à la main ne voient pas ce défaut : celui-ci
confronte chaque commande à la sortie `--help` du binaire épinglé, figée dans
tests/fixtures/llama_server_flags.json par scripts/snapshot_llama_server_flags.py.

Monter la version de llama.cpp sans régénérer le snapshot fait échouer
`test_snapshot_matches_pinned_release` ; le régénérer révèle ensuite chaque
flag que la nouvelle version a retiré.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from bootstrap.gguf_meta import GgufHeader
from bootstrap.llama_flags import FlagTable, check_argv, parse_help
from bootstrap.runtime_pins import RELEASE_COMMIT, RELEASE_TAG
from model_registry import (
    DRAFT_MODEL_SPEC_TYPES,
    SPEC_TUNABLE_FIELDS,
    LlamaParams,
    ModelDefinition,
    SpeculativeParams,
)
from tuning import HardwareProfile, build_tuning_presets

REPO_ROOT = Path(__file__).resolve().parents[2]
SNAPSHOT_PATH = Path(__file__).parent / "fixtures" / "llama_server_flags.json"
FRONTEND_PREVIEW = REPO_ROOT / "frontend" / "src" / "lib" / "llamaCmd.ts"

# Valeur d'exemple pour chaque réglage speculative (cohérentes entre elles).
_SPEC_SAMPLE_VALUES = {
    "draft_max": 8,
    "draft_min": 2,
    "draft_p_min": 0.5,
    "draft_path": "/models/draft.gguf",
    "draft_sha256": "a" * 64,
    "draft_gpu_layers": 20,
    "draft_cache_type_k": "q8_0",
    "draft_cache_type_v": "q8_0",
    "ngram_n": 12,
    "ngram_m": 32,
}


def _variant_id(value: object) -> str:
    """Nomme les cas paramétrés par leur libellé (premier élément texte)."""
    return value if isinstance(value, str) else ""


@pytest.fixture(scope="module")
def snapshot() -> dict:
    return json.loads(SNAPSHOT_PATH.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def table(snapshot: dict) -> FlagTable:
    return FlagTable.from_json_dict(snapshot)


def _model(
    llama: dict | None = None,
    speculative: dict | None = None,
    *,
    vision: bool = False,
) -> ModelDefinition:
    return ModelDefinition(
        id="flag-check",
        path=Path("/models/model.gguf"),
        description="",
        vram_gb=8.0,
        enabled=True,
        capabilities=["chat", "vision"] if vision else ["chat"],
        llama_params=LlamaParams(**(llama or {})),
        mmproj_path=Path("/models/mmproj.gguf") if vision else None,
        speculative=SpeculativeParams(**speculative) if speculative else None,
    )


def _argv(model: ModelDefinition) -> list[str]:
    cmd = model.build_llama_cmd(
        Path("/opt/llama-server"), "127.0.0.1", 8081, Path("/var/log/llama.log")
    )
    return cmd[1:]


def _speculative_variants() -> list[tuple[str, dict]]:
    variants: list[tuple[str, dict]] = []
    for spec_type, tunable in sorted(SPEC_TUNABLE_FIELDS.items()):
        defaults = {"type": spec_type}
        if spec_type in DRAFT_MODEL_SPEC_TYPES:
            defaults["draft_path"] = _SPEC_SAMPLE_VALUES["draft_path"]
        variants.append((f"{spec_type}-defaults", defaults))
        full = {"type": spec_type, **{k: _SPEC_SAMPLE_VALUES[k] for k in tunable}}
        variants.append((f"{spec_type}-all-tunables", full))
    return variants


def _llama_variants() -> list[tuple[str, dict]]:
    return [
        ("defaults", {}),
        ("flash-attn-off", {"flash_attn": False}),
        (
            "every-optional-flag",
            {
                "kv_unified": True,
                "jinja": True,
                "reasoning_format": "deepseek",
                "slot_prompt_similarity": 0.5,
                "cache_ram_mib": 2048,
                "n_cpu_moe": 12,
                "no_mmap": True,
                "temp": 0.6,
                "top_p": 0.95,
                "top_k": 40,
                "min_p": 0.05,
                "presence_penalty": 0.1,
            },
        ),
        ("cpu-moe", {"cpu_moe": True}),
        *[(f"cache-ram-{value}", {"cache_ram_mib": value}) for value in (-1, 0, 8192)],
        *[(f"reasoning-{fmt}", {"reasoning_format": fmt}) for fmt in ("auto", "deepseek", "none")],
    ]


def _preset_variants() -> list[tuple[str, dict, dict | None]]:
    headers = {
        "dense-8b": GgufHeader(
            path="/models/dense.gguf", file_size=5 * 1024**3, version=3,
            tensor_count=300, kv_count=30, architecture="llama", model_name="Dense-8B",
            block_count=32, embedding_length=4096, head_count=32, head_count_kv=8,
            context_length=131072,
        ),
        "mtp-moe": GgufHeader(
            path="/models/mtp.gguf", file_size=60 * 1024**3, version=3,
            tensor_count=1200, kv_count=40, architecture="glm4moe", model_name="GLM-MTP",
            block_count=46, embedding_length=4096, head_count=96, head_count_kv=8,
            context_length=131072, expert_count=128, expert_used_count=8,
            nextn_predict_layers=1,
        ),
        "huge-moe": GgufHeader(
            path="/models/huge.gguf", file_size=120 * 1024**3, version=3,
            tensor_count=1500, kv_count=40, architecture="qwen3moe", model_name="Huge-MoE",
            block_count=48, embedding_length=4096, head_count=32, head_count_kv=4,
            context_length=32768, expert_count=128, expert_used_count=8,
        ),
    }
    hardware = {
        "gpu-24gb": HardwareProfile(
            budget_net_gb=20.0, total_vram_gb=24.0, unified_memory=False, cpu_cores=16,
        ),
        "dgx-spark": HardwareProfile(
            budget_net_gb=110.0, total_vram_gb=128.0, unified_memory=True, cpu_cores=20,
        ),
    }
    variants = []
    for header_name, header in headers.items():
        for hw_name, hw in hardware.items():
            for preset in build_tuning_presets(header, hw):
                variants.append((
                    f"{preset['id']}@{header_name}/{hw_name}",
                    preset["llama_params"],
                    preset["speculative"],
                ))
    return variants


# ── Le snapshot correspond au binaire épinglé ─────────────────────────────────

def test_snapshot_matches_pinned_release(snapshot: dict):
    message = (
        "Snapshot des flags llama-server périmé : relancer "
        "`python scripts/snapshot_llama_server_flags.py --binary <llama-server épinglé>`."
    )
    assert snapshot["release_tag"] == RELEASE_TAG, message
    assert snapshot["commit"] == RELEASE_COMMIT, message


def test_snapshot_sees_both_accepted_and_removed_flags(table: FlagTable):
    # Contrôle positif : sans lui, un snapshot vide ou mal lu rendrait le
    # garde-fou inerte (tout flag « inconnu » ou rien de « retiré »).
    assert len(table.flags) > 200
    for flag in ("--model", "--port", "-ngl", "--spec-type", "--spec-draft-n-max", "--load-mode", "--cache-ram"):
        assert flag in table.flags
    for flag in ("--draft-max", "--draft-min", "--spec-ngram-size-n", "--spec-ngram-size-m"):
        assert flag in table.removed
    assert "--no-mmap" not in table.flags
    assert table.choices("-fa") == (frozenset({"on", "off", "auto"}), False)
    spec_types, multi = table.choices("--spec-type")
    assert multi and {"draft-mtp", "draft-simple", "ngram-mod", "ngram-cache"} <= spec_types
    # Les types eagle3 / dflash / dflash2 du registre se lancent avec ces valeurs.
    assert {"draft-eagle3", "draft-dflash", "draft-dflash2"} <= spec_types
    assert "-lv" in table.flags


def test_check_argv_reports_every_kind_of_problem(table: FlagTable):
    problems = check_argv(
        ["--draft-max", "16", "--bogus", "-fa", "maybe", "--spec-type", "draft-mtp,nope", "--port"],
        table,
    )
    assert any("--draft-max" in p and "retiré" in p for p in problems)
    assert any("--bogus" in p and "inconnu" in p for p in problems)
    assert any("-fa maybe" in p for p in problems)
    assert any("nope" in p for p in problems)
    assert any("--port" in p and "manquante" in p for p in problems)


# ── Chaque commande émise par la gateway passe le llama-server épinglé ────────

@pytest.mark.parametrize(("name", "llama"), _llama_variants(), ids=_variant_id)
def test_llama_params_emit_only_pinned_flags(table: FlagTable, name: str, llama: dict):
    assert check_argv(_argv(_model(llama)), table) == []


def test_vision_model_emits_only_pinned_flags(table: FlagTable):
    argv = _argv(_model(vision=True))
    assert "--mmproj" in argv
    assert check_argv(argv, table) == []


@pytest.mark.parametrize(("name", "speculative"), _speculative_variants(), ids=_variant_id)
def test_speculative_emits_only_pinned_flags(table: FlagTable, name: str, speculative: dict):
    argv = _argv(_model(speculative=speculative))
    assert "--spec-type" in argv
    assert check_argv(argv, table) == []


@pytest.mark.parametrize(
    ("name", "llama", "speculative"),
    _preset_variants(),
    ids=_variant_id,
)
def test_tuning_presets_emit_only_pinned_flags(
    table: FlagTable, name: str, llama: dict, speculative: dict | None
):
    assert check_argv(_argv(_model(llama, speculative)), table) == []


# ── L'aperçu de commande de la console admin ne montre que des flags valides ──

def test_frontend_command_preview_only_uses_pinned_flags(table: FlagTable):
    literals = set(re.findall(r'"(-{1,2}[a-z][a-z0-9-]*)"', FRONTEND_PREVIEW.read_text("utf-8")))
    # Contrôle positif : l'extraction voit bien les flags de l'aperçu.
    assert {"-ngl", "--spec-type", "--spec-draft-n-max", "--load-mode"} <= literals
    invalid = sorted(f for f in literals if f in table.removed or f not in table.flags)
    assert invalid == [], f"flags absents du llama-server épinglé : {invalid}"


# ── Analyse de --help ─────────────────────────────────────────────────────────

def _help_line(names: str, desc: str = "") -> str:
    return f"{names:<40}{desc}" if len(names) < 40 else names


def test_parse_help_handles_aliases_values_overflow_and_removed():
    text = "\n".join([
        "----- common params -----",
        "",
        _help_line("-t,    --threads N", "number of CPU threads"),
        " " * 40 + "(env: LLAMA_ARG_THREADS)",
        _help_line("-fa,   --flash-attn [on|off|auto]", "set Flash Attention use"),
        _help_line("-kvu,  --kv-unified, -no-kvu, --no-kv-unified"),
        " " * 40 + "use single unified KV buffer",
        _help_line("--draft, --draft-n, --draft-max N", "the argument has been removed. use"),
        " " * 40 + "--spec-draft-n-max",
        _help_line("--spec-type none,draft-simple,ngram-mod", "comma-separated list"),
    ])
    table = parse_help(text)
    assert table.flags["-t"] == table.flags["--threads"] == "N"
    assert table.flags["--no-kv-unified"] is None
    assert table.choices("--flash-attn") == (frozenset({"on", "off", "auto"}), False)
    assert table.choices("--spec-type") == (frozenset({"none", "draft-simple", "ngram-mod"}), True)
    assert table.removed == {"--draft", "--draft-n", "--draft-max"}
    assert "--draft-max" not in table.flags


# ── --cache-ram et têtes EAGLE-3 / DFlash ─────────────────────────────────────

def test_cache_ram_is_emitted_only_when_configured():
    assert "--cache-ram" not in _argv(_model())
    for value in (-1, 0, 4096):
        argv = _argv(_model({"cache_ram_mib": value}))
        assert argv[argv.index("--cache-ram") + 1] == str(value)


@pytest.mark.parametrize(
    ("spec_type", "flag"),
    [("eagle3", "draft-eagle3"), ("dflash", "draft-dflash"), ("dflash2", "draft-dflash2")],
)
def test_head_types_launch_their_native_spec_type(table: FlagTable, spec_type: str, flag: str):
    argv = _argv(_model(speculative={
        "type": spec_type, "draft_path": "/models/head.gguf", "draft_max": 15,
    }))
    assert argv[argv.index("--spec-type") + 1] == flag
    assert argv[argv.index("--spec-draft-model") + 1] == "/models/head.gguf"
    assert argv[argv.index("--spec-draft-n-max") + 1] == "15"
    assert "draft-simple" not in argv
    assert check_argv(argv, table) == []


def test_mtp_with_external_draft_emits_only_pinned_flags(table: FlagTable):
    argv = _argv(_model(speculative={
        "type": "mtp", "draft_path": "/models/mtp.gguf", "draft_max": 3, "draft_p_min": 0.5,
    }))
    assert argv[argv.index("--spec-type") + 1] == "draft-mtp"
    assert argv[argv.index("--spec-draft-model") + 1] == "/models/mtp.gguf"
    assert check_argv(argv, table) == []
