"""REG-001/REG-002 — contrat strict du registre et des modèles vision."""
from __future__ import annotations

import pytest
from pydantic import ValidationError

from model_registry import ModelRegistry
from schemas import ModelEntryCreate, ModelEntryUpdate


def _registry() -> ModelRegistry:
    """Construit un registre sans toucher au fichier de production."""
    registry = ModelRegistry.__new__(ModelRegistry)
    registry._allowed_dirs = []
    return registry


def _entry(**overrides) -> dict:
    entry = {
        "id": "model-test",
        "path": "/models/model-test.gguf",
        "description": "Modèle de test",
        "vram_gb": 5.0,
        "enabled": True,
        "capabilities": ["text_generation"],
        "llama_params": {},
    }
    entry.update(overrides)
    return entry


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("id", 42),
        ("path", 42),
        ("description", 42),
        ("vram_gb", "5.0"),
        ("vram_gb", True),
        ("vram_gb", float("nan")),
        ("enabled", "false"),
        ("capabilities", "text_generation"),
        ("capabilities", ["text_generation", 1]),
        ("llama_params", "defaults"),
        ("llama_params", {"ctx_size": "4096"}),
        ("load_timeout_seconds", "60"),
        ("sha256", 42),
        ("speculative", "mtp"),
    ],
)
def test_yaml_rejects_ambiguous_or_wrong_scalar_types(field, value):
    with pytest.raises(ValueError):
        _registry()._parse_entry(_entry(**{field: value}))


def test_yaml_rejects_unknown_model_key():
    with pytest.raises(ValueError, match="inconnues"):
        _registry()._parse_entry(_entry(typo_llama_param=1))


@pytest.mark.parametrize("capabilities", [[], ["text_generation", "vison"]])
def test_yaml_rejects_empty_or_unknown_capabilities(capabilities):
    with pytest.raises(ValueError, match="capabilities"):
        _registry()._parse_entry(_entry(capabilities=capabilities))


def test_yaml_accepts_admin_shaped_entry_and_round_trips():
    model = _registry()._parse_entry(_entry())
    reparsed = _registry()._parse_entry(model.to_dict())

    assert reparsed.id == model.id
    assert reparsed.path == model.path
    assert reparsed.description == model.description
    assert reparsed.vram_gb == model.vram_gb
    assert reparsed.enabled is True
    assert reparsed.capabilities == ["text_generation"]


@pytest.mark.parametrize(
    "payload",
    [
        {"enabled": "false"},
        {"vram_gb": "5.0"},
        {"capabilities": "vision"},
        {"llama_params": {"ctx_size": "4096"}},
        {"unknown": 1},
        {"capabilities": []},
        {"capabilities": ["text_generation", "vison"]},
    ],
)
def test_admin_contract_is_strict_for_the_same_fields(payload):
    body = {"id": "model-test", "path": "/models/model-test.gguf", "vram_gb": 5.0}
    body.update(payload)
    with pytest.raises(ValidationError):
        ModelEntryCreate.model_validate(body)


def test_admin_contract_carries_optional_registry_artifacts():
    body = ModelEntryCreate.model_validate(
        {
            "id": "model-test",
            "path": "/models/model-test.gguf",
            "vram_gb": 5.0,
            "capabilities": ["text_generation", "vision"],
            "mmproj_path": "/models/model-test-mmproj.gguf",
            "mmproj_sha256": "A" * 64,
            "sha256": "B" * 64,
            "load_timeout_seconds": 60,
            "speculative": {"type": "mtp", "draft_max": 8},
        }
    )

    assert body.mmproj_sha256 == "a" * 64
    assert body.sha256 == "b" * 64
    assert body.load_timeout_seconds == 60
    assert body.speculative is not None
    assert body.speculative.draft_max == 8


def test_vision_requires_projector_path_and_digest():
    with pytest.raises(ValueError, match="projecteur multimodal"):
        _registry()._parse_entry(_entry(capabilities=["text_generation", "vision"]))

    with pytest.raises(ValueError, match="projecteur multimodal"):
        _registry()._parse_entry(
            _entry(
                capabilities=["text_generation", "vision"],
                mmproj_path="/models/model-test-mmproj.gguf",
            )
        )


def test_vision_projector_digest_survives_round_trip():
    projector_digest = "A" * 64
    model = _registry()._parse_entry(
        _entry(
            capabilities=["text_generation", "vision"],
            mmproj_path="/models/model-test-mmproj.gguf",
            mmproj_sha256=projector_digest,
        )
    )

    assert model.mmproj_sha256 == "a" * 64
    serialized = model.to_dict()
    assert serialized["mmproj_path"] == "/models/model-test-mmproj.gguf"
    assert serialized["mmproj_sha256"] == "a" * 64
    reparsed = _registry()._parse_entry(serialized)
    assert reparsed.mmproj_path == model.mmproj_path
    assert reparsed.mmproj_sha256 == model.mmproj_sha256


@pytest.mark.parametrize(
    "field,value",
    [
        ("mmproj_path", 42),
        ("mmproj_path", "relative/projector.gguf"),
        ("mmproj_path", "/models/projector.bin"),
        ("mmproj_sha256", 42),
        ("mmproj_sha256", "bad"),
    ],
)
def test_vision_projector_fields_are_strict(field, value):
    entry = _entry(
        capabilities=["text_generation", "vision"],
        mmproj_path="/models/model-test-mmproj.gguf",
        mmproj_sha256="a" * 64,
    )
    entry[field] = value
    with pytest.raises(ValueError):
        _registry()._parse_entry(entry)


def test_projector_digest_without_projector_path_is_rejected():
    with pytest.raises(ValueError, match="mmproj_sha256"):
        _registry()._parse_entry(_entry(mmproj_sha256="a" * 64))


# ── pin_to_node : nœud imposé en cluster (ignoré en local) ──────────────────

@pytest.mark.parametrize("value", ["dgx-spark-a", "n1", "node.b_2"])
def test_pin_to_node_accepted_round_trips_and_agrees_with_admin_schema(value):
    model = _registry()._parse_entry(_entry(pin_to_node=value))
    assert model.pin_to_node == value
    assert model.to_dict()["pin_to_node"] == value
    assert _registry()._parse_entry(model.to_dict()).pin_to_node == value
    assert ModelEntryUpdate.model_validate({"pin_to_node": value}).pin_to_node == value
    assert ModelEntryCreate.model_validate(
        {"id": "model-test", "path": "/models/m.gguf", "vram_gb": 5.0, "pin_to_node": value}
    ).pin_to_node == value


def test_pin_to_node_absent_is_not_emitted():
    model = _registry()._parse_entry(_entry())
    assert model.pin_to_node is None
    assert "pin_to_node" not in model.to_dict()


@pytest.mark.parametrize("value", ["", "Node-A", "-a", "a b", "a/b", "x" * 64, 42, True])
def test_pin_to_node_refused_by_registry_and_admin_schema(value):
    with pytest.raises(ValueError, match="pin_to_node"):
        _registry()._parse_entry(_entry(pin_to_node=value))
    with pytest.raises(ValidationError):
        ModelEntryUpdate.model_validate({"pin_to_node": value})
    with pytest.raises(ValidationError):
        ModelEntryCreate.model_validate(
            {"id": "model-test", "path": "/models/m.gguf", "vram_gb": 5.0, "pin_to_node": value}
        )


# ── idle_timeout_seconds : réglage par modèle (None = global, 0 = jamais) ─────

@pytest.mark.parametrize("value", [0, 1, 300, 86_400])
def test_idle_timeout_accepted_round_trips_and_agrees_with_admin_schema(value):
    model = _registry()._parse_entry(_entry(idle_timeout_seconds=value))
    assert model.idle_timeout_seconds == value
    # 0 est écrit tel quel : ce n'est pas « absent ».
    assert model.to_dict()["idle_timeout_seconds"] == value
    assert _registry()._parse_entry(model.to_dict()).idle_timeout_seconds == value
    assert ModelEntryUpdate.model_validate({"idle_timeout_seconds": value}).idle_timeout_seconds == value
    assert ModelEntryCreate.model_validate(
        {"id": "model-test", "path": "/models/m.gguf", "vram_gb": 5.0, "idle_timeout_seconds": value}
    ).idle_timeout_seconds == value


def test_idle_timeout_absent_means_global_and_is_not_emitted():
    model = _registry()._parse_entry(_entry())
    assert model.idle_timeout_seconds is None
    assert "idle_timeout_seconds" not in model.to_dict()


@pytest.mark.parametrize("value", [-1, 86_401, 1.5, "300", True])
def test_idle_timeout_refused_by_registry_and_admin_schema(value):
    with pytest.raises(ValueError, match="idle_timeout_seconds"):
        _registry()._parse_entry(_entry(idle_timeout_seconds=value))
    with pytest.raises(ValidationError):
        ModelEntryUpdate.model_validate({"idle_timeout_seconds": value})
    with pytest.raises(ValidationError):
        ModelEntryCreate.model_validate(
            {"id": "model-test", "path": "/models/m.gguf", "vram_gb": 5.0, "idle_timeout_seconds": value}
        )
