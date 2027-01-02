"""Recherche de drafts : sur disque et sur Hugging Face, compatibilité prouvée."""
from __future__ import annotations

import asyncio
import glob
import os
from dataclasses import dataclass
from pathlib import Path

import pytest

from advisor import compat, drafts
from bootstrap import gguf_meta
from tests.gguf_factory import Spec, tensor, vocab

_MIB = 1024 * 1024


def _target(tmp_path: Path, **kwargs) -> tuple[Path, object]:
    spec = Spec(name="Qwen3 32B", basename="Qwen3", size_label="32B", tokens=vocab(400),
                pad_to=64 * _MIB, **kwargs)
    path = spec.write(tmp_path, "target.gguf")
    return path, spec.header(tmp_path, "target.gguf")


def test_drafts_locaux_compatibles_classes_par_taille(tmp_path: Path) -> None:
    target_path, target = _target(tmp_path)
    good = Spec(name="Qwen3 0.6B", tokens=vocab(400), pad_to=4 * _MIB).write(tmp_path / "m", "qwen3-0.6b.gguf")
    bigger = Spec(name="Qwen3 4B", tokens=vocab(400), pad_to=20 * _MIB).write(tmp_path / "m", "qwen3-4b.gguf")
    other = Spec(name="Llama", tokens=vocab(400, prefix="x"), pad_to=2 * _MIB).write(tmp_path / "m", "llama.gguf")
    mmproj = Spec(tokens=vocab(400), pad_to=1 * _MIB).write(tmp_path / "m", "mmproj-qwen3.gguf")

    found = drafts.local_candidates(target, target_path, [target_path, good, bigger, other, mmproj])

    labels = [c.label for c in found]
    assert labels == ["qwen3-0.6b.gguf", "qwen3-4b.gguf"], "incompatible, cible et mmproj exclus"
    assert found[0].useful
    assert not found[1].useful, "un draft de 31 % de la cible ne rapporte presque rien"
    assert found[0].compat.status == "compatible"


def test_cache_d_en_tete_relu_si_le_fichier_change(tmp_path: Path) -> None:
    path = Spec(name="A").write(tmp_path, "a.gguf")
    first = drafts.cached_header(path)
    assert first is not None and first.model_name == "A"
    assert drafts.cached_header(path) is first
    Spec(name="B", pad_to=2 * _MIB).write(tmp_path, "a.gguf")
    second = drafts.cached_header(path)
    assert second is not None and second.model_name == "B"


def test_shards_suivants_ignores(tmp_path: Path) -> None:
    target_path, target = _target(tmp_path)
    first = Spec(tokens=vocab(400), pad_to=2 * _MIB).write(tmp_path, "d-00001-of-00002.gguf")
    second = Spec(tokens=vocab(400), pad_to=2 * _MIB).write(tmp_path, "d-00002-of-00002.gguf")
    found = drafts.local_candidates(target, target_path, [first, second])
    assert [c.label for c in found] == ["d-00001-of-00002.gguf"]


def test_familles_et_options_avancees(tmp_path: Path) -> None:
    _, qwen = _target(tmp_path)
    assert [f.key for f in drafts.families_for(qwen)] == ["qwen3"]
    advanced = drafts.advanced_options(qwen)
    assert [o.repo_id for o in advanced] == ["AngelSlim/Qwen3-32B_eagle3"]
    command = advanced[0].to_dict("Qwen/Qwen3-32B")["convert_command"]
    assert "--target-model-dir Qwen/Qwen3-32B" in command

    coder = Spec(arch="qwen2", name="Qwen2.5 Coder 32B", basename="Qwen2.5-Coder").header(tmp_path, "c.gguf")
    assert [f.key for f in drafts.families_for(coder)][0] == "qwen2.5-coder"

    tekken = Spec(arch="llama", tokenizer_pre="tekken").header(tmp_path, "m.gguf")
    assert [f.key for f in drafts.families_for(tekken)] == ["mistral-tekken"]


@dataclass
class _Variant:
    label: str
    total_bytes: int


@dataclass
class _Source:
    repo_id: str
    revision: str
    variants: tuple
    license_name: str | None = "apache-2.0"
    license_raw: str | None = None


@dataclass
class _Resolution:
    source: _Source


def test_quantisation_du_draft() -> None:
    small = [_Variant("Q4_K_M", 400 * _MIB), _Variant("Q8_0", 700 * _MIB)]
    assert drafts.pick_draft_variant(small).label == "Q8_0"
    big = [_Variant("Q4_K_M", 2500 * _MIB), _Variant("Q8_0", 4000 * _MIB)]
    assert drafts.pick_draft_variant(big).label == "Q4_K_M"


def test_candidats_hub_verifies_avant_telechargement(tmp_path: Path) -> None:
    _, target = _target(tmp_path)
    same = Spec(name="Qwen3 0.6B", tokens=vocab(400)).header(tmp_path, "s.gguf")
    other = Spec(name="Autre", tokens=vocab(400, prefix="z")).header(tmp_path, "o.gguf")
    headers = {"Qwen/Qwen3-0.6B-GGUF": same, "Qwen/Qwen3-1.7B-GGUF": other}

    async def resolve(reference: str):
        repo = reference + "-GGUF"
        return _Resolution(_Source(repo, "a" * 40, (_Variant("Q8_0", 3 * _MIB),)))

    async def probe(source, variant):
        return headers[source.repo_id]

    found, problems = asyncio.run(drafts.hub_candidates(target, resolve=resolve, probe=probe))
    assert problems == []
    assert [c.repo_id for c in found] == ["Qwen/Qwen3-0.6B-GGUF", "Qwen/Qwen3-1.7B-GGUF"]
    assert found[0].compat.status == "compatible" and found[0].useful
    assert found[0].reference == "Qwen/Qwen3-0.6B-GGUF:Q8_0"
    assert found[1].compat.status == "incompatible"


def test_echecs_hub_rendus_lisibles(tmp_path: Path) -> None:
    _, target = _target(tmp_path)

    async def resolve(reference: str):
        raise RuntimeError("introuvable")

    async def probe(source, variant):  # pragma: no cover — jamais atteint
        raise AssertionError

    found, problems = asyncio.run(
        drafts.hub_candidates(target, resolve=resolve, probe=probe, extra_references=("org/x",))
    )
    assert found == []
    assert problems[0] == "org/x : introuvable"
    assert len(problems) == 3


@pytest.mark.parametrize("arch", ["deepseek2", "minimax-m2"])
def test_architecture_sans_famille_connue(tmp_path: Path, arch: str) -> None:
    header = Spec(arch=arch).header(tmp_path)

    async def never(*_):  # pragma: no cover
        raise AssertionError

    found, problems = asyncio.run(drafts.hub_candidates(header, resolve=never, probe=never))
    assert found == [] and "indiquez un dépôt" in problems[0]


def test_spec_type_candidats_locaux(tmp_path: Path) -> None:
    target_spec = Spec(
        arch="nemochonk", name="NemoChonk 95B", blocks=40, embd=3072,
        tokens=vocab(400), pad_to=64 * _MIB,
    )
    target_path = target_spec.write(tmp_path, "nemochonk.gguf")
    target = target_spec.header(tmp_path, "nemochonk.gguf")

    mtp_named = Spec(
        arch="nemochonk", name="NemoChonk MTP", blocks=41, embd=3072,
        tokens=vocab(400), tensors=[tensor("blk.40.attn_k.weight", [3072, 256])],
        pad_to=4 * _MIB,
    ).write(tmp_path / "m", "unsloth-nemochonk-nano-95b-a7b-preview-gguf-mtp-Q8_0.gguf")
    mtp_dir = Spec(
        arch="nemochonk", name="Head Q4", blocks=1, embd=3072,
        tokens=vocab(400), pad_to=3 * _MIB,
    ).write(tmp_path / "m" / "MTP", "Q4_K.gguf")
    mtp_renamed = Spec(
        arch="nemochonk", name="Companion", blocks=41, embd=3072,
        tokens=vocab(400), tensors=[tensor("blk.40.attn_k.weight", [3072, 256])],
        pad_to=3 * _MIB,
    ).write(tmp_path / "m", "companion-head.gguf")
    eagle = Spec(
        arch="eagle3", name="EAGLE3 Head", blocks=1, embd=3072,
        tokens=vocab(400), pad_to=2 * _MIB,
    ).write(tmp_path / "m", "head-e3.gguf")
    dflash = Spec(
        arch="dflash", name="DFlash Head", blocks=1, embd=3072,
        tokens=vocab(400), pad_to=2 * _MIB,
    ).write(tmp_path / "m", "head-df.gguf")
    dflash2 = Spec(
        arch="qwen3", name="DFlash2 Head", blocks=1, embd=3072,
        tokens=vocab(400), pad_to=2 * _MIB,
    ).write(tmp_path / "m", "model-dflash2-BF16.gguf")
    # Contrôle positif : un petit modèle autonome (même doté de sa propre tête MTP)
    # reste un draft standard (`draft-simple`), jamais classé comme compagnon MTP.
    standalone = Spec(
        arch="nemochonk", name="Small 2B", blocks=24, embd=1536, nextn=1,
        tokens=vocab(400), pad_to=4 * _MIB,
    ).write(tmp_path / "m", "nemochonk-2b-Q8_0.gguf")

    found = drafts.local_candidates(
        target, target_path,
        [mtp_named, mtp_dir, mtp_renamed, eagle, dflash, dflash2, standalone],
    )
    by_label = {c.label: c.spec_type for c in found}
    assert by_label["unsloth-nemochonk-nano-95b-a7b-preview-gguf-mtp-Q8_0.gguf"] == "mtp"
    assert by_label["Q4_K.gguf"] == "mtp"
    assert by_label["companion-head.gguf"] == "mtp"
    assert by_label["head-e3.gguf"] == "eagle3"
    assert by_label["head-df.gguf"] == "dflash"
    assert by_label["model-dflash2-BF16.gguf"] == "dflash2"
    assert by_label["nemochonk-2b-Q8_0.gguf"] == "draft"
    assert found[0].to_dict()["spec_type"] == found[0].spec_type


# ── Compatibilité draft/cible (`common_speculative_are_compatible`) ──────────

def _tok(tmp_path: Path, filename: str, **kwargs) -> gguf_meta.TokenizerFacts:
    tok = Spec(**kwargs).header(tmp_path, f"{filename}.gguf").tokenizer
    assert tok is not None
    return tok


def test_meme_tokenizer_compatible_verifie(tmp_path: Path) -> None:
    target = _tok(tmp_path, "t", name="Big 32B", tokens=vocab(400))
    draft = _tok(tmp_path, "d", name="Small 0.6B", tokens=vocab(400))
    verdict = compat.check(target, draft)
    assert verdict.status == "compatible"
    assert verdict.confidence == "verified"
    assert verdict.usable


def test_ecart_de_taille_tolere_jusqua_128(tmp_path: Path) -> None:
    # Qwen2.5 : 151936 contre 152064 tokens, padding en fin de vocabulaire.
    target = _tok(tmp_path, "t", tokens=vocab(528))
    draft = _tok(tmp_path, "d", tokens=vocab(400))
    verdict = compat.check(target, draft)
    assert verdict.status == "compatible"
    assert any("tailles voisines" in r for r in verdict.reasons)

    too_small = _tok(tmp_path, "d2", tokens=vocab(399))
    refused = compat.check(target, too_small)
    assert refused.status == "incompatible"
    assert "129" in refused.reasons[0]


def test_texte_different_incompatible(tmp_path: Path) -> None:
    target = _tok(tmp_path, "t", tokens=vocab(300))
    draft = _tok(tmp_path, "d", tokens=vocab(300, changed={150: "x"}))
    assert compat.check(target, draft).status == "incompatible"


def test_les_cinq_premiers_tokens_ne_comptent_pas(tmp_path: Path) -> None:
    target = _tok(tmp_path, "t", tokens=vocab(300))
    draft = _tok(tmp_path, "d", tokens=vocab(300, changed={0: "<s>", 4: "</s>"}))
    assert compat.check(target, draft).status == "compatible"


def test_type_de_vocabulaire_different_incompatible(tmp_path: Path) -> None:
    target = _tok(tmp_path, "t", tokenizer_model="gpt2")
    draft = _tok(tmp_path, "d", tokenizer_model="llama")
    verdict = compat.check(target, draft)
    assert verdict.status == "incompatible"
    assert "types de vocabulaire" in verdict.reasons[0]


def test_bos_ajoute_mais_different_incompatible(tmp_path: Path) -> None:
    target = _tok(tmp_path, "t", tokenizer_model="llama", tokenizer_pre="default", bos=1)
    draft = _tok(tmp_path, "d", tokenizer_model="llama", tokenizer_pre="default", bos=7)
    verdict = compat.check(target, draft)
    assert verdict.status == "incompatible"
    assert "BOS" in verdict.reasons[0]


def test_bos_non_ajoute_identifiant_libre(tmp_path: Path) -> None:
    target = _tok(tmp_path, "t", add_bos=False, bos=1)
    draft = _tok(tmp_path, "d", add_bos=False, bos=9)
    verdict = compat.check(target, draft)
    assert verdict.status == "compatible"


def test_defaut_bpe_indeterminable_confiance_partielle(tmp_path: Path) -> None:
    target = _tok(tmp_path, "t", tokenizer_pre="qwen2")
    draft = _tok(tmp_path, "d", tokenizer_pre="qwen35")
    verdict = compat.check(target, draft)
    assert verdict.status == "compatible"
    assert verdict.confidence == "partial"


def test_en_tete_sans_vocabulaire_inconnu() -> None:
    assert compat.check(None, None).status == "unknown"


_VOCABS = os.path.expanduser("~/Documents/llama.cpp-olala/models")


@pytest.mark.skipif(not glob.glob(f"{_VOCABS}/ggml-vocab-*.gguf"), reason="vocabulaires llama.cpp absents")
def test_vrais_vocabulaires_llama_cpp() -> None:
    """Recette locale opt-in : vrais GGUF de vocabulaire du dépôt llama.cpp."""
    def tok(name: str) -> gguf_meta.TokenizerFacts:
        facts = gguf_meta.inspect_gguf(f"{_VOCABS}/ggml-vocab-{name}.gguf").tokenizer
        assert facts is not None
        return facts

    assert compat.check(tok("gpt-neox"), tok("mpt")).usable
    assert compat.check(tok("qwen2"), tok("llama-bpe")).status == "incompatible"
    # Phi-3 reprend le tokenizer de Llama 2 plus 64 tokens : llama.cpp l'accepte.
    assert compat.check(tok("llama-spm"), tok("phi-3")).usable
