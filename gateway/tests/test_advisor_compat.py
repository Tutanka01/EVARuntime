"""Compatibilité draft/cible : la règle exacte de `common_speculative_are_compatible`."""
from __future__ import annotations

import glob
import os
from pathlib import Path

import pytest

from advisor import compat
from bootstrap import gguf_meta
from tests.gguf_factory import Spec, vocab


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
