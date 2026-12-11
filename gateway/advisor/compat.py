"""
Un GGUF peut-il servir de draft à un autre ? Réponse calculée comme llama.cpp.

`common_speculative_are_compatible` (`common/speculative.cpp`, runtime épinglé)
refuse un draft dès que l'un de ces contrôles échoue, et llama-server n'a alors
aucun mode de repli : le speculative decoding ne démarre pas.

1. même type de vocabulaire (SPM, BPE, WPM, UGM…) ;
2. même `add_bos`, et même identifiant BOS s'il est ajouté ; idem pour EOS ;
3. tailles de vocabulaire distantes de 128 tokens au plus ;
4. texte identique pour chaque token d'indice 5 à la plus petite des tailles.

Les points 3 et 4 se décident sur les empreintes de `gguf_meta.TokenizerFacts`.
Le point 2 dépend, quand le fichier ne déclare pas `add_bos_token`, d'un défaut
fixé par llama.cpp selon le type de vocabulaire ET le pré-tokenizer : quand ce
défaut ne peut pas être établi, le verdict reste « compatible » mais sa
confiance passe à « partielle », et la raison est donnée.

Ne s'applique qu'à `draft-simple` : EAGLE-3 et DFlash sont convertis contre leur
cible (`--target-model-dir`) et n'empruntent pas ce contrôle.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from bootstrap.gguf_meta import (
    SPEC_VOCAB_MAX_SIZE_DIFFERENCE,
    SPEC_VOCAB_CHECK_START_TOKEN_ID,
    TokenizerFacts,
)

# `tokenizer.ggml.model` → type de vocabulaire (`src/llama-vocab.cpp`).
_VOCAB_TYPES = {
    "no_vocab": "none",
    "none": "none",
    "llama": "spm",
    "bert": "wpm",
    "gpt2": "bpe",
    "hybriddna": "bpe",
    "whitespace": "bpe",
    "gemma4": "bpe",
    "t5": "ugm",
    "rwkv": "rwkv",
    "plamo2": "plamo2",
    "plamo3": "plamo3",
}

# Défauts BOS/EOS quand le fichier ne les déclare pas, pour les types dont le
# défaut ne dépend pas du pré-tokenizer. BPE en dépend : absent de la table.
_TYPE_DEFAULTS = {
    "spm": (True, False),
    "wpm": (True, False),
    "ugm": (False, True),
    "rwkv": (False, False),
}

Status = Literal["compatible", "incompatible", "unknown"]
Confidence = Literal["verified", "partial", "none"]


@dataclass(frozen=True)
class DraftCompat:
    status: Status
    confidence: Confidence
    reasons: tuple[str, ...] = ()

    @property
    def usable(self) -> bool:
        return self.status == "compatible"

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "confidence": self.confidence,
            "reasons": list(self.reasons),
        }


def vocab_type(tok: TokenizerFacts) -> str | None:
    if tok.model is None:
        return None
    return _VOCAB_TYPES.get(tok.model, tok.model)


def _effective_flags(tok: TokenizerFacts) -> tuple[bool | None, bool | None]:
    defaults = _TYPE_DEFAULTS.get(vocab_type(tok) or "", (None, None))
    add_bos = tok.add_bos if tok.add_bos is not None else defaults[0]
    add_eos = tok.add_eos if tok.add_eos is not None else defaults[1]
    return add_bos, add_eos


def check(target: TokenizerFacts | None, draft: TokenizerFacts | None) -> DraftCompat:
    """Verdict de compatibilité d'un draft `draft-simple` pour `target`."""
    if target is None or draft is None:
        return DraftCompat("unknown", "none", ("vocabulaire absent de l'un des en-têtes GGUF",))
    if not target.n_tokens or not draft.n_tokens or not target.prefix_digests or not draft.prefix_digests:
        return DraftCompat("unknown", "none", ("vocabulaire illisible dans l'un des en-têtes GGUF",))

    t_type, d_type = vocab_type(target), vocab_type(draft)
    if t_type != d_type:
        return DraftCompat("incompatible", "verified", (
            f"types de vocabulaire différents ({t_type or '?'} contre {d_type or '?'}) : "
            "llama.cpp refuse le draft",
        ))

    diff = abs(target.n_tokens - draft.n_tokens)
    if diff > SPEC_VOCAB_MAX_SIZE_DIFFERENCE:
        return DraftCompat("incompatible", "verified", (
            f"vocabulaires de {target.n_tokens} et {draft.n_tokens} tokens : écart de {diff}, "
            f"llama.cpp en tolère {SPEC_VOCAB_MAX_SIZE_DIFFERENCE}",
        ))

    common = min(target.n_tokens, draft.n_tokens)
    if common > SPEC_VOCAB_CHECK_START_TOKEN_ID:
        t_digest = target.prefix_digests.get(common)
        d_digest = draft.prefix_digests.get(common)
        if t_digest is None or d_digest is None:
            return DraftCompat("unknown", "none", ("empreinte du vocabulaire incomplète",))
        if t_digest != d_digest:
            return DraftCompat("incompatible", "verified", (
                "le texte des tokens diffère : ce n'est pas le même tokenizer",
            ))

    reasons: list[str] = []
    confidence: Confidence = "verified"
    t_flags, d_flags = _effective_flags(target), _effective_flags(draft)
    raw_t = (target.add_bos, target.add_eos)
    raw_d = (draft.add_bos, draft.add_eos)
    ids = ((target.bos_id, draft.bos_id), (target.eos_id, draft.eos_id))
    for index, label in enumerate(("BOS", "EOS")):
        t_add, d_add = t_flags[index], d_flags[index]
        t_id, d_id = ids[index]
        ids_differ = t_id is not None and d_id is not None and t_id != d_id
        if t_add is not None and d_add is not None:
            if t_add != d_add:
                return DraftCompat("incompatible", "verified", (
                    f"l'un ajoute le token {label}, l'autre non : llama.cpp refuse le draft",
                ))
            if t_add and ids_differ:
                return DraftCompat("incompatible", "verified", (
                    f"token {label} différent ({t_id} contre {d_id}) : llama.cpp refuse le draft",
                ))
            continue
        # Défaut BPE non déclaré : il dépend du pré-tokenizer.
        same_default = target.pre == draft.pre and raw_t[index] == raw_d[index]
        if same_default and not ids_differ:
            continue
        confidence = "partial"
        if same_default:
            reasons.append(
                f"identifiants {label} différents ({t_id} contre {d_id}) : bloquant seulement "
                f"si le pré-tokenizer ajoute le {label}, ce que llama.cpp tranchera au chargement"
            )
        else:
            reasons.append(
                f"ajout du {label} non déclaré et pré-tokenizers différents : "
                "confirmé seulement au chargement"
            )

    if diff:
        reasons.append(f"vocabulaires de tailles voisines ({target.n_tokens} / {draft.n_tokens}), toléré")
    return DraftCompat("compatible", confidence, tuple(reasons))
