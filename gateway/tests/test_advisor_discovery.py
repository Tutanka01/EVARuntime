"""
Découverte de drafts sur Hugging Face hors de la table (ADV-004).

Aucun réseau : `FakeHub` (tests du module `bootstrap.hub`) répond à la place de
l'API publique et sert les fichiers. Ce qui est tenu ici : pistes lues dans
l'en-tête, recherches bornées et validées, jamais une conversion tierce
retenue d'office, vocabulaire vérifié comme pour la table, et provenance.
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass
from pathlib import Path

import pytest

from advisor import discovery, drafts
from bootstrap import catalog as catalog_mod
from bootstrap import hub
from tests.gguf_factory import Spec, vocab
from tests.test_bootstrap_hub import FakeHub, repo, sibling

_MIB = 1024 * 1024


def _target(tmp_path: Path, **kwargs):
    fields = dict(
        arch="foo", name="Foo 2 7B Instruct", basename="Foo-2", size_label="7B",
        organization="Acme", base_model_url="https://huggingface.co/Acme/Foo-2-7B",
        tokens=vocab(400), pad_to=64 * _MIB,
    )
    fields.update(kwargs)
    return Spec(**fields).header(tmp_path, "target.gguf")


# ── Pistes lues dans l'en-tête ────────────────────────────────────────────────

def test_pistes_de_l_en_tete(tmp_path: Path) -> None:
    header = _target(tmp_path)
    assert header.organization == "Acme" and header.base_model_repo == "Acme/Foo-2-7B"
    leads = discovery.leads(header)
    assert leads.publishers == ("Acme",)
    assert leads.stems == ("Foo-2",)
    assert leads.target_params_b == 7.0
    assert leads.searches() == [("Acme", "Foo-2"), ("ggml-org", "Foo-2")]


@pytest.mark.parametrize("url", [
    "http://huggingface.co/Acme/Foo-2-7B",
    "https://evil.example/Acme/Foo-2-7B",
    "https://huggingface.co/Acme/../etc",
    "https://huggingface.co/Acme/Foo 2",
])
def test_url_de_base_douteuse_ignoree(tmp_path: Path, url: str) -> None:
    header = _target(tmp_path, base_model_url=url, organization="Acme Corp")
    assert header.base_model_repo is None
    leads = discovery.leads(header)
    assert leads.publishers == (), "organisation avec espace : pas un éditeur du Hub"
    assert leads.searches() == [("ggml-org", "Foo-2")], "seul le convertisseur retenu reste interrogé"


@pytest.mark.parametrize(("name", "params"), [
    ("Qwen3-0.6B", 0.6), ("gemma-3-270m-it", 0.27), ("gemma-4-E2B-it", 2.0),
    ("Mixtral-8x7B-Instruct", 56.0), ("Qwen3-30B-A3B", 30.0), ("Phi-mini", None), (None, None),
])
def test_taille_lue_dans_le_nom(name, params) -> None:
    got = discovery.params_in_name(name)
    assert got == pytest.approx(params) if params is not None else got is None


def test_url_de_recherche_encodee_et_validee() -> None:
    url = discovery.search_url("Acme", "Foo-2")
    assert url.startswith("https://huggingface.co/api/models?author=Acme&search=Foo-2&")
    for author, stem in (("Acme&x=1", "Foo"), ("Acme", "a"), ("../x", "Foo-2"), ("Acme", "Foo 2")):
        with pytest.raises(ValueError):
            discovery.search_url(author, stem)


def test_reponse_de_recherche_validee_champ_par_champ() -> None:
    document = [
        "pas un objet",
        {"id": 42},
        {"id": "Acme/../x-1B"},
        {"id": "Other/Foo-2-1B", "tags": []},                          # autre éditeur
        {"id": "Acme/Foo-2-1B-GGUF", "tags": ["gguf"]},                # conversion : à `hub.resolve` de choisir
        {"id": "Acme/Foo-2-1B-FP8", "tags": []},
        {"id": "Acme/Foo-2-Embedding-1B", "tags": []},
        {"id": "Acme/Foo-2-1B-Reward", "pipeline_tag": "text-classification"},
        {"id": "Acme/Foo-2-mini", "tags": []},                         # taille inconnue
        {"id": "Acme/Foo-2-1B-Instruct", "private": True},
        {"id": "Acme/Foo-2-1B-Instruct", "tags": "gguf", "pipeline_tag": "text-generation"},
    ]
    found = discovery.parse_search(document, "Acme")
    assert [(f.repo_id, f.params_b) for f in found] == [("Acme/Foo-2-1B-Instruct", 1.0)]
    assert discovery.parse_search({"error": "x"}, "Acme") == []

    trusted = [
        {"id": "ggml-org/Foo-2-1B-Instruct-GGUF", "tags": ["gguf"]},
        {"id": "ggml-org/Foo-2-1B-Instruct", "tags": []},              # pas une conversion
        {"id": "ggml-org/Foo-2-3B-GGUF", "tags": ["gguf"], "gated": "manual"},
    ]
    assert [f.repo_id for f in discovery.parse_search(trusted, "ggml-org")] == ["ggml-org/Foo-2-1B-Instruct-GGUF"]


def test_source_tierce_jamais_acceptee() -> None:
    ok = discovery.Discovery.trusted_source
    assert ok("Acme/Foo-2-1B", "Acme/Foo-2-1B-GGUF")
    assert ok("Acme/Foo-2-1B", "ggml-org/Foo-2-1B-GGUF")
    assert not ok("Acme/Foo-2-1B", "bartowski/Foo-2-1B-GGUF")


def test_decouverte_bornee_dedoublonnee_et_classee(tmp_path: Path) -> None:
    target = _target(tmp_path)
    calls: list[tuple[str, str]] = []

    async def search(author: str, stem: str):
        calls.append((author, stem))
        if author == "ggml-org":
            return [{"id": "ggml-org/Foo-2-0.5B-Instruct-GGUF", "tags": ["gguf"]}]
        return [{"id": f"Acme/Foo-2-{size}B-Instruct", "tags": []} for size in ("0.5", "1", "1.5", "3", "4", "14")] + [
            {"id": "Acme/Foo-2-0.5B-Base", "tags": []},
        ]

    found = asyncio.run(discovery.discover(target, search=search, exclude=["Acme/Foo-2-1B-Instruct"], limit=3))
    assert calls == [("Acme", "Foo-2"), ("ggml-org", "Foo-2")]
    assert len(found.searched) <= discovery.MAX_SEARCHES
    # 4B et 14B dépassent la moitié de 7B ; 1B est déjà prévu ; Base et la conversion
    # ggml-org du 0.5B ne doublent pas l'instruct de l'éditeur.
    assert found.references == ("Acme/Foo-2-0.5B-Instruct", "Acme/Foo-2-1.5B-Instruct", "Acme/Foo-2-3B-Instruct")


def test_recherche_en_echec_rendue_lisible(tmp_path: Path) -> None:
    target = _target(tmp_path)

    async def search(author: str, stem: str):
        raise hub.HubUnavailable("Hugging Face injoignable")

    found = asyncio.run(discovery.discover(target, search=search))
    assert found.references == ()
    assert found.problems[0] == "recherche Acme · Foo-2 : Hugging Face injoignable"


# ── Chemin complet, Hub simulé ────────────────────────────────────────────────

def _gguf(name: str, tokens: list[str]) -> dict:
    return sibling(name, Spec(arch="foo", tokens=tokens, pad_to=256 * 1024).payload())


def test_decouverte_verifiee_de_bout_en_bout(tmp_path: Path) -> None:
    target = _target(tmp_path)
    fake = FakeHub(
        repo("Acme/Foo-2-0.5B-Instruct"),
        repo("Acme/Foo-2-0.5B-Instruct-GGUF", [_gguf("Foo-2-0.5B-Instruct-Q8_0.gguf", vocab(400))],
             base="Acme/Foo-2-0.5B-Instruct"),
        repo("Acme/Foo-2-1.5B-Instruct"),
        repo("Acme/Foo-2-1.5B-Instruct-GGUF", [_gguf("Foo-2-1.5B-Instruct-Q8_0.gguf", vocab(400, prefix="z"))],
             base="Acme/Foo-2-1.5B-Instruct"),
        # Seule une conversion tierce existe : jamais retenue d'office.
        repo("Acme/Foo-2-1B-Instruct"),
        repo("bartowski/Foo-2-1B-Instruct-GGUF", [_gguf("Foo-2-1B-Instruct-Q8_0.gguf", vocab(400))],
             base="Acme/Foo-2-1B-Instruct"),
        search=[
            {"id": "Acme/Foo-2-0.5B-Instruct", "tags": ["safetensors"], "pipeline_tag": "text-generation"},
            {"id": "Acme/Foo-2-1B-Instruct", "tags": ["safetensors"]},
            {"id": "Acme/Foo-2-1.5B-Instruct", "tags": ["safetensors"]},
            {"id": "bartowski/Foo-2-1B-Instruct-GGUF", "tags": ["gguf"]},
            {"id": "Acme/Foo-2-7B-Instruct", "tags": ["safetensors"]},
        ],
    )
    catalog = catalog_mod.load_catalog()

    async def resolve(reference: str):
        return await hub.resolve(hub.parse_reference(reference), catalog, transport=fake)

    async def probe(source, variant):
        return await hub.probe_header(source, variant, transport=fake)

    async def discover(planned, room):
        async def search(author, stem):
            return await discovery.hub_search(author, stem, transport=fake)
        return await discovery.discover(target, search=search, exclude=planned, limit=room)

    result = asyncio.run(drafts.search_hub(target, resolve=resolve, probe=probe, discover=discover))

    by_repo = {c.repo_id: c for c in result.candidates}
    assert set(by_repo) == {"Acme/Foo-2-0.5B-Instruct-GGUF", "Acme/Foo-2-1.5B-Instruct-GGUF"}
    best = result.candidates[0]
    assert best.repo_id == "Acme/Foo-2-0.5B-Instruct-GGUF" and best.useful
    assert best.provenance == "discovered" and best.to_dict()["provenance"] == "discovered"
    assert by_repo["Acme/Foo-2-1.5B-Instruct-GGUF"].compat.status == "incompatible"
    assert not any(c.repo_id.startswith("bartowski/") for c in result.candidates)
    assert any(p.startswith("Acme/Foo-2-1B-Instruct : ") and "bartowski" in p for p in result.problems), \
        "la conversion tierce est citée, pas choisie"
    assert result.searched == ["Acme · Foo-2", "ggml-org · Foo-2"]
    assert result.explanation is None
    # Aucun jeton, un seul hôte, et le 7B (taille de la cible) n'a jamais été résolu.
    assert all(url.startswith("https://huggingface.co/") for url in fake.urls())
    assert all("Authorization" not in headers for _, headers in fake.requests)
    assert not any("Foo-2-7B-Instruct" in url for url in fake.urls())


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


def test_verifications_bornees(tmp_path: Path) -> None:
    target = _target(tmp_path, arch="qwen3", basename="Qwen3", organization="Qwen",
                     base_model_url="https://huggingface.co/Qwen/Qwen3-32B", size_label="32B")
    probes: list[str] = []
    same = Spec(tokens=vocab(400)).header(tmp_path, "same.gguf")

    async def search(author, stem):
        return [{"id": f"Qwen/Qwen3-0.{i}B-Instruct", "tags": []} for i in range(1, 10)]

    async def discover(planned, room):
        return await discovery.discover(target, search=search, exclude=planned, limit=room)

    async def resolve(reference: str):
        return _Resolution(_Source(reference + "-GGUF", "a" * 40, (_Variant("Q8_0", 3 * _MIB),)))

    async def probe(source, variant):
        probes.append(source.repo_id)
        return same

    result = asyncio.run(drafts.search_hub(target, resolve=resolve, probe=probe, discover=discover,
                                           extra_references=("org/mine",)))
    assert len(probes) <= drafts.MAX_HUB_REFERENCES
    provenance = [c.provenance for c in result.candidates]
    assert provenance.count("operator") == 1 and provenance.count("curated") == 2
    assert provenance.count("discovered") == drafts.MAX_HUB_REFERENCES - 3


def test_decouverte_trop_grosse_non_lue(tmp_path: Path) -> None:
    target = _target(tmp_path)

    async def discover(planned, room):
        return discovery.Discovery(("Acme/Foo-2-3B-Instruct",), ("Acme · Foo-2",), ())

    async def resolve(reference: str):
        return _Resolution(_Source("Acme/Foo-2-3B-Instruct-GGUF", "a" * 40, (_Variant("Q8_0", 40 * _MIB),)))

    async def probe(source, variant):  # pragma: no cover — jamais atteint
        raise AssertionError("un candidat trop gros n'est pas lu à distance")

    result = asyncio.run(drafts.search_hub(target, resolve=resolve, probe=probe, discover=discover))
    assert result.candidates == []
    assert "trop gros pour servir de draft" in result.problems[0]
    assert result.explanation.startswith("aucun candidat n'a pu être vérifié")


def test_rien_a_chercher_dit_pourquoi(tmp_path: Path) -> None:
    header = Spec(arch="deepseek2", basename=None, size_label=None).header(tmp_path)

    async def search(author, stem):  # pragma: no cover — aucune piste
        raise AssertionError

    async def discover(planned, room):
        return await discovery.discover(header, search=search, exclude=planned, limit=room)

    async def never(*_):  # pragma: no cover
        raise AssertionError

    result = asyncio.run(drafts.search_hub(header, resolve=never, probe=never, discover=discover))
    assert result.candidates == [] and result.problems == [drafts.NO_LEAD]
    assert result.explanation == drafts.NO_LEAD


def test_explication_quand_aucun_candidat_utile(tmp_path: Path) -> None:
    target = _target(tmp_path)
    other = Spec(tokens=vocab(400, prefix="z")).header(tmp_path, "o.gguf")

    async def discover(planned, room):
        return discovery.Discovery(("Acme/Foo-2-0.5B",), (), ())

    async def resolve(reference: str):
        return _Resolution(_Source(reference + "-GGUF", "a" * 40, (_Variant("Q8_0", 1 * _MIB),)))

    async def probe(source, variant):
        return other

    result = asyncio.run(drafts.search_hub(target, resolve=resolve, probe=probe, discover=discover))
    assert result.candidates[0].compat.status == "incompatible"
    assert result.explanation == "1 candidat(s) vérifié(s), aucun utilisable : 1 au vocabulaire différent " \
                                 "(llama.cpp les refuserait)"
