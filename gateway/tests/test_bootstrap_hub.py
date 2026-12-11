"""
`bootstrap.hub` : d'une référence Hugging Face (`org/nom[:quantisation]`) à une entrée épinglée.

Aucun réseau : `FakeHub` répond à la place de l'API publique et sert les
fichiers. Ce qui est tenu ici — le dépôt GGUF retenu (éditeur, puis ggml-org,
jamais un tiers choisi d'office), la quantisation, l'épinglage révision +
SHA-256, la licence jamais devinée, et la défiance envers chaque champ rendu
par le Hub.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import struct
import urllib.parse

import pytest

from bootstrap import catalog as catalog_mod
from bootstrap import gguf_meta, hub
from bootstrap import quickstart as qs

REVISION = "1c0b5292de5ccd62235595d1557c0d70d46c3d9d"
BASE_REVISION = "2fc06364715b967f1860aea9cf38778875588b17"


def gguf_bytes(size: int, *, arch: str = "qwen2", context: int = 32768) -> bytes:
    """GGUF minimal lisible, avec les dimensions dont dépend le cache KV."""
    def u32(value: int) -> bytes:
        return struct.pack("<I", value)

    def kv_str(key: str, value: str) -> bytes:
        k, v = key.encode(), value.encode()
        return struct.pack("<Q", len(k)) + k + u32(gguf_meta._T_STRING) + struct.pack("<Q", len(v)) + v

    def kv_u32(key: str, value: int) -> bytes:
        k = key.encode()
        return struct.pack("<Q", len(k)) + k + u32(gguf_meta._T_UINT32) + u32(value)

    kvs = [
        kv_str("general.architecture", arch),
        kv_u32(f"{arch}.block_count", 24),
        kv_u32(f"{arch}.embedding_length", 896),
        kv_u32(f"{arch}.context_length", context),
        kv_u32(f"{arch}.attention.head_count", 14),
        kv_u32(f"{arch}.attention.head_count_kv", 2),
    ]
    head = b"GGUF" + u32(3) + struct.pack("<Q", 0) + struct.pack("<Q", len(kvs)) + b"".join(kvs)
    assert size >= len(head)
    return head + b"\0" * (size - len(head))


def sibling(name: str, body: bytes | None = None, *, size: int | None = None, sha256: str | None = None) -> dict:
    body = body if body is not None else gguf_bytes(512) + name.encode()
    return {
        "rfilename": name,
        "size": size or len(body),
        "lfs": {"sha256": sha256 or hashlib.sha256(body).hexdigest(), "size": size or len(body)},
        "_body": body,
    }


def repo(repo_id: str, files=(), *, license="apache-2.0", base=None, revision=REVISION, **extra) -> dict:
    card = {"license": license} if license else {}
    if base:
        card["base_model"] = [base]
    card.update(extra.pop("card", {}))
    tags = ["gguf"] if files else ["safetensors"]
    if base:
        tags += [f"base_model:{base}", f"base_model:quantized:{base}"]
    document = {
        "id": repo_id, "sha": revision, "gated": False, "private": False, "disabled": False,
        "pipeline_tag": "text-generation", "tags": tags, "cardData": card,
        "siblings": [{"rfilename": "README.md", "size": 10}, *files],
    }
    if files:
        document["gguf"] = {"context_length": 32768, "architecture": "qwen2"}
    document.update(extra)
    return document


class FakeResponse:
    def __init__(self, status: int, body: bytes = b"", headers: dict | None = None) -> None:
        self.status = status
        self.headers = {k.lower(): v for k, v in (headers or {}).items()}
        self._body = body
        self.closed = False

    async def chunks(self):
        for index in range(0, len(self._body), 4096):
            yield self._body[index:index + 4096]

    async def close(self) -> None:
        self.closed = True


class FakeHub:
    """L'API publique et les fichiers d'un Hub simulé. Enregistre chaque requête."""

    def __init__(self, *repos: dict, search: list | None = None) -> None:
        self.repos = {r["id"].lower(): r for r in repos}
        self.search = search or []
        self.requests: list[tuple[str, dict]] = []
        self.responses: list[FakeResponse] = []
        self.overrides: dict[str, FakeResponse] = {}

    def _answer(self, url: str) -> FakeResponse:
        if url in self.overrides:
            return self.overrides[url]
        path = url.split("huggingface.co", 1)[1]
        if path.startswith("/api/models?"):
            return FakeResponse(200, json.dumps(self.search).encode())
        if path.startswith("/api/models/"):
            document = self.repos.get(path[len("/api/models/"):].split("?", 1)[0].lower())
            if document is None:
                return FakeResponse(401, b'{"error":"Invalid username or password."}')
            public = {
                **document,
                "siblings": [{k: v for k, v in s.items() if k != "_body"} for s in document["siblings"]],
            }
            return FakeResponse(200, json.dumps(public).encode())
        owner, name, _resolve, _revision, *rest = path.strip("/").split("/")
        filename = urllib.parse.unquote("/".join(rest))         # sous-dossier du dépôt compris
        document = self.repos.get(f"{owner}/{name}".lower(), {"siblings": []})
        for item in document["siblings"]:
            if item["rfilename"] == filename:
                return FakeResponse(200, item["_body"])
        return FakeResponse(404)

    async def open(self, url: str, headers):
        self.requests.append((url, dict(headers)))
        response = self._answer(url)
        self.responses.append(response)
        return response

    def urls(self) -> list[str]:
        return [url for url, _ in self.requests]


BASE = repo("Qwen/Tiny-1B", revision=BASE_REVISION)
Q4 = sibling("Tiny-1B-Q4_0.gguf", gguf_bytes(4096))
Q8 = sibling("Tiny-1B-Q8_0.gguf", gguf_bytes(8192))
GGML = repo(
    "ggml-org/Tiny-1B-GGUF",
    [sibling("Tiny-1B-BF16.gguf"), Q4, Q8, sibling("mmproj-Tiny-1B-Q8_0.gguf")],
    base="Qwen/Tiny-1B",
)


def tiny_hub(*extra: dict, **kwargs) -> FakeHub:
    return FakeHub(BASE, GGML, *extra, **kwargs)


@pytest.fixture(scope="module")
def catalog() -> catalog_mod.Catalog:
    return catalog_mod.load_catalog()


def resolve(reference: str, catalog, transport) -> hub.Resolution:
    return asyncio.run(hub.resolve(hub.parse_reference(reference), catalog, transport=transport, today="2026-12-09"))


# ── Référence ─────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("text, repo_id, selector", [
    ("Qwen/Qwen3.5-0.8B", "Qwen/Qwen3.5-0.8B", None),
    ("  Qwen/Qwen3.5-0.8B:Q8_0 ", "Qwen/Qwen3.5-0.8B", "Q8_0"),
    ("https://huggingface.co/ggml-org/Tiny-1B-GGUF", "ggml-org/Tiny-1B-GGUF", None),
    ("https://huggingface.co/ggml-org/Tiny-1B-GGUF/tree/main", "ggml-org/Tiny-1B-GGUF", None),
    ("hf.co/a/b/blob/main/b-Q4_0.gguf", "a/b", "b-Q4_0.gguf"),
    ("a/b:b-Q4_0.gguf", "a/b", "b-Q4_0.gguf"),
])
def test_reference_forms(text, repo_id, selector):
    assert hub.parse_reference(text) == hub.HubReference(repo_id, selector)


@pytest.mark.parametrize("text", [
    "sans-slash", "a/b/c", "../etc/passwd", "a/..", "a/b:../x", "http://evil.example/a/b",
    "a/b c", "a/b?x=1&y=/../", "/a", "a/",
])
def test_malformed_reference_is_a_usage_error(text):
    try:
        reference = hub.parse_reference(text)
    except hub.InvalidReference as exc:
        assert exc.exit_code == 2
    else:
        # Ce qui est accepté n'emporte jamais plus qu'un dépôt `org/nom` propre.
        assert reference.repo_id.count("/") == 1 and ".." not in str(reference) and " " not in str(reference)


# ── Dépôt retenu ──────────────────────────────────────────────────────────────

def test_base_model_resolves_to_ggml_org_conversion_pinned(catalog):
    transport = tiny_hub()
    resolution = resolve("Qwen/Tiny-1B", catalog, transport)
    entry = resolution.entry

    assert resolution.converted and not resolution.catalogued
    assert (entry.repo_id, entry.revision) == ("ggml-org/Tiny-1B-GGUF", REVISION)
    assert entry.id == "tiny-1b-q4_0" and entry.plannable and entry.pinned
    assert [(f.name, f.role, f.sha256, f.size_bytes) for f in entry.files] == [
        ("Tiny-1B-Q4_0.gguf", "weights", hashlib.sha256(Q4["_body"]).hexdigest(), 4096),
    ]
    assert [v.label for v in resolution.source.variants] == ["BF16", "Q4_0", "Q8_0"]    # mmproj écarté
    assert entry.license.permissive and entry.license.operator_acceptance_required
    assert entry.license.base_model.repo_id == "Qwen/Tiny-1B"
    assert entry.resources.estimation_basis == hub.ESTIMATION_ROUGH
    assert entry.runtime.defaults.ctx_size == hub.DEFAULT_CTX_SIZE
    assert resolution.pull_reference == "ggml-org/Tiny-1B-GGUF:Q4_0"


def test_publisher_conversion_wins_over_ggml_org(catalog):
    own = repo("Qwen/Tiny-1B-GGUF", [sibling("tiny-1b-q4_k_m.gguf")], base="Qwen/Tiny-1B")
    resolution = resolve("Qwen/Tiny-1B", catalog, tiny_hub(own))
    assert resolution.source.repo_id == "Qwen/Tiny-1B-GGUF" and resolution.variant.label == "Q4_K_M"


def test_trusted_converter_must_declare_the_base_model(catalog):
    stranger = repo("ggml-org/Tiny-1B-GGUF", [sibling("Tiny-1B-Q4_0.gguf")], base="Autre/Modele")
    with pytest.raises(hub.NoConversion):
        resolve("Qwen/Tiny-1B", catalog, FakeHub(BASE, stranger))


def test_third_party_conversions_are_listed_never_chosen(catalog):
    third = repo("unsloth/Tiny-1B-GGUF", [sibling("Tiny-1B-Q4_K_M.gguf")], base="Qwen/Tiny-1B")
    search = [
        {"id": "unsloth/Tiny-1B-GGUF", "tags": ["gguf"]},
        {"id": "onnx-community/Tiny-1B-ONNX", "tags": ["onnx"]},
        {"id": "ferme/Tiny-1B-GGUF", "tags": ["gguf"], "gated": "auto"},
        {"id": "../../etc", "tags": ["gguf"]},
    ]
    transport = FakeHub(BASE, third, search=search)
    with pytest.raises(hub.NoConversion) as caught:
        resolve("Qwen/Tiny-1B", catalog, transport)
    assert caught.value.candidates == ("unsloth/Tiny-1B-GGUF",)
    assert "unsloth/Tiny-1B-GGUF" in str(caught.value) and "non vérifiées" in str(caught.value)
    # Désigné explicitement, le même dépôt est accepté.
    assert resolve("unsloth/Tiny-1B-GGUF", catalog, transport).entry.repo_id == "unsloth/Tiny-1B-GGUF"


def test_unknown_repo_is_not_found(catalog):
    with pytest.raises(hub.NotFound, match="introuvable"):
        resolve("Qwen/Absent", catalog, tiny_hub())


def test_no_token_is_ever_sent(catalog, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "hf_jeton_de_test")
    monkeypatch.setenv("EVA_HF_TOKEN", "hf_jeton_de_test")
    transport = tiny_hub()
    resolve("Qwen/Tiny-1B", catalog, transport)
    assert len(transport.requests) >= 3                                   # contrôle positif
    assert all("authorization" not in {k.lower() for k in headers} for _, headers in transport.requests)
    assert all(url.startswith("https://huggingface.co/api/models/") for url in transport.urls())
    assert all(response.closed for response in transport.responses)


# ── Quantisation ──────────────────────────────────────────────────────────────

def test_selector_picks_a_quantisation_or_a_file(catalog):
    transport = tiny_hub()
    assert resolve("Qwen/Tiny-1B:q8_0", catalog, transport).entry.id == "tiny-1b-q8_0"
    assert resolve("ggml-org/Tiny-1B-GGUF:Tiny-1B-BF16.gguf", catalog, transport).variant.label == "BF16"
    with pytest.raises(hub.HubError, match="Disponibles : BF16, Q4_0, Q8_0"):
        resolve("Qwen/Tiny-1B:Q2_K", catalog, transport)


def test_default_quantisation_follows_preference_then_smallest(catalog):
    files = [sibling("m-Q8_0.gguf"), sibling("m-Q5_K_M.gguf"), sibling("m-Q4_K_M.gguf"), sibling("m.Q4_0.gguf")]
    assert resolve("a/m-GGUF", catalog, FakeHub(repo("a/m-GGUF", files))).variant.label == "Q4_K_M"
    exotic = [sibling("m-F32.gguf", gguf_bytes(9000)), sibling("m-BF16.gguf", gguf_bytes(5000))]
    assert resolve("a/m-GGUF", catalog, FakeHub(repo("a/m-GGUF", exotic))).variant.label == "BF16"


def test_with_variant_reuses_the_listing(catalog):
    transport = tiny_hub()
    first = resolve("Qwen/Tiny-1B", catalog, transport)
    calls = len(transport.requests)
    second = hub.with_variant(first, "Q8_0", catalog)
    assert second.entry.id == "tiny-1b-q8_0" and len(transport.requests) == calls


def test_split_gguf_is_one_indivisible_variant(catalog):
    complete = [sibling(f"big-Q4_K_M-0000{i}-of-00003.gguf") for i in (1, 2, 3)]
    amputated = [sibling(f"big-Q8_0-0000{i}-of-00003.gguf") for i in (1, 3)]
    info = repo("a/big-GGUF", [*complete, *amputated])
    resolution = resolve("a/big-GGUF", catalog, FakeHub(info))

    assert [v.label for v in resolution.source.variants] == ["Q4_K_M"]
    entry = resolution.entry
    assert entry.id == "big-q4_k_m"
    assert [(f.name, f.role) for f in entry.files] == [
        (f"big-Q4_K_M-0000{i}-of-00003.gguf", "weights_shard") for i in (1, 2, 3)
    ]


# ── Dépôts rangés en sous-dossiers (unsloth : un dossier par quantisation) ────

def _unsloth_like() -> dict:
    """La forme de unsloth/Qwen4-35B-A3B-GGUF : shards par dossier, têtes MTP et brouillons à part."""
    files = [
        *(sibling(f"UD-Q4_K_XL/M-UD-Q4_K_XL-0000{i}-of-00002.gguf", gguf_bytes(2048) + bytes([i])) for i in (1, 2)),
        *(sibling(f"UD-Q4_K_M/M-UD-Q4_K_M-0000{i}-of-00002.gguf", gguf_bytes(1024) + bytes([i])) for i in (1, 2)),
        *(sibling(f"BF16/M-BF16-0000{i}-of-00002.gguf") for i in (1, 2)),
        sibling("MTP/mtp-M-Q8_0.gguf"),
        sibling("MTP/dflash-M-Q4_K_M.gguf"),            # brouillon : volerait le libellé Q4_K_M
        sibling("mmproj-BF16.gguf"),
    ]
    return repo("unsloth/M-GGUF", files)


def test_quantisations_in_subfolders_are_found_and_auxiliaries_left_out(catalog):
    resolution = resolve("unsloth/M-GGUF", catalog, FakeHub(_unsloth_like()))
    variants = {v.label: v for v in resolution.source.variants}

    assert set(variants) == {"BF16", "Q4_K_M", "Q4_K_XL"}
    assert variants["Q4_K_M"].folder == "UD-Q4_K_M", "le brouillon DFlash ne prend pas le libellé"
    assert resolution.variant.label == "Q4_K_M"                       # préférence sans sélecteur
    files = tuple(resolution.entry.files)
    assert [(f.name, f.source_path, f.role) for f in files] == [
        (f"M-UD-Q4_K_M-0000{i}-of-00002.gguf", f"UD-Q4_K_M/M-UD-Q4_K_M-0000{i}-of-00002.gguf", "weights_shard")
        for i in (1, 2)
    ]


@pytest.mark.parametrize("reference", [
    "unsloth/M-GGUF:UD-Q4_K_XL",                                      # forme proposée par Hugging Face
    "unsloth/M-GGUF:Q4_K_XL",
    "https://huggingface.co/unsloth/M-GGUF/tree/main/UD-Q4_K_XL",
    "https://huggingface.co/unsloth/M-GGUF/blob/main/UD-Q4_K_XL/M-UD-Q4_K_XL-00001-of-00002.gguf",
])
def test_subfolder_quantisation_is_selected_by_folder_label_url_or_file(catalog, reference):
    resolution = resolve(reference, catalog, FakeHub(_unsloth_like()))
    assert resolution.variant.label == "Q4_K_XL" and resolution.entry.id == "m-ud-q4_k_xl"


def test_subfolder_variant_is_downloaded_flat_from_its_remote_path(catalog, tmp_path):
    """URL : le chemin dans le dépôt ; disque : le nom seul, les shards voisins pour llama-server."""
    transport = FakeHub(_unsloth_like())
    models = tmp_path / "models"
    entry = qs.resolve_hub_model("unsloth/M-GGUF:UD-Q4_K_XL", catalog, transport=transport).entry
    qs.record_license(catalog, entry, models, reference="test")

    assert qs.download_model(catalog, entry, models, transport=transport) is True

    for index in (1, 2):
        name = f"M-UD-Q4_K_XL-0000{index}-of-00002.gguf"
        assert (models / name).read_bytes() == gguf_bytes(2048) + bytes([index])
        assert f"https://huggingface.co/unsloth/M-GGUF/resolve/{REVISION}/UD-Q4_K_XL/{name}" in transport.urls()
    assert not (models / "UD-Q4_K_XL").exists()
    manifest = json.loads((models / f"{entry.id}.provenance.json").read_text(encoding="utf-8"))
    assert [f["source_path"] for f in manifest["files"]] == [
        f"UD-Q4_K_XL/M-UD-Q4_K_XL-0000{i}-of-00002.gguf" for i in (1, 2)
    ]
    body = qs.registry_entry_for(qs.refine_estimate(entry, models), models, [str(models)], catalogued=False)
    assert body["path"] == str(models / "M-UD-Q4_K_XL-00001-of-00002.gguf")
    assert body["vram_gb"] > 0 and qs.refine_estimate(entry, models).resources.estimation_basis == "gguf_header"


@pytest.mark.parametrize("remote", [
    "../M-UD-Q4_K_XL-00001-of-00002.gguf", "x/.hidden/M-UD-Q4_K_XL-00001-of-00002.gguf",
    "x//M-UD-Q4_K_XL-00001-of-00002.gguf", "x/autre-nom.gguf",
])
def test_downloader_refuses_a_forged_remote_path(catalog, remote):
    """Dernier maillon avant la requête : il ne se fie pas à `hub` pour le chemin distant."""
    from dataclasses import replace

    from bootstrap import downloader
    entry = resolve("unsloth/M-GGUF:UD-Q4_K_XL", catalog, FakeHub(_unsloth_like())).entry
    first, *rest = tuple(entry.files)
    assert downloader.build_file_url(entry, first.name, endpoint="https://huggingface.co").endswith(
        f"/{REVISION}/UD-Q4_K_XL/{first.name}"
    )
    forged = replace(entry, files=catalog_mod.FileSet(files=(replace(first, source_path=remote), *rest)))
    with pytest.raises(downloader.DownloadError, match="refusé dans le dépôt"):
        downloader.build_file_url(forged, first.name, endpoint="https://huggingface.co")


def test_same_file_name_in_two_folders_is_ambiguous_and_left_out(catalog):
    """Tout atterrit à plat : deux dossiers qui publient le même nom (casse ignorée) ne sont pas départagés."""
    info = repo("a/m-GGUF", [
        sibling("v1/m-Q4_K_M.gguf", gguf_bytes(600)), sibling("v2/M-q4_k_m.gguf", gguf_bytes(700)),
        sibling("m-Q8_0.gguf"),
    ])
    assert [v.label for v in resolve("a/m-GGUF", catalog, FakeHub(info)).source.variants] == ["Q8_0"]


@pytest.mark.parametrize("path", [
    "../m-Q4_K_M.gguf", "a/../m-Q4_K_M.gguf", ".cache/m-Q4_K_M.gguf", "a//m-Q4_K_M.gguf",
    "a/b/c/d/m-Q4_K_M.gguf", "un dossier/m-Q4_K_M.gguf",
])
def test_unsafe_subfolder_paths_are_never_used(catalog, path):
    info = repo("a/m-GGUF", [sibling(path), sibling("ok/m-Q8_0.gguf")])
    labels = [v.label for v in resolve("a/m-GGUF", catalog, FakeHub(info)).source.variants]
    assert labels == ["Q8_0"], "contrôle positif : le chemin sûr, lui, est retenu"


def test_repo_whose_gguf_are_all_unusable_says_so(catalog):
    info = repo("a/big-GGUF", [sibling("../big-Q6_K.gguf"), sibling("MTP/mtp-big-Q8_0.gguf")])
    with pytest.raises(hub.NoConversion, match="aucun de ses GGUF n'est utilisable"):
        resolve("a/big-GGUF", catalog, FakeHub(info))


# ── Catalogue ─────────────────────────────────────────────────────────────────

def test_a_catalogued_file_resolves_to_the_reviewed_entry(catalog):
    known = catalog.get("qwen3.5-4b-q4_k_m")
    moved = repo(known.repo_id, [sibling("Qwen3.5-4B-Q4_K_M.gguf"), sibling("Qwen3.5-4B-Q8_0.gguf")])
    resolution = resolve("ggml-org/qwen3.5-4b-gguf", catalog, FakeHub(moved))
    assert resolution.catalogued and resolution.entry is known
    assert resolution.entry.revision != REVISION                    # la révision revue, pas celle du jour
    other = hub.with_variant(resolution, "Q8_0", catalog)
    assert not other.catalogued and other.entry.id == "qwen3.5-4b-q8_0"


def test_id_collision_with_the_catalogue_is_disambiguated_by_owner(catalog):
    known = catalog.get("qwen2.5-0.5b-instruct-q4_k_m")
    copy = repo("Tiers/Copie-GGUF", [sibling("qwen2.5-0.5b-instruct-q4_k_m.gguf")])
    entry = resolve("Tiers/Copie-GGUF", catalog, FakeHub(copy)).entry
    assert entry.id == "qwen2.5-0.5b-instruct-q4_k_m-tiers" and entry.id != known.id
    assert catalog.get(entry.id) is None


# ── Licence ───────────────────────────────────────────────────────────────────

def test_unknown_license_is_other_and_never_permissive(catalog):
    card = {"license_name": "tiny-research\x1b[31m", "license_link": "https://example.org/LICENSE"}
    odd = repo("a/m-GGUF", [sibling("m-Q4_K_M.gguf")], license="tiny-research-1.0", card=card)
    entry = resolve("a/m-GGUF", catalog, FakeHub(odd)).entry
    assert entry.license.fine_tune.id == "other" and not entry.license.permissive
    assert not entry.license.redistribution_allowed
    assert "tiny-research[31m" in entry.license.usage_terms and "\x1b" not in entry.license.usage_terms
    assert "https://example.org/LICENSE" in entry.license.usage_terms


def test_missing_license_or_unreachable_base_is_not_permissive(catalog):
    bare = repo("a/m-GGUF", [sibling("m-Q4_K_M.gguf")], license=None)
    assert not resolve("a/m-GGUF", catalog, FakeHub(bare)).entry.license.permissive
    orphan = repo("a/m-GGUF", [sibling("m-Q4_K_M.gguf")], base="Prive/Base")
    entry = resolve("a/m-GGUF", catalog, FakeHub(orphan)).entry
    assert entry.license.fine_tune.id == "apache-2.0" and entry.license.base_model.id == "other"
    assert not entry.license.permissive and "Prive/Base" in entry.license.usage_terms


def test_restrictive_base_license_taints_a_permissive_conversion(catalog):
    base = repo("meta/Lama", license="llama3.1", revision=BASE_REVISION, gated="manual")
    conv = repo("ggml-org/Lama-GGUF", [sibling("Lama-Q4_K_M.gguf")], base="meta/Lama")
    entry = resolve("meta/Lama", catalog, FakeHub(base, conv)).entry
    assert (entry.license.base_model.id, entry.license.fine_tune.id) == ("llama3.1", "apache-2.0")
    assert not entry.license.permissive and "gated" in entry.license.notes


@pytest.mark.parametrize("extra, word", [
    ({"gated": "auto"}, "gated"), ({"private": True}, "privé"), ({"disabled": True}, "désactivé"),
    ({"pipeline_tag": "feature-extraction"}, "embeddings"),
])
def test_restricted_or_embedding_repo_is_refused(catalog, extra, word):
    document = repo("a/m-GGUF", [sibling("m-Q4_K_M.gguf")], **extra)
    with pytest.raises(hub.HubError, match=word):
        resolve("a/m-GGUF", catalog, FakeHub(document))


# ── Champs non fiables ────────────────────────────────────────────────────────

def test_unpinnable_or_unsafe_files_are_ignored():
    good = sibling("m-Q4_K_M.gguf")
    document = repo("a/m-GGUF", [
        good,
        sibling("m-Q8_0.gguf", sha256="pas-un-sha"),
        {"rfilename": "m-Q5_K_M.gguf", "size": 10},                        # pas de bloc lfs
        sibling("m Q6 K;rm -rf.gguf"),
        sibling(".cache-Q3_K_M.gguf"),
        {"rfilename": "m-Q2_K.gguf", "lfs": {"sha256": "b" * 64, "size": -4}},
        "pas-un-objet",
    ])
    info = hub.parse_model_info(document)
    assert [v.primary_name for v in info.variants] == ["m-Q4_K_M.gguf"]


@pytest.mark.parametrize("patch", [
    {"sha": "main"}, {"sha": None}, {"id": "a/../b"}, {"id": 7},
])
def test_unusable_identity_is_refused(patch):
    with pytest.raises(hub.HubError):
        hub.parse_model_info({**repo("a/m-GGUF", [sibling("m-Q4_K_M.gguf")]), **patch})
    with pytest.raises(hub.HubError):
        hub.parse_model_info(["pas", "un", "objet"])


def test_same_host_redirect_is_followed_and_foreign_one_refused(catalog):
    transport = tiny_hub()
    api = "https://huggingface.co/api/models/"
    transport.overrides[f"{api}qwen/tiny-1b?blobs=true"] = FakeResponse(
        307, headers={"Location": "/api/models/Qwen/Tiny-1B"},
    )
    resolution = resolve("qwen/tiny-1b", catalog, transport)
    assert resolution.base.repo_id == "Qwen/Tiny-1B"
    assert f"{api}Qwen/Tiny-1B?blobs=true" in transport.urls()            # la requête garde ?blobs=true

    transport.overrides[f"{api}x/y?blobs=true"] = FakeResponse(
        302, headers={"Location": "https://evil.example/api/models/x/y"},
    )
    with pytest.raises(hub.HubError, match="redirection"):
        resolve("x/y", catalog, transport)
    assert not any("evil.example" in url for url in transport.urls())


def test_oversized_unreadable_or_failing_api_is_an_error(catalog, monkeypatch):
    url = "https://huggingface.co/api/models/a/b?blobs=true"
    transport = tiny_hub()
    transport.overrides[url] = FakeResponse(200, b"<html>")
    with pytest.raises(hub.HubError, match="illisible"):
        resolve("a/b", catalog, transport)
    transport.overrides[url] = FakeResponse(503)
    with pytest.raises(hub.HubError, match="HTTP 503"):
        resolve("a/b", catalog, transport)
    monkeypatch.setattr(hub, "MAX_API_BYTES", 64)
    transport.overrides[url] = FakeResponse(200, b"[" + b"1," * 500 + b"1]")
    with pytest.raises(hub.HubError, match="volumineuse"):
        resolve("a/b", catalog, transport)


# ── De la référence au registre ───────────────────────────────────────────────

def test_resolved_entry_goes_through_license_download_and_registry(catalog, tmp_path):
    transport = tiny_hub()
    models = tmp_path / "models"
    resolution = qs.resolve_hub_model("Qwen/Tiny-1B", catalog, transport=transport)
    entry = resolution.entry

    assert not qs.license_recorded(catalog, entry, models)
    qs.record_license(catalog, entry, models, reference="test")
    assert qs.license_recorded(catalog, entry, models)
    assert qs.download_model(catalog, entry, models, transport=transport) is True
    assert (models / "Tiny-1B-Q4_0.gguf").read_bytes() == Q4["_body"]
    assert f"https://huggingface.co/ggml-org/Tiny-1B-GGUF/resolve/{REVISION}/Tiny-1B-Q4_0.gguf" in transport.urls()
    assert qs.download_model(catalog, entry, models, transport=transport) is False      # idempotent

    measured = qs.refine_estimate(entry, models)
    assert measured.resources.estimation_basis == "gguf_header"
    # (4096 o + KV 24 couches × 2 têtes × 64 × 4 o × 8192 + 1 Gio) × 1,2 → 1,4 Gio.
    assert measured.resources.initial_vram_gb == 1.4
    assert qs.refine_estimate(measured, models) is measured
    assert qs.refine_estimate(catalog.get("qwen3.5-4b-q4_k_m"), models) is catalog.get("qwen3.5-4b-q4_k_m")

    body = qs.registry_entry_for(measured, models, [str(models)], catalogued=False)
    assert body["id"] == "tiny-1b-q4_0" and body["enabled"] is False and body["vram_gb"] == 1.4
    assert body["sha256"] == hashlib.sha256(Q4["_body"]).hexdigest()
    assert body["path"] == str(models / "Tiny-1B-Q4_0.gguf")
    assert "hors catalogue" in body["description"] and "issu du catalogue" not in body["description"]
    assert body["llama_params"]["ctx_size"] == 8192

    assert qs.local_hub_reference("tiny-1b-q4_0", models) == "ggml-org/Tiny-1B-GGUF:Tiny-1B-Q4_0.gguf"
    again = qs.resolve_hub_model(qs.local_hub_reference("tiny-1b-q4_0", models), catalog, transport=transport)
    assert again.entry == entry


def test_refine_estimate_clamps_context_and_survives_a_missing_file(catalog, tmp_path):
    short = sibling("m-Q4_K_M.gguf", gguf_bytes(4096, context=2048))
    transport = FakeHub(repo("a/m-GGUF", [short]))
    entry = qs.resolve_hub_model("a/m-GGUF", catalog, transport=transport).entry
    assert qs.refine_estimate(entry, tmp_path) is entry                 # rien sur disque : estimation gardée
    (tmp_path / "m-Q4_K_M.gguf").write_bytes(short["_body"])
    assert qs.refine_estimate(entry, tmp_path).runtime.defaults.ctx_size == 2048


@pytest.mark.parametrize("entry_id", ["../../etc/passwd", "absent", "A/B", ""])
def test_local_hub_reference_only_reads_a_provenance_manifest(tmp_path, entry_id):
    (tmp_path / "piege.provenance.json").write_text("{}", encoding="utf-8")
    assert qs.local_hub_reference("piege", tmp_path) is None            # manifeste sans source
    assert qs.local_hub_reference(entry_id, tmp_path) is None


# ── Vision : projecteur multimodal (mmproj) ───────────────────────────────────

def mmproj_bytes(
    size: int = 2048, *, projection_dim: int | None = 896, vision: bool = True, audio: bool | None = None,
) -> bytes:
    """En-tête d'un projecteur (`clip`) : la dimension qu'il produit doit être celle du modèle texte (896)."""
    def gstr(text: str) -> bytes:
        raw = text.encode()
        return struct.pack("<Q", len(raw)) + raw

    def kv(key: str, value_type: int, payload: bytes) -> bytes:
        return gstr(key) + struct.pack("<I", value_type) + payload

    kvs = [
        kv("general.architecture", gguf_meta._T_STRING, gstr("clip")),
        kv("clip.has_vision_encoder", gguf_meta._T_BOOL, struct.pack("<B", int(vision))),
        kv("clip.projector_type", gguf_meta._T_STRING, gstr("gemma3")),
    ]
    if audio is not None:
        kvs.append(kv("clip.has_audio_encoder", gguf_meta._T_BOOL, struct.pack("<B", int(audio))))
    if projection_dim is not None:
        kvs.append(kv("clip.vision.projection_dim", gguf_meta._T_UINT32, struct.pack("<I", projection_dim)))
    head = b"GGUF" + struct.pack("<I", 3) + struct.pack("<Q", 0) + struct.pack("<Q", len(kvs)) + b"".join(kvs)
    return head + b"\0" * (size - len(head))


MMPROJ_F16 = sibling("mmproj-F16.gguf", mmproj_bytes(2048))
MMPROJ_BF16 = sibling("mmproj-BF16.gguf", mmproj_bytes(2048) + b"b")
MMPROJ_F32 = sibling("mmproj-F32.gguf", mmproj_bytes(4096))


def seer(*projectors: dict, repo_id: str = "acme/Seer-4B-GGUF", weights: str = "Seer-4B") -> dict:
    """Un modèle vision publié à la façon d'unsloth : projecteurs au nom générique, à la racine."""
    files = [
        sibling(f"{weights}-Q4_K_M.gguf", gguf_bytes(4096) + repo_id.encode()),
        sibling(f"{weights}-Q8_0.gguf", gguf_bytes(8192) + repo_id.encode()),
        *projectors,
    ]
    return repo(repo_id, files, pipeline_tag="image-text-to-text")


def test_projectors_are_listed_apart_and_never_picked_by_resolve(catalog):
    resolution = resolve("acme/Seer-4B-GGUF", catalog, FakeHub(seer(MMPROJ_F32, MMPROJ_F16, MMPROJ_BF16)))
    source = resolution.source

    assert {v.label for v in source.variants} == {"Q4_K_M", "Q8_0"}
    assert [p.label for p in source.projectors] == ["BF16", "F16", "F32"]
    f16 = next(p for p in source.projectors if p.label == "F16")
    assert f16.file.role == "mmproj" and f16.remote_name == "mmproj-F16.gguf"
    # Nom générique : préfixé du dépôt sur disque, chemin d'origine pour l'URL.
    assert f16.file.name == "acme-seer-4b-gguf-mmproj-F16.gguf" and f16.file.source_path == "mmproj-F16.gguf"
    # `resolve` ne choisit jamais la vision : c'est à l'appelant de la demander.
    assert resolution.projector is None and "vision" not in resolution.entry.runtime.capabilities
    assert all(f.role != "mmproj" for f in resolution.entry.files)


def test_projector_preference_then_selector(catalog):
    source = resolve("acme/Seer-4B-GGUF", catalog, FakeHub(seer(MMPROJ_F32, MMPROJ_BF16, MMPROJ_F16))).source
    assert hub.pick_projector(source.projectors, None, source.repo_id).label == "F16"
    assert hub.pick_projector(source.projectors, "bf16", source.repo_id).label == "BF16"
    assert hub.pick_projector(source.projectors, "mmproj-F32.gguf", source.repo_id).label == "F32"
    with pytest.raises(hub.HubError, match="Disponibles"):
        hub.pick_projector(source.projectors, "Q2_K", source.repo_id)
    with pytest.raises(hub.HubError, match="aucun projecteur"):
        hub.pick_projector((), None, "a/b")
    only_f32 = resolve("acme/Seer-4B-GGUF", catalog, FakeHub(seer(MMPROJ_F32))).source
    assert hub.pick_projector(only_f32.projectors, None, only_f32.repo_id).label == "F32"


def test_with_projector_joins_the_indivisible_set_and_declares_vision(catalog):
    resolution = resolve("acme/Seer-4B-GGUF:Q4_K_M", catalog, FakeHub(seer(MMPROJ_F16)))
    projector = resolution.source.projectors[0]
    vision = hub.with_projector(resolution, projector, catalog)

    assert [f.name for f in vision.entry.files] == ["Seer-4B-Q4_K_M.gguf", "acme-seer-4b-gguf-mmproj-F16.gguf"]
    assert vision.entry.runtime.capabilities == ("text_generation", "streaming", "vision")
    assert vision.entry.runtime.requires_mmproj and vision.entry.id == resolution.entry.id
    assert vision.entry.files.total_bytes == resolution.variant.total_bytes + projector.size_bytes
    # Changer de quantisation garde la vision ; la retirer rend l'entrée texte seul.
    other = hub.with_variant(vision, "Q8_0", catalog)
    assert other.projector is projector and "vision" in other.entry.runtime.capabilities
    assert hub.with_projector(vision, None, catalog).entry == resolution.entry


def test_two_vision_models_with_a_generic_projector_name_live_side_by_side(catalog, tmp_path):
    """`mmproj-F16.gguf` publié par deux dépôts : sans préfixe, le second serait un « fichier divergent »."""
    other_f16 = sibling("mmproj-F16.gguf", mmproj_bytes(2048) + b"other")
    transport = FakeHub(
        seer(MMPROJ_F16), seer(other_f16, repo_id="other/Seer-4B-it-GGUF", weights="Seer-4B-it"),
    )
    models = tmp_path / "models"
    bodies = []
    for reference in ("acme/Seer-4B-GGUF:Q4_K_M", "other/Seer-4B-it-GGUF:Q4_K_M"):
        resolution = qs.resolve_hub_model(reference, catalog, transport=transport)
        entry = hub.with_projector(resolution, resolution.source.projectors[0], catalog).entry
        qs.record_license(catalog, entry, models, reference="test")
        assert qs.download_model(catalog, entry, models, transport=transport) is True
        bodies.append(qs.registry_entry_for(qs.refine_estimate(entry, models), models, [str(models)], catalogued=False))

    assert f"https://huggingface.co/acme/Seer-4B-GGUF/resolve/{REVISION}/mmproj-F16.gguf" in transport.urls()
    first, second = bodies
    assert first["mmproj_path"] == str(models / "acme-seer-4b-gguf-mmproj-F16.gguf")
    assert second["mmproj_path"] == str(models / "other-seer-4b-it-gguf-mmproj-F16.gguf")
    assert first["mmproj_sha256"] == MMPROJ_F16["lfs"]["sha256"]
    assert second["mmproj_sha256"] == other_f16["lfs"]["sha256"]
    assert (models / "acme-seer-4b-gguf-mmproj-F16.gguf").read_bytes() == MMPROJ_F16["_body"]
    assert all("vision" in body["capabilities"] for body in bodies)
    # L'estimation du registre compte le projecteur : il est chargé avec les poids.
    text_only = qs.resolve_hub_model("acme/Seer-4B-GGUF:Q4_K_M", catalog, transport=transport).entry
    assert first["vram_gb"] >= qs.refine_estimate(text_only, models).resources.initial_vram_gb


def test_projector_header_facts_are_read_from_the_clip_keys():
    body = mmproj_bytes(audio=True)
    facts = gguf_meta.parse_header_prefix(body, len(body), "p").projector
    assert facts == gguf_meta.ProjectorFacts(
        has_vision=True, has_audio=True, projection_dim=896, projector_type="gemma3",
    )
    text = gguf_bytes(1024)
    assert gguf_meta.parse_header_prefix(text, len(text), "t").projector is None


@pytest.mark.parametrize("body, text_dim, status, words", [
    (mmproj_bytes(), 896, hub.PROJECTOR_COMPATIBLE, "identique"),
    (mmproj_bytes(projection_dim=2048), 896, hub.PROJECTOR_INCOMPATIBLE, "refuserait"),
    (mmproj_bytes(vision=False, audio=True), 896, hub.PROJECTOR_INCOMPATIBLE, "audio seul"),
    (gguf_bytes(1024), 896, hub.PROJECTOR_INCOMPATIBLE, "pas un projecteur"),
    (mmproj_bytes(projection_dim=None), 896, hub.PROJECTOR_UNKNOWN, "non déclarée"),
    (mmproj_bytes(), None, hub.PROJECTOR_UNKNOWN, "non déclarée"),
    (None, 896, hub.PROJECTOR_UNKNOWN, "illisible"),
])
def test_projector_compatibility_follows_the_llama_cpp_rule(body, text_dim, status, words):
    header = gguf_meta.parse_header_prefix(body, len(body), "p") if body else None
    check = hub.check_projector(header, text_dim)
    assert check.status == status and words in check.detail


def test_projector_is_probed_remotely_without_a_token(catalog):
    transport = FakeHub(seer(MMPROJ_F16))
    resolution = resolve("acme/Seer-4B-GGUF", catalog, transport)
    header = asyncio.run(hub.probe_projector(resolution.source, resolution.source.projectors[0], transport=transport))
    assert header is not None and header.projector.projection_dim == 896
    url, headers = transport.requests[-1]
    assert url == f"https://huggingface.co/acme/Seer-4B-GGUF/resolve/{REVISION}/mmproj-F16.gguf"
    assert "authorization" not in {k.lower() for k in headers}


def test_downloader_accepts_a_prefixed_name_for_a_projector_only(catalog):
    from dataclasses import replace

    from bootstrap import downloader
    resolution = resolve("acme/Seer-4B-GGUF:Q4_K_M", catalog, FakeHub(seer(MMPROJ_F16)))
    entry = hub.with_projector(resolution, resolution.source.projectors[0], catalog).entry
    weights, projector = tuple(entry.files)
    assert downloader.build_file_url(entry, projector.name, endpoint="https://huggingface.co").endswith(
        f"/{REVISION}/mmproj-F16.gguf"
    )
    forgeries = [
        (weights, replace(projector, source_path="autre-F16.gguf")),            # pas un projecteur distant
        (weights, replace(projector, name="acme-mmproj-F16.gguf-x.gguf")),     # nom distant pas en suffixe
        (replace(weights, name="x-Seer-4B-Q4_K_M.gguf", source_path="Seer-4B-Q4_K_M.gguf"), projector),
    ]
    for files in forgeries:
        forged = replace(entry, files=catalog_mod.FileSet(files=files))
        target = next(f for f in files if f not in (weights, projector))
        with pytest.raises(downloader.DownloadError, match="refusé dans le dépôt"):
            downloader.build_file_url(forged, target.name, endpoint="https://huggingface.co")


def test_projector_local_name_stays_a_valid_gguf_file_name():
    long_remote = "mmproj-" + "x" * 150 + "-F16.gguf"
    local = hub.projector_local_name("o" * 90 + "/" + "n" * 95, long_remote)
    assert local.endswith("-" + long_remote) and hub._FILE_RE.match(local) and len(local) <= 205
    no_room = "mmproj-" + "x" * 192 + ".gguf"                               # 199 caractères avant .gguf
    assert hub.projector_local_name("a/b", no_room) == no_room
