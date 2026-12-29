<div align="center">

<picture>
  <img src="docs/assets/evaruntime-logo.svg" alt="EVARuntime — Sovereign LLM Control Plane" width="760">
</picture>

### Turn shared GPUs into a sovereign, multi-user OpenAI API — with zero wasted VRAM and zero Kubernetes.

[![CI](https://github.com/Tutanka01/EVARuntime/actions/workflows/ci.yml/badge.svg)](https://github.com/Tutanka01/EVARuntime/actions/workflows/ci.yml)
[![License: AGPL-3.0](https://img.shields.io/badge/License-AGPL--3.0-blue.svg)](LICENSE)
[![Platforms](https://img.shields.io/badge/Platforms-Linux%20NVIDIA%20%7C%20macOS%20Apple%20Silicon-black.svg)](#quick-start)
[![API](https://img.shields.io/badge/API-OpenAI%20Compatible-10a37f.svg)](docs/api.md)
[![Tests](https://img.shields.io/badge/Tests-3%2C100%2B%20automated-brightgreen.svg)](.github/workflows/ci.yml)

[Quick Start](#quick-start) · [Why EVARuntime](#why-evaruntime) · [Capabilities](#built-for-real-gpu-operations) · [CLI](#day-to-day-operations) · [Docs](#documentation)

</div>

---

Stop leaving 40 GB of GPU memory hostage to an idle model — and stop deploying a Kubernetes circus just to share a handful of GPUs with your team.

**EVARuntime** is a self-hosted inference control plane for `llama.cpp`. Your apps talk to a standard OpenAI API; EVARuntime handles everything around the engine: **on-demand GGUF loading**, **stream-safe VRAM scheduling**, **idle memory release**, **per-user API keys & 30-day sliding token quotas**, **SHA-256 artifact attestation**, and a **live admin dashboard**. Prompts, weights, keys, and audit logs never leave infrastructure you control.

Built for **research labs, sovereign organizations, and pragmatic platform teams** who share GPUs between inference and other workloads — and want boring, rock-solid operations on bare metal.

![EVARuntime admin dashboard showing live VRAM budget, on-demand model states, and multi-user governance](docs/assets/dashboard-overview.png)

*8 GGUF models registered (~175 GB total), orchestrated inside a 43.6 GB VRAM budget: only the active model occupies GPU memory while the rest stay unloaded and ready on demand.*

---

## Quick Start

Go from a fresh **Linux NVIDIA server** or **Apple Silicon Mac** to a streamed first token in **one command**:

```bash
curl -fsSL https://raw.githubusercontent.com/Tutanka01/EVARuntime/main/install.sh | sh
```

What happens automatically — with full transparency:

- **Preflight before touching anything** — checks platform, NVIDIA driver or Homebrew, `git`, and Python 3.11+. Missing prerequisites are shown with exact commands and confirmed before running.
- **Verified runtime & model** — installs a pinned official `llama.cpp` binary (CUDA on Linux, Metal on macOS, or CPU with `--allow-no-gpu`) verified by size and SHA-256, then recommends and downloads the best GGUF model for your GPU budget after license acceptance and SHA-256 verification.
- **First-token proof before serving** — a model stays disabled until EVARuntime actually streams a real first token from it.
- **Ready-to-run service** — configures native `systemd` (Linux) or `launchd` (macOS), generates secrets silently (never printed), installs the `evaruntime` (`eva`) CLI, creates your first user, and prints your API key (`llmgw-…`) once along with a ready-to-paste streaming `curl`.

> By default, the gateway binds to `127.0.0.1:8000` only. To expose it to your team over HTTPS, follow the [nginx + TLS guide](docs/deployment.md#8-configuration-nginx).

### Try it in the browser

Open `/chat/` on the gateway, paste a user key and start talking. Nothing is stored: the conversation lives in the tab.

### Call it with any OpenAI client

Point your existing `openai` SDK, LangChain, Open WebUI, or IDE coding assistant at EVARuntime — zero code rewrites:

```python
import os
from openai import OpenAI

client = OpenAI(
    base_url=os.environ["OPENAI_BASE_URL"],  # http://127.0.0.1:8000/v1
    api_key=os.environ["OPENAI_API_KEY"],    # user key (llmgw-…), never the admin secret
)

stream = client.chat.completions.create(
    model=os.environ["EVA_MODEL_ID"],        # any model ID from GET /v1/models
    messages=[{"role": "user", "content": "Hello, EVA."}],
    stream=True,
)
for chunk in stream:
    print(chunk.choices[0].delta.content or "", end="", flush=True)
```

If the target model is cold, the first request waits briefly while EVARuntime loads it, then streams normally. See the [API guide](docs/api.md) for `/v1/chat/completions`, `/v1/embeddings`, `/v1/models`, `curl` examples, and error handling.

<details>
<summary>Platform requirements & installer options</summary>

| Platform | Requirements |
| --- | --- |
| **Linux** | `x86_64` or `aarch64`, `systemd`, `sudo`, NVIDIA GPU + driver (prebuilt CUDA runtime requires driver 570+ and glibc 2.39+ / Ubuntu 24.04; CPU evaluation via `--allow-no-gpu`). |
| **macOS** | Apple Silicon (`arm64`), macOS 14+, Homebrew. Run as your normal user, not root. |

Both platforms need outbound HTTPS to `github.com` and `huggingface.co`.

The [installation guide](docs/deployment.md#installation-en-une-commande-recommandée) covers non-interactive flags (`--yes`, `--model`, `--user`, `--allow-no-gpu`), `--dry-run`, inspect-before-run (`curl` → read → `sh`), branch/tag pinning (`--ref`), [manual installation](docs/deployment.md#installation-manuelle-avancée), and [multi-node setup](docs/deployment.md#13-déploiement-multi-nœuds-optionnel--avancé).

</details>

---

## Why EVARuntime?

Running a local model on a laptop is easy. **Serving a catalog of private models to a team on shared GPUs is a completely different problem.**

- Keep models loaded 24/7 and they hijack GPU memory needed for training, experiments, or other models.
- Expose a raw inference server and you have no user keys, no quotas, no audit trail, and no protection against OOM crashes.
- Reach for enterprise serving stacks and suddenly you are maintaining Kubernetes, Helm charts, a proxy layer, a database cluster, and a monitoring stack just to run two GPU boxes.

**EVARuntime fills the missing layer.** `llama.cpp` generates the tokens; EVARuntime owns the entire lifecycle, access control, and observability around it:

```text
UNLOADED ── request ──> LOADING ──> READY ── idle ──> UNLOADING ──> UNLOADED
                           │          │
                           │          └── active streams pin the model (never evicted)
                           └── concurrent requests coalesce into a single load
```

### How EVARuntime compares

| Capability | `llama-server` | Ollama | vLLM | **EVARuntime** |
| --- | :---: | :---: | :---: | :---: |
| On-demand load & idle VRAM release | Router | ✅ | Sleep mode | **✅ Pinned streams + LRU** |
| Coalesced loads & bounded admission queue | — | Queue | — | **✅ VRAM + port budgets** |
| Per-user API keys (hashed), RPM limits & 30-day sliding quotas | — | — | — | **✅ Built-in** |
| Usage ledger & GDPR user anonymization | — | — | — | **✅ Built-in** |
| Fail-closed SHA-256 GGUF attestation when declared | — | — | — | **✅ Built-in (auto-filled)** |
| Admin dashboard + Prometheus + `doctor` preflight | Basic | CLI | Metrics | **✅ All included** |
| Native bare-metal deploy (no Docker / no Kubernetes) | Manual | ✅ | Manual | **✅ 1-command systemd / launchd** |
| High-throughput batched Safetensors serving | — | — | **✅** | 🗺️ Roadmap (`vLLM` backend) |

*(Choosing raw `llama-server` or Ollama is great for single-user workflows; choosing vLLM directly is great for dedicated high-throughput Safetensors clusters. Choose **EVARuntime** when multiple users share finite GPUs and you need explicit control, accountability, and zero platform bloat.)*

---

## Built for Real GPU Operations

### 1. Elastic GPU Memory — Without Dropping a Single Stream
- **True on-demand lifecycle:** models load only when requested and release VRAM automatically once idle.
- **Stream-safe pinning:** active requests — including long SSE streams — hold a hard pin on their backend. Both normal completion and client disconnects release the pin cleanly.
- **Smart contention handling:** concurrent cold-start requests coalesce into one load; tight capacity triggers a bounded wait queue and LRU eviction of inactive models only.
- **Hardware-aware admission:** tracks VRAM budgets, port pools, and UUID-scoped GPU visibility (`CUDA_VISIBLE_DEVICES`) without breaking on shared hosts.

### 2. Sovereign by Default. Ready for Teams & Compliance.
- **100% local-first:** prompts, GGUF weights, keys, and telemetry stay strictly on your own infrastructure.
- **Zero-trust API keys:** user keys are stored exclusively as SHA-256 hashes — never persisted in plaintext, never logged, never echoable after creation.
- **Built-in governance:** per-user sliding-window rate limits, 30-day sliding token quotas, full usage history, and **one-call GDPR anonymization** (`DELETE /admin/users/{username}` erases PII and revokes all keys while keeping pseudonymized usage history intact for billing and audit).
- **Privacy-preserving logs:** prompt contents are never logged, and sensitive request paths are redacted automatically.

### 3. Verifiable Supply Chain & Boring Infrastructure
- **Fail-closed artifact integrity:** validated model directories (`ALLOWED_MODEL_DIRS`) and fail-closed SHA-256 verification before every load whenever a model declares `sha256` (`eva setup` and `eva models pull` write it automatically; `mmproj_sha256` stays mandatory for `vision`). An enabled model without a declared `sha256` is still served, but `/ready` and `eva doctor` report a non-blocking warning.
- **Production observability without a monitoring circus:** built-in admin web dashboard, structural `/ready` vs `/health` probes, `eva doctor` host preflight, first-token smoke test gating upgrades, and zero-dependency Prometheus metrics.
- **Tiny, auditable stack:** **FastAPI + SQLite WAL** (with versioned migrations and automatic pre-migration backups) **+ `llama.cpp` + `systemd` / `launchd`**. No Kubernetes, no Redis, no heavy platform runtime.

### 4. Multi-Node Scaling When You Outgrow One Box
- Need more than one GPU machine? Switch to the Linux orchestrator mode to place models across GPU `node_agent` hosts over a private LAN, monitor live per-GPU VRAM, reconcile cluster state, and automatically fail over when a node goes down. See the [multi-node deployment guide](docs/deployment.md#13-déploiement-multi-nœuds-optionnel--avancé).

---

## Day-to-Day Operations

Everything is operated through a single, predictable CLI (`evaruntime`, short alias `eva`):

```bash
eva status              # service health, /ready, runtime, live VRAM budget, loaded models
eva logs -f             # stream live service logs
eva models list         # approved catalog: what fits your GPU, what is installed
eva models pull <ID>    # license check → verified SHA-256 download → first-token proof → enable
eva models pull Qwen/Qwen3.5-0.8B   # same path for any public Hugging Face repo (org/name[:quant])
eva add-user <name>     # provision a user (then: eva create-key <name>)
eva doctor              # full host, secrets, GPU, runtime, ports & TLS preflight
eva update              # staged upgrade gated by readiness & first-token smoke test
eva runtime update      # update llama.cpp to latest official release (--check to inspect; rollback to revert)
eva uninstall           # cleanly remove the service (--purge removes config/data; never touches models)
```

---

## Documentation

| Topic | Guide |
| --- | --- |
| Architecture, request flow & lifecycle invariants | [docs/architecture.md](docs/architecture.md) |
| OpenAI-compatible routes, streaming & error envelopes | [docs/api.md](docs/api.md) |
| Users, API keys, quotas, models & dashboard | [docs/admin.md](docs/admin.md) |
| Installation, nginx/TLS, upgrades, backups & cluster setup | [docs/deployment.md](docs/deployment.md) |
| Readiness probes, Prometheus metrics & alerts | [docs/observability.md](docs/observability.md) |
| Model registry & environment template | [gateway/models.yaml](gateway/models.yaml) · [gateway/.env.example](gateway/.env.example) |
| Product vision & planned work | [docs/vision.md](docs/vision.md) · [GitHub Issues](https://github.com/Tutanka01/EVARuntime/issues) |

---

## Contributing & License

Bug reports, hardware feedback, and focused pull requests are welcome via [GitHub Issues](https://github.com/Tutanka01/EVARuntime/issues). Please include your platform, reproduction steps, and sanitized logs (never secrets).

Created by **Mohamad El Akhal** at the **Université de Pau et des Pays de l'Adour (UPPA)**.
Released under the [AGPL-3.0](LICENSE) license.
