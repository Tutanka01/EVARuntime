# AGENTS.md

Instructions for coding agents working on EVARuntime.

EVARuntime is an OpenAI-compatible inference gateway for private GPU
infrastructure: prompts, model execution, access control and usage logs stay
inside the host organization. It favors boring operations over a platform
stack: FastAPI, SQLite WAL, systemd/launchd, nginx, and `llama.cpp` run as
gateway-owned subprocesses.

## Documentation

- `docs/vision.md`: product direction. `VISION.md` only links to it.
- `docs/architecture.md`, `api.md`, `admin.md`, `deployment.md`,
  `observability.md`: behavior already delivered. When you change an endpoint,
  an environment variable, a default limit, registry semantics or operational
  behavior, update the matching doc in the same change.
- Planned work, known defects and epics live in GitHub Issues. Unresolved
  architectural choices go through an RFC, then an ADR in `docs/decisions/`.
- Never add audit reports, analysis logs or research notes to the repository.
  Keep security and correctness defects explicit in issues, even unscheduled.

## Where things live

Start with `README.md`, `docs/architecture.md`, then `gateway/main.py`,
`proxy.py`, `model_manager.py`, `model_registry.py`.

- `gateway/`: the gateway. Local mode runs backends via `server_manager.py`;
  cluster mode (`cluster/`) delegates to remote `node_agent/` services through
  the shared `model_manager` interface. Both modes keep the same public behavior.
- The model registry (`models.yaml`, `MODELS_CONFIG_PATH`) is operational
  configuration validated by `model_registry.py`, not casual test data.
- `gateway/ops.py` is the only module that knows systemd and launchd.
- `gateway/readiness.py` holds the readiness checks used by `/ready` and
  `doctor`: reuse it, never reimplement them.
- `gateway/bootstrap/runtime_pins.py`: pinned `llama.cpp` release. Change pins
  only with values read from the upstream release.
- `gateway/bootstrap/hub.py`, `gateway/hub_pull.py`: Hugging Face resolution
  and download. No token sent, every Hub field validated, never auto-select a
  third-party GGUF conversion.
- `gateway/advisor/`, `perf_lab.py`, `perf_scheduler.py`, `config_cards.py`:
  they measure and recommend, never write the registry. A config card never
  carries a path, a model id or host identity.
- `install.sh` (root): POSIX `sh`, everything in functions and `main` on the
  last line so a truncated download runs nothing.
- `frontend/`: admin console. `pnpm build` writes the tracked bundle to
  `gateway/static/admin/`: rebuild it in the same change as any `frontend/src`
  edit, and run `node_modules/.bin/tsc --noEmit`.
- `gateway/static/chat/`: user chat page, hand-written, no build. Model output is
  untrusted: `markdown.js` builds DOM nodes, never HTML.

## Commands and CI parity

The `.venv/` directories already exist with `ruff`: use them, do not recreate
them.

```bash
cd gateway && .venv/bin/python -m pytest tests -q && .venv/bin/ruff check .
cd node_agent && .venv/bin/python -m pytest tests -q && .venv/bin/ruff check .
```

- CI runs `ruff check .` per component in addition to pytest: run both before
  calling a change done.
- Never run `gateway/tests` and `node_agent/tests` in one pytest process: both
  use the top-level modules `config` and `main` (see
  `node_agent/tests/conftest.py`).
- CI uses Python 3.11 and the hashed lockfiles; local venvs may differ. To
  reproduce CI:

```bash
uv venv --python 3.11 /tmp/ci
uv pip install --python /tmp/ci/bin/python --require-hashes -r gateway/requirements.lock -r requirements-dev.lock
cd gateway && /tmp/ci/bin/python -m pytest tests -q
```

## Coding rules

- Match the existing style: small FastAPI handlers delegating to focused
  modules, French comments and operational docstrings near French code.
- Async end to end: no blocking subprocess, network or file I/O on request paths.
- Prefer the standard library and existing dependencies.
- Preserve OpenAI-compatible response shapes and error bodies on `/v1/*`.
- A list-typed setting loaded from the environment is annotated
  `str | list[str]` with a `mode="before"` validator (`split_list_setting`). A
  bare `list[str]` is JSON-decoded by pydantic-settings before any validator
  runs, so comma-separated or empty values crash startup.

## Security

- Never commit `.env`, secrets, keys, certificates, databases, logs or runtime
  state; only `.env.example` templates.
- API keys are stored as SHA-256 hashes: never log, persist, echo or return a
  raw key after creation.
- Admin routes stay behind `ADMIN_SECRET` and never leak model paths,
  infrastructure details or usage data to regular users.
- Do not weaken GGUF/mmproj path validation or `ALLOWED_MODEL_DIRS`.
- Never log a `username`, an email or `notes`: log the `id`. Request paths go
  through `main._redact_path()`.
- `DELETE /admin/users/{username}` anonymizes (DEC-001): row kept, personal data
  erased, account disabled, keys revoked, usage kept under a pseudonym.
- Primary threats: SSRF, prompt leakage, key leakage, GPU denial of service.

## Model lifecycle

- Never evict a model serving a request: respect `pin()`/`unpin()` and their
  `finally` blocks. Streams stay pinned until the generator exits, including
  client disconnect and upstream errors.
- Capacity depends on both VRAM budget and ports. Changes to scheduling or
  eviction need tests for queue-full, timeout, active-request and oversized
  models.
- When `ctx_size`, `parallel`, KV cache, quantization or multimodal settings
  change, update `vram_gb` and the docs together.

## Schema migrations

Schema version is `PRAGMA user_version` in `gateway/database.py`; every schema
change is a migration (details in `docs/architecture.md`, « Migrations
versionnées »).

- Append to the end of `MIGRATIONS`; never rewrite a shipped migration.
- `statements` is a tuple of single statements (no `executescript()`, it
  commits); use the `apply` hook for the rest.
- A constraint change needs `_rebuild_table()`. `PRAGMA foreign_keys` is
  toggled by the engine around the whole series, never inside a transaction.

## Tests

- Add tests when touching auth, hashing, quotas, rate limits, request
  normalization, streaming/SSE, registry validation, capacity/eviction/pinning,
  cluster scheduling or protocol, or admin APIs that persist YAML.
- Any change to a route, a request/response model or an error envelope:
  regenerate `docs/openapi.json` with `python scripts/export_openapi.py` in the
  same commit. CI fails on drift, so no Pydantic model may take a default from
  `settings`.
- Deploy scripts: `gateway/deploy/` is the reference, `gateway/deploy-macos/`
  holds only what genuinely diverges. Replicate a fix on both sides or declare
  the divergence in `test_deploy_trees_parity.py`. `smoke_test.sh`,
  `llm-gateway-backup.sh` and `uninstall-lib.sh` have a single source in
  `deploy/`. Never run installers on the host unless asked; test them against a
  fake local server like `test_smoke_test_script.py`.
- Never enumerate `app.routes` directly: since FastAPI 0.141 included routes sit
  behind `_IncludedRouter.original_router`. Walk it recursively.
- A test asserting an absence needs a positive control, or it goes inert
  silently.

## Git hygiene

- Work with the user's existing changes; never revert files you did not touch.
- No broad refactors while fixing narrow behavior.
- Keep caches, logs, databases and virtualenvs out of commits.
- Before finishing, check `git status --short` and report the changed files.
