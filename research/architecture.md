# Architecture — dew_flow_sidecar_rust (bge-sidecar)

> The system **as it is**, 2026-08-19. Everything below is in the repository today; what is planned but
> absent is listed in [What does not exist yet](#what-does-not-exist-yet). Open work lives in
> [../todo/](../todo/).

## What this is

A single-binary **HTTP embedding and reranking service** in Rust, serving BGE-M3 on the machine's GPU.
It exists because the .NET side cannot do three things: run ONNX on a local accelerator, produce a
learned-sparse vector, and count tokens with the model's own tokenizer.

The constraint that shapes everything: **the ONNX Runtime execution provider is a compile-time feature,
and the vendor providers may be used but never redistributed.** There is no fat binary that works
everywhere. The customer's machine builds the flavour it needs.

- **Style** — one process, one HTTP surface, one lazily-built model session per shape, guarded by a
  mutex. No database, no queue, no background work.
- **Stack** — Rust, `axum` 0.8 + `tokio`, `fastembed` (vendored with one patch), `ort` (ONNX Runtime),
  `tokenizers`, `tracing`.
- **Execution providers** — DirectML (default feature), CUDA, MIGraphX, CPU. Selected at **build** time;
  `ORT_PROVIDER` only chooses among the ones compiled in.
- **Layout** — **18 modules under `src/`**, none over 800 lines (2026-08-16; it was one 4 744-line
  `main.rs` until then). `main.rs` keeps only the crate docs, the module list, `main`, `build_router`
  and the body-limit middleware. The rest, by job: `config`, `state`, `wedge` (the wedge detector),
  `engine_cache` (`RungCache`), `tokens` (the tokenizer registry), `preflight`, `wire` (request/response
  records), `introspection` (`/health`, `/models`, `/unload` — the routes that only READ),
  `handlers` (`/embed`, `/tokenize`, `/rerank` — the routes that COMPUTE), `inference`,
  `compile_cache` (the MIGraphX cache paths, `CompileWatch` and `CachePathLease`), `bookkeeping`, `canary`,
  `recipes` (test-only: it keeps `build-recipes.json` honest against the manifest),
  `provider`, `vram` (what a build cost on the card, and when that may be attributed to one engine),
  `logging`, `testing` (shared test fixtures) and `test_scratch` (test-only: the named, claimed, `Drop`-removed and
  swept scratch folder every test-created folder comes from). Plus `src/adapters.rs` (DXGI device
  resolution and the per-process memory sample, Windows-only) and `vendor-fastembed/` (a full vendored
  copy carrying one marked patch).
  Visibility is `pub(crate)` throughout: a binary crate has no external API to narrow.

## Containers

```mermaid
graph TD
    subgraph host[".NET side"]
        APPHOST["dew_flow_rag_qln AppHost<br/>launches the executable, not a container"]
        CLIENT["SidecarClient<br/>IEmbedder · ITokenizer"]
    end

    subgraph sidecar["bge-sidecar — one process"]
        HTTP["axum on 127.0.0.1:PORT"]
        STATE["AppState<br/>activity · limits · pinned provider"]
        CACHE["RungCache<br/>one engine per max_length"]
        DUAL["Bgem3DualEmbedding<br/>dense + sparse, ONE forward pass"]
        RERANK["TextRerank<br/>bge-reranker-v2-m3"]
        TOK["tokenizers<br/>bge + qwen, CPU only"]
    end

    ORT["ONNX Runtime + EP<br/>DirectML | CUDA | MIGraphX | CPU"]
    GPU["GPU"]
    MODELS[("MODEL_CACHE_DIR<br/>model weights")]
    LOGS[("logs/{day}/bge-sidecar-…log")]

    APPHOST -->|PORT, MODEL_CACHE_DIR,<br/>EMBED_MAX_LENGTH, MAX_BATCH| HTTP
    CLIENT -->|"POST /embed, /tokenize"| HTTP
    HTTP --> STATE
    STATE --> CACHE
    CACHE --> DUAL
    CACHE --> RERANK
    HTTP --> TOK
    DUAL --> ORT
    RERANK --> ORT
    ORT --> GPU
    DUAL -.loads.-> MODELS
    STATE --> LOGS
```

## The HTTP surface

| Route | Body | Answer |
|---|---|---|
| `GET /health` | — | `status` (`ok` \| `wedged`), activity, `in_flight[]`, `wedged`, requested/compiled/active provider, `provider_ready`, last provider error, exe and runtime-manifest hashes + `provenance_ready`, loaded models, `vram_at_load` (bytes each engine's BUILD allocated, or absent with a reason), `self_check` (the canary's cosine and both thresholds, or `null` before the first build), limits, DXGI adapter |
| `GET /models` | — | one row per model or registered tokenizer: `id`, `name`, `kind` (`dense+sparse` \| `rerank` \| `tokenizer-only`), `dimension` (measured, `null` = unknown), `max_sequence_length`, `tokenizer`, `available` (the engine), `tokenizer_available` (the file) |
| `POST /embed` | `texts[]`, `kind`, `provider?`, `max_length?`, `max_batch?`, `request_id?` | `dense[][]`, `sparse[]`, `dimension`, token accounting, `request_id`, `timings` |
| `POST /rerank` | `query`, `documents[]`, `provider?`, `max_batch?`, `request_id?` | `scores[]` in input order, `request_id`, `timings` |
| `POST /tokenize` | `texts[]`, `model` (any registered tokenizer; `bge` by default) | `token_count[]`, `model`, `available` |
| `POST /unload` | `{}` \| `{embed_max_lengths[], rerank}` | the `/health` body, after dropping engines |

No authentication, no CORS, no protocol versioning. It binds `127.0.0.1` and is a local compute service.

## One embed, end to end

```mermaid
sequenceDiagram
    participant H as .NET host
    participant A as axum handler
    participant B as embed_blocking
    participant M as engine mutex
    participant E as Bgem3DualEmbedding

    H->>A: POST /embed {texts, max_length, request_id}
    A->>B: spawn_blocking
    B->>B: cap_for — a QUERY may not move the loaded cap
    B->>B: token_usage — counted before pin_shape splices ruler rows
    opt provider pins shapes (MIGraphX)
        B->>B: pin_shape — pad to one constant (batch, seq)
    end
    B->>M: lock_or_refuse  ← queue_wait_ms measured HERE; 503 if the holder is wedged
    opt rung not resident
        B->>E: build + canary  ← session_build_ms
    end
    B->>E: embed(texts)  ← inference_ms, settling retries included
    E-->>B: (dense, sparse) zipped per text
    B->>B: mxr cache growth ⇒ compile_cache_grew_mb
    B-->>A: EmbedResponse + timings
    A-->>H: JSON
```

## Cross-cutting concerns

### Timings on the wire

`/embed` and `/rerank` answer with `timings`: `queue_wait_ms`, `session_build_ms`, `inference_ms`,
`compile_cache_grew_mb`. Queue wait is measured **around the engine mutex only** — a request that waited
eight seconds behind another caller's pass and then ran 400 ms used to look, to its caller, like a slow
model. Design record: [PLAN_response_timings.md](PLAN_response_timings.md).

### Token accounting

Truncation here is **silent**: an input longer than `max_length` is cut to a prefix and embedded as
though the prefix were the whole text. So `/embed` returns per-text `token_count` and `truncated`, and
`token_accounting: false` means *not measured* — the caller must not read "no truncation reported" as
"nothing was truncated". Measured on an R9700: real source tokenizes at 2.99–3.50 chars/token, so a host
budgeting 4 chars/token overshoots by ~34 % and loses the tail of every text it fills.

### The wedge detector — the ceiling on this file's one uncancellable wait

An ONNX Runtime forward pass **cannot be cancelled**: it is a C++ call on a thread this process does not
own, and a thread merely *stuck* inside it never panics — so the poison healing, which recovers a mutex a
*panic* poisoned, can never reach it. Until 2026-08-16 nothing else could either: every later `/embed`
queued on `.lock()` forever, `/health` reported the freeze exactly as it reports a healthy multi-minute
build, and the daemon's deliberately infinite sidecar HTTP timeout composed the two into a system-wide
freeze nobody could observe.

The remedy is visibility plus a ceiling, not cancellation:

| Piece | What it does |
|---|---|
| `InFlight` + `InFlightStamp` | The holder stamps *what* it is doing and *since when*, in a mutex of its own — never inside the engine slot, because a holder wedged under that mutex could not be observed through it. RAII, so `?` and panics clear it |
| `lock_or_refuse` | Every engine acquisition. Heals poison as before, waits while the holder is legitimately alive, and **refuses** — `503`, not `500` — once the holder passes its ceiling |
| `/health` `status` / `wedged` / `in_flight[]` | The verdict, the elapsed time, the phase and the activity, all readable while the wedge is happening |
| `spawn_wedge_watchdog` | Says it in the **log**, once per wedge — the party that would otherwise have asked `/health` is the one already blocked |

The ceilings are deliberately generous, because a false "wedged" is expensive in both directions: a
first-ever MIGraphX shape compile is **minutes of correct slowness** (214 s measured), and killing a
process mid-compile is exactly how a corrupt `.mxr` lands in the cache — the 2026-07-31 incident the
canary exists for. So `building` gets 3600 s, `running` 900 s (~1.5× the slowest honest pass on record),
and the process-exit last resort is **opt-in** (`WEDGE_EXIT`) and **off**.

### Provider selection, and what `/health` really says

The provider of the first successful session is **pinned until restart**. `/health` separates four
things that a single `provider` field conflated: what was *requested*, what the binary was *compiled*
with, what is *active*, and the last registration *error*. A provider absent from `compiled_providers`
can never become active however it is configured — the failure is in the build flavour, not the
settings. `exe_sha256` and `runtime_manifest_sha256` exist so a benchmark can prove it measured the same
binary: an installed sidecar older than its commit is invisible to every other field. Both are hashed
**at startup on the blocking pool**, never on the probe path — the first `/health` used to compute them
inline (measured 1.4 s over 67 MB of test binaries; a CUDA install is gigabytes), and `provenance_ready`
is the field that distinguishes "not hashed yet" from "unreadable".

### Shape pinning and the settling retry

Both are worked around one execution provider. MIGraphX recompiles per distinct input shape — measured
~2–4 minutes and ~2.5 GB of on-disk cache each — so `PIN_INPUT_SHAPE` (on by default under MIGraphX)
splices "ruler" rows to force one constant shape. The same provider test gates `embed_settling`: the
first `session.run` on a freshly built MIGraphX session returns a short batch, and the re-run settles
it. Measured 2026-07-28 at `(64, 1024)`: dense returned 80 rows for a 128-row input.

### The engine cache

`RungCache` holds one engine per `max_length`, least-recently-used eviction, capacity from
`EMBED_ENGINE_CACHE_RUNGS` (default **1** — `src/config.rs:95`; this document said 2 until 2026-08-15, and 1 is the value that reproduces the pre-cache behaviour, so the two-rung ladder is opted IN rather than shipped). A Fast lane walks the ladder down and back up, crossing the
boundary twice per pass; before the cache each crossing evicted both engines — ~5.5 minutes per pass,
forever.

**Which cap a request runs at** is decided from `AppState::committed_embed_cap` — an atomic mirror of
that cache's occupancy, written only under the engine lock and read without it. A `query` inherits the
cap this process is COMMITTED to (a resident rung, or the one a build is materialising right now) and
never moves it; a `doc` states its own. Until 2026-08-19 the cap was read from a cell every request
stamped with what it ASKED for, before the lock and before any build — so a request that was then refused
or failed its canary left a cap no engine had been built at, and the next query built it, evicting the
rung the pass was using. The same requested-vs-active conflation the provider fields exist to prevent.

### Logging

`tracing` with two layers: stdout **with** ANSI, and a file **without**, at
`{SIDECAR_LOG_DIR}/{day}/bge-sidecar-device{id}-{HH-mm-ss}-{pid}.log`. UTC throughout, level from
`RUST_LOG`. The contract mirrors the .NET family rule
(`.claude/rules/common/logging-serilog.md`) — same path shape, same file-per-run.

Two rules that are each right meet in this process and had to be reconciled (`src/log_segments.rs`).
**A file per run** is correct because the question asked of a log is almost always "what did THAT run
do". **This process does not restart** — the orchestrator starts it once and it serves until the machine
does not. Together they produce one file growing for months. So a run continues in a `00-00-00` segment
under the next day's folder, same pid and same device id: still one run, which is what keeps it from being
the rolling-by-day sink the rule forbids — that merges DIFFERENT runs, these files belong to ONE.

**Retention owner: this host, at startup.** Day folders older than `SIDECAR_LOG_RETENTION_DAYS` (14,
the family default) are removed once, best effort, and the count is logged. Segments bound any one file;
this bounds the total. A folder whose name is not a valid day is never deleted — the name is checked by
round-tripping it back through the calendar, so `2026-02-30` stays where a string comparison would have
removed it. Nothing else here is swept: the engine and compile caches are keyed by content and evicted by
their own owners.

### Error handling

Handler failures become `ApiError` — a status plus `{ "error": … }`. An unknown tokenizer name is a
`400` **naming every registered one**, rather than a silent answer from the wrong tokenizer, because a
count from the wrong model is worse than no count — and a refusal that lists the alternatives is the
difference between a caller guessing and a caller correcting itself. A *registered* name whose file is
missing is not that error: it answers `200` with `available: false`, because the caller was right and the
deployment is what is incomplete. A poisoned engine mutex is healed by dropping every resident engine and rebuilding.
A **wedged** engine — held past its ceiling by an uncancellable ORT call — is a `503` carrying the
holder's activity and elapsed time, because nothing is wrong with the request and a host that degrades on
`503` while treating `500` as a hard failure can only act on the difference if it is made.

### The verification gate, and the two thresholds

A build that compiles proves nothing about the vectors. `/health.self_check` carries what the canary scored
the last time an engine was built, against **two** bars, because there are two questions:

- `CANARY_MIN_COSINE` = 0.99 decides whether an engine may SERVE. Loose on purpose: it has to tolerate the
  arithmetic difference between execution providers, and refusing a real CUDA build for disagreeing with a
  DirectML-captured reference in the fourth decimal would cost a customer their install.
- `VERIFIED_MIN_COSINE` = 0.999 decides whether a freshly built BINARY is worth trusting — the question the
  compile button asks after a customer's machine has just produced one. A sidecar can be `serving: true,
  verified: false`: it works, and somebody should look at it.

Both bars travel on the wire beside the number, so a reader judges it without this source — the same reason
`in_flight[]` carries `ceiling_seconds` beside `elapsed_seconds`.

**The gap between the bars, measured rather than reasoned about (2026-08-21).** Until this date the looser
serving bar rested on an argument: *providers will disagree slightly, so leave room*. The published v0.1.2 CPU
artefact supplied the first number on the other side of that gap — the same canary text, the same committed
reference vector, a different execution provider:

| build | provider | cosine |
|---|---|---|
| reference / dev build on an R9700 | `dml` | **1.0000004** |
| published CPU artefact, same machine | `cpu` | **0.99999994** |

Two providers, disagreeing in the **eighth** decimal, both far above the 0.999 trust bar. So the 0.99 serving
bar is roughly five orders of magnitude looser than the difference it was set to tolerate — which is the
correct direction for a corruption detector (the garbage it exists to catch scored **0.13**), and now a
measured claim instead of a plausible one.

The other half of the gate is the provider, which `/health` already answers three ways
(`requested_provider`, `active_provider`, `provider_ready`) and which is deliberately NOT copied into
`self_check`: a fact kept in two places is a fact that will eventually disagree with itself. A customer's
DirectML build that silently ran on CPU is caught by reading the pair — the numbers are right and the
hardware is wrong.

The oracle itself is rebuildable here: `--write-canary-reference` (see the README).

### Building a flavour, as data

`build-recipes.json` at the repository root describes what to install and what to run, per platform and per
accelerator, for all four flavours. A FILE rather than an endpoint, because it is needed before any sidecar
exists — the whole distribution story is that the customer's machine builds what it needs. `src/recipes.rs`
is test-only and keeps it honest in both directions: a recipe naming a cargo feature the crate does not
have, and a feature the crate gained that no recipe builds with.

### CI

`.github/workflows/` builds the crate on ubuntu (CPU flavour) and windows (DirectML), runs the tests, and
since 2026-08-19 **checks formatting**: `cargo fmt --package bge-sidecar --check`, ubuntu only. `--package`
so the vendored fastembed fork stays byte-identical to upstream.

The gate was deferred for a year-long-sounding reason that had quietly expired. It was argued that
reformatting would destroy the diff against the sources this crate was carried from — true while the code
was one 4 744-line `main.rs`, and no longer true after the 2026-08-16 split rewrote every file anyway. By
then the drift had also spread from "790 lines of main.rs" to 233 hunks across 19 files. It was applied as
its own mechanical commit, exactly as the deferral asked.

A third job checks the plan lifecycle from the shared rules submodule.

### Agent instructions (the shared rules and the Claude adapter)

The family's shared rules are the `dew_flow_conventions` submodule at `.agents/conventions`, pinned at its
`release`. They are read through its resolver (`.agents/conventions/tools/rules.mjs`), as `AGENTS.md` and
`.agents/conventions/ENTRY.md` say. This repository's own instructions are `.agents/PROJECT.md`, and the root
`CLAUDE.md` is only `@AGENTS.md`. The mount moved there from `.claude/rules/shared` on 2026-11-10 (story 3.R of the
conventions rollout plan). The test-leftovers guard skips `.agents/conventions/` as it skipped `.claude/`, and the
CPU-budget test reads the documented cargo lines from `.agents/PROJECT.md` and `README.md`.

Claude Code gets its rules through the **adapter** in `.claude/`: five hook files, byte-identical to the release's
`settings/hooks`, registered in `.claude/settings.json`, whose permissions are the family template's.
- `load-instructions.mjs` (SessionStart) puts the resolver's every-task rules into the session, or says
  INCOMPLETE, with the restore commands, when the mount is missing.
- `ensure-user-guard.mjs` (SessionStart) installs the user-level subagent-model guard into `~/.claude`.
- `build-flags.mjs` (PreToolUse on Bash/PowerShell) refuses a .NET build without the worker-pool limit; this
  repository has no .NET, so it does not change anything here.
- `subagent-model.mjs` (PreToolUse on Agent/Task) refuses a subagent launch without a model alias.

The hooks are the conventions repository's code, and its own tests cover them. CI's plans job runs `adapter-check`,
which fails when a copy drifts or a registration is missing, and `pin-check`, which fails when the pin lags `release`
(on a pull request it only warns; a push to `main` and the weekly `conventions-pin-schedule` workflow stay strict).
A pin bump recopies the hooks. Dependabot's `gitsubmodule` entry opens the bump pull request when `release` moves, and
`conventions-autobump.yml` enables auto-merge for it when the shared guard (`pin-bump-guard.mjs`) and the required
checks agree; the guard allows only a forward move of the mount to the `release` tip.

## Modules

| Document | Covers |
|---|---|
| [module_inference.md](module_inference.md) | The engines, the cache, shape pinning, the timing spans |
| [module_http_surface.md](module_http_surface.md) | Every route, its wire shape, and what each field promises |
| [module_runtime_preflight.md](module_runtime_preflight.md) | Config, provider resolution, DXGI mapping, startup checks |

## What does not exist yet

- **No metrics endpoint** (no Prometheus, no OpenTelemetry) and no `#[instrument]` spans. Every timing
  is a manual `Instant`.
- **No live GPU telemetry — and `vram_at_load` is not it.** Since 2026-08-19 `/health` reports how many
  bytes each engine's BUILD allocated on the adapter (`vram_at_load`, see
  [PLAN_vram_per_engine.md](PLAN_vram_per_engine.md)); measured on an R9700, the dual embed session costs
  2 175 MB. That is a figure taken ONCE, around session construction, and never re-sampled: a later pass
  that allocates more is invisible to it, and under MIGraphX most of the allocation happens at the first
  kernel launch and is therefore not in the number at all. It is also Windows-only, because DXGI is. What
  still does not exist is a reading of what the card holds RIGHT NOW. `adapter.vram_mb` remains DXGI's
  static capacity sampled once at startup; `mxr_cache_mb` remains disk usage of the compiled-program
  cache, not memory.
- **No queue-depth signal.** Concurrency is implicit in mutex contention, and `/health` deliberately
  uses `try_lock` so it never queues behind model work — which also means it cannot report the depth.
  `in_flight[]` names what *holds* each engine, which is a different question from how many wait.
- **No integration test suite** — testing is inline `#[cfg(test)]` beside what each module tests
  (247 test attributes: 149 inline in the other modules, 47 in `src/test_scratch/` — 9 of them Windows-only and one an
  `#[ignore]`d child process the others start — and 51 in `tests/`: 2 in `local_cpu_budget.rs` and 49 in the
  leftovers guard), with shared fixtures in `src/testing.rs`. Every folder a test creates is a `TestScratch` from
  `src/test_scratch.rs`; `tests/test_leftovers.rs` is the repository-text test that keeps it so (no `std::env::temp_dir()`
  and no hand-built temp path outside the helper), and reads the mounted shared rules, so `build-test` fetches them.
- **No published release artefact yet.** `.github/workflows/release.yml` builds, tests and packages the
  CPU flavour for Windows and Linux on a `v*` tag — with LICENSE, NOTICE, THIRD-PARTY-NOTICES.md and
  build-recipes.json inside every archive — and no tag has been cut, so nothing has been published. Only
  the CPU flavour ever will be: the other three carry a vendor execution provider we may use and never
  redistribute.
- **The RAG console does not render the self-check yet.** The sidecar publishes `self_check`; reading it
  into the runtime panel is `dew_flow_rag_qln`'s half of the verification gate.
