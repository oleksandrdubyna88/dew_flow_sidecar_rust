# research/

Documentation of the system **as it is** — plus the design records of plans that already shipped.

The test is one question: **does this describe code that exists today?** If yes it lives here. Work
still to be built is tracked as GitHub issues of this repository. The plans kept here are the records of
work that shipped, each with its status `IMPLEMENTED <date>` and its **deviations recorded**.

The [README](../README.md) at the repository root is the operator's document — how to build each
flavour, what the endpoints are, the VRAM arithmetic, the WSL/MIGraphX recipe. This folder holds the
*why* behind the shapes it describes.

## What is here

| Document | What it is |
|---|---|
| [architecture.md](architecture.md) | The whole service: what it is, the container diagram, one embed end to end, the cross-cutting rules, and an explicit list of what does **not** exist yet |
| [module_inference.md](module_inference.md) | Engines, the rung cache, shape pinning, the settling retry, the timing spans — and the measurement behind each |
| [module_http_surface.md](module_http_surface.md) | The five routes, their wire shapes, and the fields that exist to prevent a specific wrong reading |
| [module_runtime_preflight.md](module_runtime_preflight.md) | Config, provider resolution, the DXGI device mapping, startup checks |
| [PLAN_test_leftovers_E4.md](PLAN_test_leftovers_E4.md) | Design record, IMPLEMENTED 2026-10-31 — every folder a test of this crate creates is a `TestScratch` named `<prefix><owner>-sidecar-<what>-<id>`, claimed first by a sibling `.owner`, removed by `Drop` on every unwinding path and, after a kill, collected by the next run of the same user on two keys; the nine `temp_dir()` sites moved (15 tests had leaked on every run); `tests/test_leftovers.rs` keeps it so. Also the record of a Windows `rename` that replaces an empty directory and of an elevated runner whose files are not its caller's |
| [PLAN_sidecar_product.md](PLAN_sidecar_product.md) | Design record, IMPLEMENTED 2026-08-19 — the distribution story: the build recipe as data with a test that keeps it honest against the manifest, the verification gate on the wire (two thresholds, because "may serve" and "is trustworthy" are different questions), the licence position resolved from the artefacts (which found a shipped MPL-2.0 dependency nobody had noticed), a generator for the canary's own oracle, the release workflow for the one flavour that may ship, and an opt-in idle unload. Its phase-4 audit found three of four items already done and the plan text stale |
| [PLAN_vram_per_engine.md](PLAN_vram_per_engine.md) | Design record, IMPLEMENTED 2026-08-19 — how much of the card each engine's BUILD took, published only when it was attributable to that build alone (2 175 MB for the dual embed session, measured on an R9700; teardown returned 2 183 MB). Also the record of a plan whose own wire-compatibility claim was refuted by reading the consumer before writing a line |
| [PLAN_reliability_tail.md](PLAN_reliability_tail.md) | Design record, IMPLEMENTED 2026-08-16 — the whole tail of the 24/7 audit, eight items, each with the observation that made it a defect. Also the record of a plan whose own line references decayed against its own work twice, and what that cost |
| [PLAN_tokenizer_registry.md](PLAN_tokenizer_registry.md) | Design record, IMPLEMENTED 2026-08-16 — tokenizers as a startup-built registry, and `GET /models` |
| [PLAN_response_timings.md](PLAN_response_timings.md) | Design record, IMPLEMENTED 2026-08-15 — `timings` and `request_id` on `/embed` and `/rerank` |

## Sibling repositories

Citations across repositories are written as **paths, not links** — a relative link that resolves on one
machine is worse than a citation that names its source.

- `dew_flow_rag_qln` — the product that drives the build and consumes the vectors (private)
- `dew_flow_mcp` — the tool surface those vectors eventually answer through (public)
- `dew_flow_benchmark` — the measurement harness the response timings were added for
