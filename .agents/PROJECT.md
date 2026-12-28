# Claude Code — Project Rules for dew_flow_sidecar_rust

These rules apply to all code in this repository and override Claude's defaults.

## Project Overview

`bge-sidecar` is the family's inference engine: a single-binary Rust HTTP service over ONNX Runtime
serving BGE-M3 dense + learned-sparse embeddings, BGE-Reranker-v2-M3 rerank scores and tokenization
on the one local GPU. It has no database, no queue, and no knowledge of any .NET repo —
`dew_flow_rag_qln` speaks to it over HTTP with DTOs defined independently on each side (`wire.rs`
here), which is the deliberate shape of a cross-language boundary.

**Read first:** [README.md](../README.md) (build flavors, the memory model, the wedge detector), then
`research/` for the design records.

## Commands

```bash
# Local runs are capped: at most 8 workers (-j 8, --test-threads=8; on a machine with fewer threads,
# use its thread count). CI runs the same commands bare: it is exempt, and 8 would RAISE its 4 vCPUs.

# Lower the priority of the shell first — every cargo process it starts inherits it:
#   PowerShell:  (Get-Process -Id $PID).PriorityClass = 'BelowNormal'
#   Linux/WSL:   renice -n 19 $$

# Build — the execution provider is a COMPILE-TIME feature; pick the machine's flavor
cargo build --release -j 8                                    # AMD on Windows (DirectML, the default)
cargo build --release -j 8 --no-default-features              # CPU only
cargo build --release -j 8 --no-default-features --features cuda   # NVIDIA
# AMD on Linux/WSL (ROCm via MIGraphX): build INSIDE WSL with the separate target dir —
# see README.md; the two OS flavors must never clobber each other's target/.

# Tests (CI runs these per flavor, bare)
cargo test --release --locked -j 8 -- --test-threads=8
cargo test --release --locked -j 8 --no-default-features -- --test-threads=8   # the CPU leg
```

`--locked` always: a lockfile drift is a build failure, not a surprise. `cargo fmt --check` runs in
CI on ubuntu only — see the workflow's own comment before "fixing" that.

## Repository-specific rules

1. **Request paths never panic the process.** Inference runs on `spawn_blocking`; a `JoinError` is a
   bug answered as 500 with the panic payload surfaced (`join_error_text`). Production `.expect()`
   only with the invariant stated inline at the call site.
2. **Locks refuse and heal.** `lock_or_refuse` + wedge policy on the engines (`/health` says
   `wedged`, new requests are refused, never queued behind a stuck forward pass); every recovery
   path calls `clear_poison()` AND logs — the silent `let Ok(..) = lock() else { return }` skip is
   the named anti-pattern (`bookkeeping.rs` carries its incident).
3. **The GPU is shared.** Anything that loads or runs a model competes with the rest of the family —
   the rule is one GPU job at a time: check that the card and the queue are idle, and never hold the card
   across a wait for a person.
   This process is usually the SERVER side of that story, but a test or script that drives it is a GPU job too.
4. **`/health` tells the truth**: wedge state, loaded engines, real limits (`max_body_bytes`,
   `loaded_max_batch`), build provenance hashes. A new failure mode worth seeing gets a field there,
   never only a log line.
5. **The canary guards numbers.** Embedding output is compared against the committed
   `canary-reference.f32le` — a wrong-but-plausible vector is a red check, not a quiet quality drop.
   Touch the canary only when the model or the numeric contract deliberately changes.

## Definition of Done

- [ ] `cargo build --release --locked` and `cargo test --release --locked` green for the flavor(s)
      the change touches; the CPU leg too when the change is not EP-specific.
- [ ] New behaviour has tests beside the code (`#[cfg(test)]`); a fix has a test watched failing.
- [ ] The relevant `research/module_*.md` moved with the code.
