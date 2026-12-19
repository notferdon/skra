# Skra

Contract · Commands · Build · Limits · Verification

Skra is a single-node Go write-ahead-log execution core with a pure-Go count-window executor and a token-chunk executor (optional CPU `llama.cpp` via `-tags native`). The append-only WAL (`SKRA` v2) is the durable truth; executor state is rebuildable cache.

This repository is the runtime source only: the Go module, [`FORMAT.md`](FORMAT.md) and `MANIFEST.sha256`. It contains no tests; the verification suite and its evidence are kept privately and are not part of this repository (see [Verification and evidence](#verification-and-evidence)).

On-disk formats: `SKRA` v1/v2, `SKRM` v1, `SKCF` v1, `SKCK`/`SKLL` v2 ([`FORMAT.md`](FORMAT.md)); recovery policy and source locations are in [`RECOVERY.md`](RECOVERY.md) and [`IMPLEMENTATION.md`](IMPLEMENTATION.md). No Go API or CLI compatibility policy has been decided.

## How the pieces fit

The append-only WAL is the only durable truth. Every committed record is a CRC32C frame. A separate 52-byte `.mark` sidecar attests a prefix of those frames (after an explicit `fsync` + size check). Lock-free readers (`InspectProven`, `skra read`, `skra-gen read`) stop at the verified mark. Executor state (count-window or token KV) is pure cache: it is rebuilt from the proven prefix (plus optional `SKCF` checkpoints). Consumer receipts let a reader demand that a specific prefix hash and generation still match before backfill. Repair can only cut an unproven tail; it never rewrites history below the mark.

## Contract and Limits

Committed offsets and bytes are stable once their covering `fsync` returns. Everything past the verified mark is unproven and may be lost or discarded.

| Guarantee | Mechanism | Bound / Failure Mode |
| --- | --- | --- |
| Committed prefix | Append-only CRC32C frames (`SKRA` v1/v2), exclusive `flock` + monotonic epoch, opt-in group commit, `O(1)` offset index | A published record's offset and bytes are stable once its covering `fsync` returned. Delivery to a consumer is at-least-once, not exactly-once. A `Batch` is all-or-none for in-process publication, but a crash may keep only a valid prefix of its frames. A failed write or `fsync` has an unknown outcome: the handle is poisoned and a reopen reconciles by replay |
| fsync-before-mark | Every mark write `fsync`s the WAL and checks exact size under the writer lock | Sync/size failure poisons the handle; previous mark stays intact. The mark is evidence of an attested prefix, not of every synced byte, and gives no hardware `fsync` proof. Bytes past it are unproven and can be lost on a power cut. Back up WAL and mark together; a paired rollback to an older consistent pair is undetectable without an external anchor |
| Missing-mark refusal | `Open` / CLIs refuse any WAL with bytes past `CONFIG` when the mark is absent | By intentional default change, `ErrMissingMark` (exit 4). Creation-only images and a strict prefix of the caller's exact v2 `CONFIG` frame still open; other incomplete first frames fail `ErrCorrupt`. `--accept-missing-mark` overrides this refusal only. A history truncated to an exact `CONFIG` prefix + lost mark is indistinguishable from a torn creation and is re-initialised unless a non-empty receipt is supplied. The mark bounds whole-frame loss; it does not prove its absence |
| Proven-prefix reads | Lock-free readers (`InspectProven`) stop at the verified mark | Past the mark → `ErrUnprovenTail` (exit 9). `--include-unproven` for diagnostics. Readers lag until the next mark |
| Checkpoints & replay | `SKCF` side files accelerate recovery; any mismatch falls back to WAL | Default `ReplayFaithful` (measured on one model and machine; not a general guarantee). `ReplayFast` (`--replay-mode fast`) prints a one-time `skra.FastReplayNotice` divergence notice on stderr. `ReplayExact` requires a recovery-capable executor and `MaxRequests == 1`. Native identity binds model SHA-256, `llama.cpp` version string, and context/batch params. It does **not** bind `--threads`, CPU architecture/ISA, or a pinned `llama.cpp` commit |
| Consumer receipts | `skra-gen --from K --expect-prev-id ID --expect-prev-generation G --expect-prev-hash HEX`: a lock-free pre-check on `InspectProven` is advisory; `Open` re-checks `Options.Receipt` authoritatively under the writer lock before backfilling `[K, end)` | At-least-once for one request's generation: not a global transcript proof or exactly-once delivery. Exit 6 consumer ahead, 8 mismatch, 9 unproven tail |
| Safe repair (private tooling, not in this repository) | `skra-supervisor --repair` needs an exclusive `flock` and a verified mark | Cuts at the offset from the most recent `Open`, checking the lock, verified mark, `n >= E`, and `n <=` file size. Never cuts below the mark or deletes/re-blesses a mark; checkpoints are untouched. `--simulator-unsafe-repair` is test-only fault injection |

`skra-supervisor --repair` trusts the offset reported by the most recent `Open` on that WAL; it does not independently verify that `n` is a frame boundary. A stale or mid-frame `n` may silently drop valid unproven frames (anchored consumers then fail their next receipt check).

Scope and evidence: [Verification and evidence](#verification-and-evidence). Byte formats: [`FORMAT.md`](FORMAT.md).

## Commands

| Command | Purpose | Key Flags |
| --- | --- | --- |
| `skra run` | Pure-Go count-window runner | `--wal` `--window` `--id` `--generation` `--max-requests` `--max-pending` `--input` `--csv` `--resume` `--accept-missing-mark` |
| `skra read` | Lock-free proven-prefix JSONL reader | `--wal` `--from` `--count` `--include-unproven` |
| `skra progress` | Lock-free proven-prefix progress check | `--wal` `--id` `--include-unproven` |
| `skra inspect` | Lock-free diagnostic summary | `--wal` |
| `skra verify` | Framing, CRC32C, epoch, and mark SHA-256 check | `--wal` `--format-only` |
| `skra-gen` | Durable greedy token generation (`-tags native`) | `--model` `--wal` `--id` (`--prompt` \| `--prompt-file` \| `--resume`) `--finish`; see `skra-gen -h` for tuning, checkpoint, replay and receipt flags |
| `skra-gen read` | Lock-free proven-prefix `TOKENS` reader | `--wal` `--model` `--id` `--from` `--expect-prev-id` `--expect-prev-generation` `--expect-prev-hash` `--count` `--include-unproven` |

`--max-requests` and `--max-pending` take 0 (automatic) or 1..64; `--ctx` and `--batch` must fit 32 bits; `--threads` takes 1..2147483647 (values outside these ranges, including ones restored from `<wal>.gen.json`, are usage errors, exit 2). `--replay-mode` takes `faithful`, `fast` or `exact`; `--mark-every` defaults to 8 chunks. In a `-tags native` build, `skra-gen -h` prints the full flag list.

`--format-only` runs `VerifyWAL` only: it checks the configuration frame's limits and the mark's structure, extent and complete-frame boundary but omits the SHA-256 comparison, exiting 1 on failure. Exit 0 does not mean the digest matches, does not prove durability or recoverability, and says nothing about the unproven tail; full `skra verify` is required for the digest check.

`skra verify` on a WAL with no `<wal>.mark` prints `watermark=absent` and exits 0 when the framing is valid. That is a structural check only: without a mark no prefix is proven durable, so it must not be read as evidence that any record survived a crash (see Contract and Limits; readers serve nothing without a mark unless `--include-unproven`).

| Exit | `skra` | `skra-gen` |
| --- | --- | --- |
| 0 | Success | Success (including finished read-only backfill) |
| 1 | `verify --format-only` failure | — |
| 2 | Invalid command or flags | Usage / flag error |
| 3 | Invalid input, `--resume` mismatch, or a WAL path that is not a regular file | Invalid input, prompt I/O, empty prompt, or a WAL path that is not a regular file |
| 4 | Store, WAL, watermark, missing-mark, or sequence error | Store, WAL, watermark, missing-mark, recovery, or native error |
| 5 | Capacity exhausted | Capacity or KV exhaustion |
| 6 | Consumer ahead | Consumer ahead |
| 7 | — | Paused cleanly by `SIGINT`/`SIGTERM` |
| 8 | — | Consumer receipt mismatch |
| 9 | `--from` into unproven tail | `read`: `--from` or receipt into unproven tail |

## Resuming `skra run`

`skra run --resume` continues the latest generation of an ID; a plain `skra run` starts the next generation after a finished one, and is refused (exit 4) while a generation is still active. Resuming needs the **original, unchanged input**, re-fed from the start: committed events are skipped by durable offset and are **not** byte-compared with the input (every line is still parsed, so a malformed line is exit 3), and only a pending reservation is compared byte for byte with the log. Exit 3 means the input does not fit the log: it ends before all durable events were supplied, it differs from the durable reservation, or it holds more events than a finished generation. Asking `--resume` for a generation that is not the latest, or for an ID that has none, is exit 4 (`ErrSequence`).

## Build and Run

Requires Linux and Go 1.22+. Use an official Go toolchain (the tarball from go.dev); a snap-packaged `go` can fail in confined environments.

```sh
# Pure-Go WAL and count-window CLI
go build -o /tmp/skra ./cmd/skra

# Native CPU llama.cpp token CLI
export LLAMA_SRC=/path/to/llama.cpp
export LLAMA_LIB=/path/to/llama.cpp/build/bin
export SKRA_MODEL_PATH=/path/to/Qwen_Qwen3-0.6B-Q4_K_M.gguf
CGO_ENABLED=1 \
  CGO_CFLAGS="-I$LLAMA_SRC/include -I$LLAMA_SRC/ggml/include" \
  CGO_LDFLAGS="-L$LLAMA_LIB -Wl,-rpath,$LLAMA_LIB -lllama -lggml -lggml-base -lggml-cpu" \
  go build -tags native -o /tmp/skra-gen ./cmd/skra-gen
```

Note: `LLAMA_SRC`, `LLAMA_LIB`, and `SKRA_MODEL_PATH` must be exported, not
just set as shell locals. If `LLAMA_SRC` is only local, the cgo build fails
with `fatal error: llama.h: No such file or directory`, which does not mention
the missing environment variable.

### Quickstart (pure Go, this tree only)

```sh
go build -o /tmp/skra ./cmd/skra
printf '%s\n' '{"key":"k","value":1}' '{"key":"k","value":2}' | /tmp/skra run --wal /tmp/demo.wal --window 2,1 --id demo
/tmp/skra read --wal /tmp/demo.wal
/tmp/skra verify --wal /tmp/demo.wal
```

The first command prints `events_accepted=2 outputs_committed=1 epoch=1`. `read` prints one JSONL record, `{"offset":0,"id":"demo","generation":1,"request_offset":1,"data":{"events":2,"totals":[{"key":"k","count":2,"sum":3}]}}`. `verify` prints `epoch=1`, `wal_frames=8`, `committed_records=1`, `committed_offset=0`, `complete_bytes=438`, `torn_tail_bytes=0` and `watermark=ok`. Use a fresh `--wal` path for each run.

- **External artifacts (not bundled):** reference model `Qwen_Qwen3-0.6B-Q4_K_M.gguf` (SHA-256 `168a5fd6091254189e2594764db1c66dd6b2984f0091f92a86f388bddd1d9bb2`; origin cannot be re-derived, see [`THIRD-PARTY.md`](THIRD-PARTY.md)) or the publicly obtainable `bartowski/Qwen_Qwen3-0.6B-GGUF` file (SHA-256 `9acfc1e001311f34b4252001b626f2e466d592a42065f66571bff3790d4e1b14`); local CPU `llama.cpp` build pinned at commit `efa8709c5421c9c9303aeab8e3a30efa5534c118` (see [`THIRD-PARTY.md`](THIRD-PARTY.md)).
- **2026-12-18 native status:** `go build`, `go vet -tags native`, and the real-model suites (`cmd/skra-gen -tags native`, including `TestFinishedResumeBackfillDecodesWithoutExecutor`, and the root `-tags native` package) passed on one CPU host (`-DGGML_NATIVE=OFF`; public `llama.h` byte-identical to the reference header, while the original snapshot's own commit stays unknown) on both model files. Native `skra-gen` is experimental; the earlier timing and evaluation measurements (E1, E2, E3) were **not re-run** and stay historical.
- **Build steps:** see "Build and Run" above.

## What Skra Is Not

- Not an HTTP/OpenAI server, GPU engine, multi-host log, or sampling framework (greedy CPU only; `n_ctx <= 512`, `<= 2` slots measured).
- Not a stable programming interface beyond what this document describes: `skra.FaultHook` (crash injection for private test tooling) is unsynchronized test tooling and unsupported.
- Not physical power-loss certified: process death and simulated power loss were tested privately; real physical power loss is untested as a general guarantee. One bounded exploratory physical power cut (one Windows 10 / WSL2 system, window executor only, an earlier build) passed; its summary is kept privately.
- Not a broadly verified native release: native inference is experimental and was exercised on one CPU host; the native suites were re-run on 2026-12-18 against the pinned `llama.cpp` commit above, but the earlier timing and evaluation measurements were not re-run, and the original snapshot's own commit is unknown.
- Not a benchmark claim: no performance figures are published.

## Verification and evidence

This repository ships no tests, and nothing here lets a reader reproduce the verification. The suite (unit and contract tests, `-race`, process-death and simulated-power-loss sweeps, independent Python spec checks) and its evidence are kept privately.

- The full private suite passed on the exact bytes of this tree, on Go 1.22.12 and Go 1.23: unit and contract tests, `-race`, independent Python spec checks, and a 5,396-case process-death and simulated-power-loss run with zero failures (a deterministic disk model, not real hardware). Native runs and the physical power cut were done on earlier builds; see the limits above.
- `MANIFEST.sha256` lists every file in this repository; check it with `sha256sum -c MANIFEST.sha256`.

## Status and versioning

This is v0.1.0, a pre-1.0 release. The Go API (import path `github.com/notferdon/skra`) and the CLIs are pre-1.0 and subject to change in any release, including incompatible changes; no compatibility promise is made yet. The on-disk formats are specified in [`FORMAT.md`](FORMAT.md), and a format change would be stated in [`RELEASE-NOTES.md`](RELEASE-NOTES.md).

## License

Copyright 2026 Ferdon. Licensed under the Apache License, Version 2.0 — see [`LICENSE`](LICENSE).
