# Skra v0.1.0

Skra is a single-node Go write-ahead-log execution core. The append-only WAL is the durable truth; executor state is a rebuildable cache. Module path: `github.com/notferdon/skra`.

**v0.1.0 is a pre-1.0 release.** The Go API and the CLIs are subject to change in any release, including incompatible changes, and no compatibility promise is made yet. The on-disk formats are specified in [`FORMAT.md`](FORMAT.md): `SKRA` v1/v2, `SKRM` v1, `SKCF` v1, `SKCK`/`SKLL` v2.

## Scope

- `skra`: a pure-Go count-window runner and WAL tools (`run`, `read`, `progress`, `inspect`, `verify`).
- A token-chunk executor and `skra-gen`: durable greedy token generation. The native path (`-tags native`, over an external CPU `llama.cpp`) is **experimental**.
- A WAL with CRC32C frames, an exclusive writer lock and owner epochs; a fsync-before-mark watermark (`<wal>.mark`); proven-prefix reads; consumer receipts; checkpoints as a rebuildable cache; opt-in group commit.
- The guarantees and their limits are in the [README's Contract and Limits table](README.md#contract-and-limits).

Not in this release: new checkpoint policies, `skra run --mark-every`, restructuring of the crash-injection hook, and any supply-chain attestation infrastructure.

## Build

Go 1.22 or newer is required; use an official Go toolchain (a snap-packaged `go` can fail in confined environments).

```sh
git clone --branch v0.1.0 https://github.com/notferdon/skra
cd skra && sha256sum -c MANIFEST.sha256
go build ./... && go vet ./...
```

## Evidence (private; not reproducible from this repository)

This repository contains runtime source, documentation, build checks and license, but no tests. The verification suite and its logs remain private.

- The full private suite passed on the exact tagged v0.1.0 tree, on Go 1.22.12 and Go 1.23: tests, `-race`, independent Python spec checks and a 5,396-case process-death and simulated-power-loss run with zero failures. It is a deterministic disk model and process death, not real hardware power loss.
- One bounded exploratory physical power cut passed on one Windows 10 / WSL2 system with the window executor, on an earlier build. Its summary is private. It is not a general durability claim.
- Native: build, vet and the real-model suites passed on one CPU host against `llama.cpp` commit `efa8709c5421c9c9303aeab8e3a30efa5534c118`, on two model files, and the native shim was run under AddressSanitizer and UndefinedBehaviorSanitizer with no reports. These were run on earlier builds; the native code has not changed since, apart from one diagnostic string in the non-native stub.
- GitHub Actions passed manifest verification, pure-Go build and vet with Go 1.22 and 1.23 for v0.1.0 ([run 50495215482](https://github.com/notferdon/skra/actions/runs/50495215482)). CI runs no tests.

## Known limits

- Real hardware power loss is verified only by the single trial above. No claim is made about other storage, kernels or firmware.
- Native inference is experimental: one CPU host, greedy decoding, `n_ctx <= 512`, at most two slots. The original `llama.cpp` working snapshot's own commit is unknown; only its public header is proven equivalent to the pinned commit's. Earlier timing and evaluation measurements were not re-run.
- Two limits are documented by decision: `Open` re-initialises an empty file or a strict byte-exact prefix of the caller's exact v2 `CONFIG` frame as an interrupted creation (any other incomplete first frame is refused and left unchanged), and a history truncated into an exact `CONFIG` prefix with a lost mark is indistinguishable from a torn creation.
- `skra.FaultHook` is crash-injection tooling for the verification harness and is not supported API.

## Third-party

Nothing third-party is bundled. `llama.cpp` (MIT) and `Qwen/Qwen3-0.6B` (Apache License 2.0) are external, and the model file is obtained separately; see [`THIRD-PARTY.md`](THIRD-PARTY.md). An earlier model file of unknown origin was used only for historical measurements and is not part of the reproducible setup.
