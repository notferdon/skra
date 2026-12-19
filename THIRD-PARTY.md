# Third-party components

The Go code in this tree uses only the standard library (`go.mod` declares no external dependencies). The optional native path (`-tags native`) uses the external components below. **Nothing below is bundled, copied, or vendored in this tree**: the C shim in `native/` calls the public `llama.h` API and contains no `llama.cpp` source.

| Component | Used for | Licence | Pin |
| --- | --- | --- | --- |
| [`llama.cpp`](https://github.com/ggml-org/llama.cpp) (with `ggml`) | `libllama`, `libggml`, `libggml-base`, `libggml-cpu` shared libraries and `include/llama.h` (`cmd/skra-gen -tags native`) | MIT, "Copyright (c) 2023-2026 The ggml authors" (`LICENSE`) | Commit `efa8709c5421c9c9303aeab8e3a30efa5534c118` (2026-12-09); `include/llama.h` SHA-256 `95139e4abb8300c3d2b13b37499a834bf8cf1a3bb00a53b93f133ab48632c8a4` |
| `Qwen/Qwen3-0.6B` | Reference model weights | Apache License 2.0 (Hugging Face model card) | Base model by the Qwen team |
| `bartowski/Qwen_Qwen3-0.6B-GGUF` (`Qwen_Qwen3-0.6B-Q4_K_M.gguf`) | Public GGUF quantization of the base model | Apache 2.0 (inherited from base model; no separate repo licence) | Revision `60b85c0e3d8fe0f6474f406922a26d12aca4550d`; SHA-256 `9acfc1e001311f34b4252001b626f2e466d592a42065f66571bff3790d4e1b14` (484,220,320 bytes, matching repo record) |

- **`llama.cpp` pin caveat:** Commit `efa8709c` is the only commit whose `include/llama.h` is byte-identical to the header this shim was written against. The original working snapshot had no `.git` metadata, so its exact commit remains unknown and other files could differ within that header-equivalent range.
- **Historical model file:** Earlier native measurements used a different `Qwen_Qwen3-0.6B-Q4_K_M.gguf` (SHA-256 `168a5fd6091254189e2594764db1c66dd6b2984f0091f92a86f388bddd1d9bb2`, 484,220,608 bytes). Its origin cannot be re-derived—it is not byte-identical to the `bartowski` file above and its metadata names no source—so it is kept only as a historical reference, and results on it are labelled historical.

## If you redistribute anything

This tree ships no third-party material. If you redistribute a built `libllama`/`libggml*`, include the MIT licence and copyright notice. If you redistribute model weights, include the Apache License 2.0 text and upstream notices. This file records provenance and licences as published; it is not legal advice.
