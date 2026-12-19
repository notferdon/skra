# Skra on-disk formats

Normative format reference for Skra WAL frame versions 1 and 2, `<wal>.mark`
v1, payloads, and checkpoint formats. Ranges are zero-based and half-open;
multibyte fields are little-endian unless stated. Digests are byte arrays in
digest order.

Operational/recovery policy: [RECOVERY.md](RECOVERY.md). Source locations:
[IMPLEMENTATION.md](IMPLEMENTATION.md).

## WAL envelope

| Range | Bytes | Contents |
| --- | ---: | --- |
| [0,4) | 4 | ASCII `SKRA` |
| [4,5) | 1 | WAL version: 1 or 2 |
| [5,6) | 1 | Frame kind |
| [6,8) | 2 | Reserved, zero |
| [8,12) | 4 | Body length `B` u32 |
| [12,16) | 4 | CRC32C of [0,12), u32 |
| [16,16+B) | B | Body |
| [16+B,20+B) | 4 | CRC32C of [0,16+B), u32 |

CRC32C: Castagnoli, reflected polynomial `0x82f63b78`, initial/final XOR
`0xffffffff`; CRC of `123456789` is `0xe3069283`. No padding. `B <= 65625`;
minimum bodies are 5 (CONFIG), 8 (EPOCH), and 26 (keyed entries).

New WALs use v2. A CONFIG fixes the version for following complete frames;
mixed versions are rejected. Appending v1 preserves v1. Kinds 7-9 require v2.

### CONFIG

First and once: `MaxRequests` u16 [0,2), `MaxPending` u16 [2,4), identity
[4,B). Identity is 1-128 printable ASCII bytes (`0x21..0x7e`). Valid body size
is 5-132 and `1 <= MaxPending <= MaxRequests <= 64`. Reopen requires exact
agreement with caller limits and identity.

### EPOCH

Exactly u64 [0,8). Initial in-memory epoch is zero; each EPOCH increments it
without overflow. Keyed entries require the current nonzero epoch.

### Keyed entry prefix

CONFIG and EPOCH are exceptions; remaining kinds use (`L` = ID byte count):

| Range | Bytes | Contents |
| --- | ---: | --- |
| [0,8) | 8 | Owner epoch u64 |
| [8,9) | 1 | `L` u8, 1-64 |
| [9,9+L) | L | ID, `[A-Za-z0-9._-]` |
| [9+L,17+L) | 8 | Nonzero generation u64 |
| [17+L,25+L) | 8 | Logical request offset u64 |
| [25+L,B) | 0-65536 | Kind-specific data |

Only RESERVE, COMMIT, and CKPT allow a suffix.

| Kind | Name | Body |
| ---: | --- | --- |
| 1 | CONFIG | Limits and identity. |
| 2 | EPOCH | New epoch u64. |
| 3 | BEGIN | Keyed prefix only. |
| 4 | RESERVE | Prefix plus executor input. |
| 5 | COMMIT | Prefix plus executor output. |
| 6 | FINISH | Keyed prefix only. |
| 7 | RELEASE | Prefix only; v2. |
| 8 | ABORT | Prefix only; v2. |
| 9 | CKPT | Prefix plus checkpoint descriptor; v2. |

Publication offset is the record index in `Store.Read`; logical request offset
is per-generation and counts feed-only committed pairs.

## `<wal>.mark`

Exactly 52 bytes:

| Range | Bytes | Contents |
| --- | ---: | --- |
| [0,4) | 4 | ASCII `SKRM` |
| [4,5) | 1 | Version `01` |
| [5,8) | 3 | Zero |
| [8,16) | 8 | End `E` u64, <= `2^62` inclusive |
| [16,48) | 32 | SHA-256 of WAL [0,E) |
| [48,52) | 4 | CRC32C of [0,48), u32 |

The mark is conservative attestation of a WAL prefix, not hardware-durability
proof. See [RECOVERY.md](RECOVERY.md) for missing-mark and replay policy.

## Executor payloads

### Count-window

Identity: ASCII `count-window/v1/EVENTS/KEYS`, decimal 1-1024 `EVENTS` and 1-64
`KEYS`. RESERVE suffix: u8 key length `K`, `K` key bytes using the ID alphabet,
then signed i64 (two's-complement). Size is exactly `K+9`; values range
-10^12..10^12.

Completed windows emit compact Go JSON with members `events`, then `totals`;
the key-sorted array objects have `key`, `count`, `sum`. Replay recomputes and
compares output bytes exactly; incomplete-window commits have no payload.

### Tokens

Token and position values are i32; encodings reject negative IDs/start positions.

| Payload | Layout |
| --- | --- |
| RESERVE FEED | `[0,1) 01`; `[1,5) N u32`; `[5,5+4N)` N i32 IDs. Size `5+4N`, N 1-16382. |
| RESERVE STEP | `[0,1) 02`; `[1,5) max u32 1-16373`; exactly 5 bytes. |
| COMMIT FEED | Empty payload. |
| COMMIT STEP | `[0,1) 02`; `[1,2) flags`; `[2,6) start i32`; `[6,10) N u32`; `[10,10+4N)` N i32 IDs; `[10+4N,42+4N)` 32-byte prefix hash. Size `42+4N`, N 1-16373. |

COMMIT STEP flags: bit 0 EOG, other bits zero. Its prefix hash is SHA-256 over
all committed logical prompt/generated IDs including this output, with exactly
four little-endian bytes/token and no other fields.

## Checkpoints

CKPT payload:

| Range | Bytes | Contents |
| --- | ---: | --- |
| [0,1) | 1 | Descriptor version `01` |
| [1,9) | 8 | Checkpoint file size u64 |
| [9,41) | 32 | SHA-256 of complete checkpoint file |
| [41,42) | 1 | Filename length N u8, 1-200 |
| [42,42+N) | N | ASCII basename `[A-Za-z0-9._-]`, no leading dot or slash |
| [42+N,44+N) | 2 | Metadata count M u16 |
| [44+N,44+N+M) | M | Executor metadata |

Files live in `<full WAL path>.ckpt/`, named
`<ID>-g<GENERATION>-o<NEXT_OFFSET>-<first 8 SHA-256 bytes hex>.ckpt`.

Token-chunk metadata is exactly 38 bytes: version `01` [0,1); logical count N
u32 [1,5), N>0; prefix hash [5,37); EOG u8 [37,38), 0 or 1.

### `SKCF` v1

| Range | Bytes | Contents |
| --- | ---: | --- |
| [0,4) | 4 | ASCII `SKCF` |
| [4,5) | 1 | Wrapper version `01` |
| [5,6) | 1 | Identity length I u8 |
| [6,6+I) | I | WAL CONFIG identity |
| [6+I,end) | var | `SKCK` v2 or `SKLL` v2 snapshot |

### `SKCK` v2

| Range | Bytes | Contents |
| --- | ---: | --- |
| [0,4) | 4 | `SKCK` |
| [4,8) | 4 | Format version 2 u32 |
| [8,12) | 4 | KV cursor C u32 |
| [12,44) | 32 | Prefix hash over C KV tokens |
| [44,52) | 8 | `batchHistory` u64 |
| [52,52+4C) | 4C | C i32 token IDs |
| [52+4C,56+4C) | 4 | CRC32C over preceding bytes |

C is logical token count - 1. `batchHistory` becomes
`batchHistory*31 + uint64(batchLen)` for every Feed and Step.

### `SKLL` v2

| Range | Bytes | Contents |
| --- | ---: | --- |
| [0,4) | 4 | `SKLL` |
| [4,8) | 4 | Format version 2 u32 |
| [8,12) | 4 | KV cursor C u32 |
| [12,44) | 32 | Prefix hash over C KV tokens |
| [44,46) | 2 | Identity length I u16, >0 |
| [46,46+I) | I | Executor identity ASCII |
| [46+I,46+I+4C) | 4C | C i32 token IDs |
| [46+I+4C,54+I+4C) | 8 | State length S u64 |
| [54+I+4C,54+I+4C+S) | S | Opaque llama.cpp KV state |
| [54+I+4C+S,58+I+4C+S) | 4 | CRC32C over preceding bytes |

Identity ASCII bytes use `llama/v1/<48-hex>` and hash the model SHA-256,
llama.cpp version, and configuration fields (`n_ctx`, `n_ctx_seq`, `n_seq_max`,
`n_batch`, `n_ubatch`, `kv_unified`, `greedy=0`); exact construction is in the
implementation.
