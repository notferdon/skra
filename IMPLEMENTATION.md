# Skra implementation map

Primary source locations for the formats and recovery behavior documented in
[FORMAT.md](FORMAT.md) and [RECOVERY.md](RECOVERY.md).

| Area | Primary sources |
| --- | --- |
| Frame envelope, CRC, versioning | `wal.go`: `encodeFrameVersion`, `decodeFrameVersion`, `frameCRC`, `crcTable`, `minimumBody`, `maxFrameBody` |
| Bodies, keyed entries, transitions | `wal.go`: `entry.encode`, `decodeEntry`; `store.go`: `configBody`, `validConfig`, `Begin`, `Reserve`, `Step`, `Finish`, `Release`, `Abort`, `apply`, `replay` |
| Watermark | `watermark.go`: `encodeMark`, `readMark`, `writeMark`, `MarkPolicy`, `VerifiedMarkEnd`; `store.go`: `OpenWithOptions` |
| Open/replay | `store.go`: `Open`, `replay`, `appendRaw`, `syncDirectory`, `mutate`; `inspect.go`: `checkReceipt` |
| Verification | `verify.go`: `ReadWALConfig`, `VerifyWAL`; `cmd/skra/mark.go`: `checkWatermark` |
| Count-window | `window.go`: `NewWindow`, `EncodeEvent`, `Apply`, `windowSession.Replay` |
| Token codecs | `token_codec.go`: `EncodeTokenFeed`, `DecodeTokenFeed`, `EncodeTokenStep`, `DecodeTokenStep`, `EncodeTokensRecord`, `DecodeTokensRecord`, `PrefixHash` |
| Token adapter | `token_adapter.go`: `NewTokenChunkExecutor`, `tokenChunkSession.Execute`, `Replay`, `applyFeed`, `applyStep` |
| Checkpoints | `checkpoint.go`: `ckptRecord.encode`, `decodeCkptRecord`, `wrapCheckpointFile`, `unwrapCheckpointFile`, `RecoverSlot`, `checkCandidate`; `store_checkpoint.go`: `writeCheckpointFile`; `store.go`: `loadCheckpoint` |
| SKLL native | `executor_llama.go`: `LlamaExecutor.Snapshot`, `decodeLlamaCheckpoint`; `native/skra_llama.c`: `skra_seq_state_save`, `skra_seq_state_load` |
