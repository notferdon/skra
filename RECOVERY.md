# Skra recovery and verification

This document describes the implementation policy surrounding the byte formats
in [FORMAT.md](FORMAT.md). It is deliberately operational rather than normative
wire-format reference.

## Frame transitions

Keyed requests use a publication offset distinct from logical request offset:

- publication offset: zero-based index in the global stream served by
  `Store.Read`;
- logical request offset: count within a generation, including feed-only
  committed pairs.

State transitions:

- BEGIN: keyed prefix only; offset 0. A finished tracked ID starts at its last
  generation + 1; an untracked ID starts at generation floor + 1 (initially 1).
  Active IDs cannot begin. Generation cannot wrap. New IDs consume
  `MaxRequests` capacity.
- RESERVE: keyed prefix plus executor input. Requires active matching
  generation at the next offset, available pending capacity, and executor
  validation. Offset cannot be u64 max. A live byte-identical retry for an
  existing pending reservation succeeds without appending another frame.
  Replay rejects additional RESERVE while pending.
- COMMIT: keyed prefix plus executor output. Requires a pending reservation at
  the same key. Releases one permit and increments request offset. Nonempty
  output receives the next publication offset; empty output still advances
  logical offset.
- FINISH: keyed prefix only. Requires active generation at next offset and no
  pending reservation. Closes the slot.
- RELEASE: v2; keyed prefix only. Requires a finished ID with the same
  generation and next offset as FINISH. Removes the ID and raises the
  generation floor to max(old floor, released generation). The floor applies
  only to fresh, untracked IDs.
- ABORT: v2; keyed prefix only. Requires active ID and pending reservation;
  clears input and returns the permit while retaining offset.
- CKPT: v2; keyed offset is next logical request offset at checkpoint time.
  It never consumes a publication offset.

In memory, publication for a batch is all-or-none and readers see output
locations only after covering sync succeeds. Crash recovery is not all-or-none:
a run of complete surviving frames may be replayed even if an interrupted write
left a partial group. A frame's effect is independent of sync group.

## Torn tails and corruption

1. A zero-byte read at the next header is clean EOF. For a short header,
   available magic, version, kind, and reserved fields are compared; invalid
   available fields are corruption. At 12 or more bytes, length is compared
   against kind minimum and global maximum and available header CRC bytes.
   A valid short header is `io.ErrUnexpectedEOF`.
2. After a valid full header, incomplete B bytes are `io.ErrUnexpectedEOF`.
   Once the body is complete, available trailer bytes are compared; mismatch is
   corruption and a matching incomplete trailer is `io.ErrUnexpectedEOF`.
3. Complete-frame framing, CRC, mixed-version, second-CONFIG, entry, epoch, and
   transition failures fail recovery. A plausible partial tail after a valid
   CONFIG is truncated to the last complete frame and synced after watermark,
   history, and receipt checks; explicit missing-mark consent can also permit
   this. A short frame may remain a torn tail even if available checks pass.

## Open validation

Open or create rejects nil executors and invalid caller configuration. It
requires a regular WAL file, takes the nonblocking exclusive advisory lock, and
starts an executor session.

The sidecar is read and validated before the first WAL frame:

- Clean or incomplete first-frame EOF with a mark fails `ErrWatermark`.
- Without a mark, missing/empty WAL or a strict prefix of the exact v2 CONFIG
  for caller configuration and identity is an interrupted creation and may be
  reinitialized. Other incomplete first frames are `ErrCorrupt` and unchanged.
  A 0-4 byte file containing shared magic is indistinguishable from torn v2
  creation and is reinitialized.
- A corrupt complete first frame or complete non-CONFIG first frame fails.
  Complete CONFIG must have valid bounds and exact agreement with caller
  configuration and identity.
- If no mark exists and bytes remain past CONFIG, replay fails closed with
  `ErrMissingMark` unless `Options.AcceptMissingMark` is set.

At each complete-frame boundary, SHA-256 is compared if the offset equals the
mark end. Frames are decoded, established version checked, entries decoded,
and transitions applied. COMMIT handling depends on executor recovery support;
recovery-capable executors accumulate history and reconstruct slot state.

If allowed to initialize, non-empty receipts are refused, the WAL is truncated,
digest/version reset, and a new v2 CONFIG appended/synced.

Before tail cut or epoch append, a supplied receipt is validated against
recovered log history. Rejection by mark, missing-mark, history or receipt
checks leaves an existing WAL and mark unmodified; failures during or after
initialization/cut/append/recovery may leave changes.

Finalization syncs the directory, fsyncs the WAL and verifies exact size, then
writes a mark. Epoch overflow is checked, and the next EPOCH is appended/synced
before the handle is returned.

## Watermark policy

Before mark write, `Store.writeMark` fsyncs WAL and verifies file size equals
the attested end under the writer lock:

- WAL fsync, size query, or size mismatch poisons the handle (`ErrUnusable`);
  no newer mark is written.
- Later failures creating/writing/syncing/renaming temporary mark or syncing
  directory return error and leave handle usable. The previous mark remains
  until rename.
- If only final directory sync fails, the newer mark is already in place but
  may not be durable.

Once WAL sync and size checks succeed, the writer creates `<wal>.mark.tmp`,
syncs/closes it, renames it over sidecar, and syncs directory.

A mark may lag synced frames. `InspectProven` stops at the verified mark end
by default. Bytes past it are unproven and can be lost or discarded. WAL and
mark should be backed up together; rollback of both older files cannot be
detected without an external anchor.

If mark is absent:

- missing/empty WAL, torn exact v2 CONFIG prefix, and configuration-only WAL
  open without consent;
- any other incomplete first frame is refused;
- bytes past initial CONFIG fail closed with `ErrMissingMark` unless
  `Options.AcceptMissingMark` is set.

A mark not reachable at a complete-frame boundary fails at clean or incomplete
EOF.

## Checkpoints

Checkpoint write order is:

1. write `<name>.tmp`;
2. fsync;
3. atomic rename;
4. fsync checkpoint directory;
5. append CKPT frame and fsync WAL.

Temporary checkpoint/mark/sidecar paths are created with `O_EXCL` after stale
temporary entries are unlinked.

Checkpoint recovery rejects side files with mismatched size, full-file SHA-256,
`SKCF` header, or WAL CONFIG identity. Recovery falls back to older candidates
or WAL replay.

Checkpoint cadence counts logical tokens from the restored checkpoint,
not replay cursor. CKPT frames require WAL v2: checkpointing on v1 is refused
at Open or before writing an explicit checkpoint.

A checkpoint file is read bounded/non-blocking and used only if regular and
within the CKPT size limit (1 GiB). Other files are ignored.

For active slots, candidates are tried newest-to-oldest, `SKCF`, metadata,
cursor/hash/EOG, and backend integrity are verified, then remaining committed
tail tokens are replayed. If no candidate is usable, slots replay from an empty
state.

## Verification and reads

`ReadWALConfig` is lock-free and validates the first-frame envelope/kind, then
returns limits and raw identity.

`VerifyWAL` is lock-free and scans the observed open size. It validates complete-frame
structure, consistent version, entry shape, epoch order, CONFIG, and mark
structure/boundary. It counts complete frames and nonempty COMMITs. It does not
check mark digest or request/executor transitions.

`skra verify` additionally checks the raw prefix SHA-256.
`--format-only` omits digest validation and checks only the structural
`VerifyWAL` rules. No mark prints `watermark=absent` and structural success
establishes no proven durable prefix. Live lock-free scans can observe bytes
ahead of writer sync.

`Store.Read` locates publications using the in-memory index, revalidates the
frame and entry, and returns key/payload. Append failures poison the handle;
disk outcome is unknown and reopen reconciles by replay.

## Scope and limits

Go execution, native inference, filesystem failure behavior, and 32-bit runtime
behavior are not covered by every statement in this document. Token codecs
compare u32 counts after conversion to Go int; 32-bit implementations must
verify bounds separately.
