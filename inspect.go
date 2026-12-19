//go:build linux

package skra

import (
	"bufio"
	"bytes"
	"crypto/sha256"
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"sort"
	"strconv"
	"strings"
	"syscall"
)

// RequestState is the lifecycle state of one tracked request ID, as derived
// by InspectWAL from the log's BEGIN/RESERVE/COMMIT/ABORT/FINISH frames.
type RequestState struct {
	ID string
	Progress
	Checkpoints int // CKPT records of the current generation
}

// Inspection is a read-only view of a WAL produced by InspectWAL.
type Inspection struct {
	Config           Config
	Identity         string // executor identity from the configuration frame
	Version          uint8  // WAL format version
	Epoch            uint64
	Frames           uint64
	CompleteBytes    int64
	TornTailBytes    int64
	Watermark        string // "absent" or "ok"
	WatermarkEnd     int64  // bytes covered by the mark (0 when absent)
	WriterLock       string // "held", "free" or "unknown" (from /proc/locks; never takes a lock)
	GenerationFloor  uint64
	Requests         []RequestState // tracked IDs, sorted by ID
	Records          []Record       // published records in offset order
	CommittedRecords uint64         // == len(Records); also the next publication offset

	// Durability proof. The proven prefix is the bytes a
	// valid watermark covers whose digest matches WAL[0, end): those frames
	// were fsynced when the mark was written. Complete frames after it may
	// never have been fsynced (a live writer between write and fsync or before
	// its next mark refresh, or a dead owner's page-cache tail).
	ProvenBytes     int64  // == WatermarkEnd when the mark is ok; 0 when absent
	ProvenRecords   uint64 // records whose frames end within ProvenBytes
	UnprovenFrames  uint64 // complete frames after ProvenBytes
	UnprovenRecords uint64 // records among them
	// ProvenView is true for InspectProven: Records, CommittedRecords,
	// Requests, Epoch and GenerationFloor then describe the proven prefix only
	// (Frames, CompleteBytes and TornTailBytes still describe the file).
	ProvenView bool
}

// ErrUnprovenTail reports a consumer request (an offset or receipt) that
// points into complete frames beyond the proven (watermarked) prefix. They
// may never have been fsynced. Recover by opening the WAL as its writer (Open
// adopts the tail, fsyncs it and re-marks it under the lock), or opt in to
// reading the diagnostic view explicitly.
var ErrUnprovenTail = errors.New("skra: request points beyond the proven (watermarked) prefix")

// UnprovenNotice describes the unproven tail, or "" when there is none.
func (in Inspection) UnprovenNotice() string {
	if in.UnprovenFrames == 0 {
		return ""
	}
	return fmt.Sprintf("unproven tail: %d complete frame(s) (%d record(s)) after the watermark at byte %d may never have been fsynced",
		in.UnprovenFrames, in.UnprovenRecords, in.ProvenBytes)
}

// InspectProven is the consumer view of InspectWAL: it stops at the proven
// prefix (a valid mark whose digest matches). Consumer-facing paths (read,
// progress, backfill, receipt validation) use it by default; InspectWAL stays
// the diagnostic view that shows every complete frame. Without a mark nothing
// is proven. All of InspectWAL's checks still run over the whole file.
func InspectProven(path string) (Inspection, error) {
	return inspectWAL(path, true)
}

// InspectWAL reads a WAL without taking the writer lock, opening an executor,
// repairing a torn tail, bumping the epoch, or writing the watermark. Nothing
// on disk is modified. It checks framing, CRCs, version consistency, owner
// epochs, the request lifecycle (begin/reserve/commit/abort/finish/release
// order and keys), and the committed watermark, and fails closed with the
// same error classes Open would use for those conditions: a lifecycle or
// capacity violation is ErrCorrupt (the cause is in the message), as in Open.
//
// It does NOT re-execute the executor, so it does not re-verify output bytes
// the way Open's replay does. A torn tail is reported, not cut.
//
// While a writer holds the WAL, the file can contain complete frames whose
// fsync has not returned yet; InspectWAL may report them. WriterLock reports
// "held" in that case. For a definitive view inspect a closed WAL or a copy.
func InspectWAL(path string) (Inspection, error) {
	return inspectWAL(path, false)
}

type inspectSnap struct {
	taken           bool
	records, frames uint64
	epoch, floor    uint64
	requests        []RequestState
}

// The request-lifecycle validation in inspectWAL intentionally mirrors the
// rules in Store.apply (store.go). A rule added there must be added here too;
// InspectWAL must reject exactly what Open rejects, plus it reports extra
// read-only diagnostics such as writerLockState.
func inspectWAL(path string, proven bool) (Inspection, error) {
	var in Inspection
	mark, err := readMark(path + markSuffix)
	if err != nil {
		return in, err
	}
	file, info, err := openWAL(path)
	if err != nil {
		return in, err
	}
	defer file.Close()
	in.WriterLock = writerLockState(info)
	size := info.Size()
	reader := bufio.NewReader(io.NewSectionReader(file, 0, size))

	version, kind, body, width, err := decodeFrameVersion(reader)
	if err == io.EOF || err == io.ErrUnexpectedEOF {
		if mark != nil {
			return in, fmt.Errorf("%w: configuration frame missing below watermark %d", ErrWatermark, mark.end)
		}
		return in, fmt.Errorf("%w: missing or incomplete configuration", ErrCorrupt)
	}
	if err != nil {
		return in, err
	}
	if kind != frameConfig || len(body) < 5 {
		return in, fmt.Errorf("%w: expected configuration", ErrCorrupt)
	}
	in.Version = version
	in.Config = Config{MaxRequests: binary.LittleEndian.Uint16(body[:2]), MaxPending: binary.LittleEndian.Uint16(body[2:4])}
	in.Identity = string(body[4:])
	if !validConfig(in.Config, in.Identity) {
		return in, fmt.Errorf("%w: invalid configuration", ErrCorrupt)
	}
	in.Watermark = "absent"
	if mark != nil {
		in.Watermark = "ok"
		in.WatermarkEnd = mark.end
	}

	digest := sha256.New()
	digest.Write(encodeFrameVersion(version, kind, body))
	in.Frames = 1
	in.CompleteBytes = int64(width)
	matched := mark == nil
	type reqState struct {
		Progress
		ckpts int
	}
	requests := map[string]*reqState{}
	listRequests := func() []RequestState {
		out := make([]RequestState, 0, len(requests))
		for id, r := range requests {
			out = append(out, RequestState{ID: id, Progress: r.Progress, Checkpoints: r.ckpts})
		}
		sort.Slice(out, func(i, j int) bool { return out[i].ID < out[j].ID })
		return out
	}
	// snap is the state at the proven boundary (the mark's end). Without a
	// mark nothing is proven: the snapshot stays empty (taken=false).
	var snap inspectSnap
	checkMark := func() error {
		if mark != nil && in.CompleteBytes == mark.end {
			if !bytes.Equal(digest.Sum(nil), mark.digest) {
				return fmt.Errorf("%w: prefix digest differs at byte %d", ErrWatermark, in.CompleteBytes)
			}
			matched = true
			if !snap.taken {
				snap = inspectSnap{taken: true, records: uint64(len(in.Records)), frames: in.Frames,
					epoch: in.Epoch, floor: in.GenerationFloor, requests: listRequests()}
			}
		}
		return nil
	}
	var pending uint16

	for in.CompleteBytes < size {
		if err := checkMark(); err != nil {
			return in, err
		}
		frameVersion, kind, body, width, err := decodeFrameVersion(reader)
		if err == io.EOF || err == io.ErrUnexpectedEOF {
			in.TornTailBytes = size - in.CompleteBytes
			break
		}
		at := in.CompleteBytes
		if err != nil {
			return in, fmt.Errorf("WAL byte %d: %w", at, err)
		}
		if frameVersion != version {
			return in, fmt.Errorf("%w: mixed frame versions at byte %d", ErrCorrupt, at)
		}
		if kind == frameConfig {
			return in, fmt.Errorf("%w: repeated configuration at byte %d", ErrCorrupt, at)
		}
		e, err := decodeEntry(kind, body)
		if err != nil {
			return in, fmt.Errorf("WAL byte %d: %w", at, err)
		}
		seqErr := func() error { return fmt.Errorf("%w at byte %d: %v", ErrCorrupt, at, ErrSequence) }
		if kind == frameEpoch {
			if in.Epoch == math.MaxUint64 || e.epoch != in.Epoch+1 {
				return in, fmt.Errorf("%w: invalid owner epoch at byte %d", ErrCorrupt, at)
			}
			in.Epoch = e.epoch
		} else {
			if e.epoch == 0 || e.epoch != in.Epoch {
				return in, fmt.Errorf("%w: entry epoch mismatch at byte %d", ErrCorrupt, at)
			}
			if !ValidID(e.key.ID) || e.key.Generation == 0 {
				return in, fmt.Errorf("%w: invalid key at byte %d", ErrCorrupt, at)
			}
			if (kind == frameRelease || kind == frameAbort || kind == frameCkpt) && version < walVersion {
				return in, fmt.Errorf("%w: frame type %d in a version %d WAL at byte %d", ErrCorrupt, kind, version, at)
			}
			r := requests[e.key.ID]
			switch kind {
			case frameBegin:
				if e.key.Offset != 0 {
					return in, seqErr()
				}
				if r == nil {
					if in.GenerationFloor == math.MaxUint64 || e.key.Generation != in.GenerationFloor+1 {
						return in, seqErr()
					}
					if len(requests) == int(in.Config.MaxRequests) {
						return in, fmt.Errorf("%w at byte %d: %v", ErrCorrupt, at, ErrCapacity)
					}
					r = &reqState{}
					requests[e.key.ID] = r
				} else if r.Active || e.key.Generation != r.Generation+1 {
					return in, seqErr()
				}
				r.Progress = Progress{Generation: e.key.Generation, Active: true}
				r.ckpts = 0
			case frameRelease:
				if r == nil || r.Active || r.Generation != e.key.Generation || r.NextOffset != e.key.Offset {
					return in, seqErr()
				}
				delete(requests, e.key.ID)
				in.GenerationFloor = max(in.GenerationFloor, r.Generation)
			default:
				if r == nil || !r.Active || r.Generation != e.key.Generation || r.NextOffset != e.key.Offset {
					return in, seqErr()
				}
				switch kind {
				case frameReserve:
					if r.Pending {
						return in, seqErr()
					}
					if pending == in.Config.MaxPending {
						return in, fmt.Errorf("%w at byte %d: %v", ErrCorrupt, at, ErrCapacity)
					}
					r.Pending = true
					pending++
				case frameCommit:
					if !r.Pending {
						return in, seqErr()
					}
					r.Pending = false
					pending--
					r.NextOffset++
					if len(e.data) != 0 {
						in.Records = append(in.Records, Record{Offset: uint64(len(in.Records)), Key: e.key, Data: bytes.Clone(e.data)})
					}
				case frameAbort:
					if !r.Pending {
						return in, seqErr()
					}
					r.Pending = false
					pending--
				case frameFinish:
					if r.Pending {
						return in, seqErr()
					}
					r.Active = false
					r.ckpts = 0
				case frameCkpt:
					if _, err := decodeCkptRecord(e.data); err != nil {
						return in, fmt.Errorf("WAL byte %d: %w", at, err)
					}
					r.ckpts++
				default:
					return in, fmt.Errorf("%w: frame type %d at byte %d", ErrCorrupt, kind, at)
				}
			}
		}
		digest.Write(encodeFrameVersion(version, kind, body))
		in.Frames++
		in.CompleteBytes += int64(width)
	}
	if err := checkMark(); err != nil {
		return in, err
	}
	if !matched {
		return in, fmt.Errorf("%w: valid prefix ends at byte %d, watermark at %d", ErrWatermark, in.CompleteBytes, mark.end)
	}
	in.CommittedRecords = uint64(len(in.Records))
	in.Requests = listRequests()
	if snap.taken {
		in.ProvenBytes = mark.end
	}
	in.ProvenRecords = snap.records
	in.UnprovenFrames = in.Frames - snap.frames
	in.UnprovenRecords = in.CommittedRecords - snap.records
	if proven {
		in.ProvenView = true
		in.Records = in.Records[:snap.records]
		in.CommittedRecords = snap.records
		in.Requests = snap.requests
		in.Epoch, in.GenerationFloor = snap.epoch, snap.floor
	}
	return in, nil
}

// Request returns the tracked state of id, or ErrSequence if the log does not
// track it (never begun, or released), matching Store.Progress.
func (in Inspection) Request(id string) (RequestState, error) {
	i := sort.Search(len(in.Requests), func(i int) bool { return in.Requests[i].ID >= id })
	if i < len(in.Requests) && in.Requests[i].ID == id {
		return in.Requests[i], nil
	}
	return RequestState{}, ErrSequence
}

// ErrConsumerAhead reports a consumer whose persisted next offset lies beyond
// the log's committed records: outputs it already holds are no longer in the
// log (for example after a storage loss). Do not serve or append.
var ErrConsumerAhead = errors.New("skra: consumer ahead of log")

// CheckConsumerOffset returns ErrConsumerAhead when from > committed.
// from == committed is valid (nothing new yet).
func CheckConsumerOffset(from, committed uint64) error {
	if from > committed {
		return fmt.Errorf("%w: consumer_from=%d committed_records=%d first_missing=%d", ErrConsumerAhead, from, committed, committed)
	}
	return nil
}

// writerLockState reports whether some process holds a flock on the WAL's
// inode, by reading /proc/locks. It never takes a lock itself (taking even a
// shared lock could make a starting writer's nonblocking exclusive lock fail).
func writerLockState(info os.FileInfo) string {
	st, ok := info.Sys().(*syscall.Stat_t)
	if !ok {
		return "unknown"
	}
	raw, err := os.ReadFile("/proc/locks")
	if err != nil {
		return "unknown"
	}
	// Decode st.Dev the way <sys/sysmacros.h>'s major()/minor() do:
	// major = bits 8-19 and 32-43; minor = bits 0-7 and 20-31.
	// The shifts and masks below implement those two macros verbatim.
	dev := uint64(st.Dev)
	major := (dev>>8)&0xfff | (dev>>32)&^uint64(0xfff)
	minor := dev&0xff | (dev>>12)&^uint64(0xff)
	return lockStateFromProcLocks(string(raw), major, minor, st.Ino)
}

func lockStateFromProcLocks(raw string, major, minor, ino uint64) string {
	for _, line := range strings.Split(raw, "\n") {
		f := strings.Fields(line)
		// "1: FLOCK  ADVISORY  WRITE 1234 103:02:17728607 0 EOF" (major:minor hex).
		// Blocked waiters are listed as "1: -> FLOCK ..." and are skipped: they hold nothing.
		if len(f) < 6 || f[1] != "FLOCK" {
			continue
		}
		parts := strings.Split(f[5], ":")
		if len(parts) != 3 {
			continue
		}
		ma, err1 := strconv.ParseUint(parts[0], 16, 64)
		mi, err2 := strconv.ParseUint(parts[1], 16, 64)
		in, err3 := strconv.ParseUint(parts[2], 10, 64)
		if err1 == nil && err2 == nil && err3 == nil && ma == major && mi == minor && in == ino {
			return "held"
		}
	}
	return "free"
}

// ErrReceiptMismatch reports a consumer receipt whose expected previous record
// (ID, generation or token prefix hash) differs from the log at that offset:
// the log was replaced or regrew a different tail. Do not serve or append.
var ErrReceiptMismatch = errors.New("skra: consumer receipt does not match log")

// Receipt is what a consumer persists after processing records [0, Next) of the
// WAL's published output stream: Next, plus the identity of record Next-1.
//
// Anchoring levels (reported by CheckReceipt):
//   - "unanchored": Next == 0 (no receipt). Nothing is checked.
//   - "offset-only": Next > 0 without PrevID. Refuses Next > committed records;
//     cannot detect a log that was shortened and regrew a different tail.
//   - "receipt": PrevID, PrevGeneration (and for token WALs PrevPrefixHash)
//     must equal record Next-1. PrevPrefixHash anchors that request's token
//     chain up to that record; it does not cover records of other request IDs,
//     so this is not a proof of the whole global transcript.
type Receipt struct {
	Next           uint64
	PrevID         string
	PrevGeneration uint64
	PrevPrefixHash []byte // 32 bytes for token WALs; nil to skip
}

// CheckReceipt validates a consumer receipt against an inspection (taken
// before any mutating Open) and returns the anchoring level.
func (in Inspection) CheckReceipt(r Receipt) (string, error) {
	hasPrev := r.PrevID != "" || r.PrevGeneration != 0 || r.PrevPrefixHash != nil
	if r.Next == 0 {
		if hasPrev {
			return "", fmt.Errorf("%w: receipt names a previous record but its next offset is 0", ErrInvalid)
		}
		return "unanchored", nil
	}
	if in.ProvenView && r.Next > in.CommittedRecords && r.Next <= in.CommittedRecords+in.UnprovenRecords {
		return "", fmt.Errorf("%w: consumer_from=%d proven_records=%d; %s", ErrUnprovenTail, r.Next, in.CommittedRecords, in.UnprovenNotice())
	}
	if err := CheckConsumerOffset(r.Next, in.CommittedRecords); err != nil {
		return "", err
	}
	if !hasPrev {
		return "offset-only", nil
	}
	if err := checkReceiptPrev(r, in.Records[r.Next-1]); err != nil {
		return "", err
	}
	return "receipt", nil
}

// checkReceiptPrev compares a receipt's expected previous record with prev,
// the record at offset r.Next-1 (shared by CheckReceipt and Open).
func checkReceiptPrev(r Receipt, prev Record) error {
	if r.PrevID == "" || r.PrevGeneration == 0 {
		return fmt.Errorf("%w: a receipt needs both the previous record's ID and generation", ErrInvalid)
	}
	if prev.Key.ID != r.PrevID || prev.Key.Generation != r.PrevGeneration {
		return fmt.Errorf("%w: record %d is id=%s generation=%d, receipt expects id=%s generation=%d",
			ErrReceiptMismatch, r.Next-1, prev.Key.ID, prev.Key.Generation, r.PrevID, r.PrevGeneration)
	}
	if r.PrevPrefixHash != nil {
		if len(r.PrevPrefixHash) != 32 {
			return fmt.Errorf("%w: prefix hash must be 32 bytes", ErrInvalid)
		}
		tr, err := DecodeTokensRecord(prev.Data)
		if err != nil {
			return fmt.Errorf("%w: record %d is not a TOKENS record: %v", ErrReceiptMismatch, r.Next-1, err)
		}
		if !bytes.Equal(tr.PrefixHash[:], r.PrevPrefixHash) {
			return fmt.Errorf("%w: record %d prefix hash %x, receipt expects %x",
				ErrReceiptMismatch, r.Next-1, tr.PrefixHash[:], r.PrevPrefixHash)
		}
	}
	return nil
}

// checkReceipt implements Options.Receipt (see there).
func (s *Store) checkReceipt(r Receipt) error {
	if r.Next == 0 {
		return fmt.Errorf("%w: receipt names a previous record but its next offset is 0", ErrInvalid)
	}
	if err := CheckConsumerOffset(r.Next, s.visible); err != nil {
		return err
	}
	if r.PrevID == "" && r.PrevGeneration == 0 && r.PrevPrefixHash == nil {
		return nil
	}
	prev, err := s.Read(r.Next - 1)
	if err != nil {
		return err
	}
	return checkReceiptPrev(r, prev)
}
