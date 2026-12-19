// Package skra implements a single-node, prefix-exact write-ahead log with
// rebuildable executor state. The WAL is the truth; window totals, token KV
// state, checkpoints and the read index are derived by replay.
package skra

import (
	"bufio"
	"bytes"
	"crypto/sha256"
	"encoding/binary"
	"errors"
	"fmt"
	"hash"
	"io"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"sync"
)

var (
	// ErrBusy reports that another open Store already holds the advisory flock on the WAL.
	ErrBusy = errors.New("skra: WAL is already open")
	// ErrClosed reports an operation attempted on a Store after Close or on a Batch after Store.Batch returned.
	ErrClosed = errors.New("skra: WAL is closed")
	// ErrUnusable reports that a WAL write, fsync, or committed read failed; the handle is poisoned and MUST be closed and reopened.
	ErrUnusable = errors.New("skra: WAL I/O failed; reopen required")
	// ErrEpoch reports a stale or zero owner epoch; no WAL frame is appended.
	ErrEpoch = errors.New("skra: obsolete or invalid owner epoch")
	// ErrCapacity reports exhausted MaxRequests, MaxPending, publication offset, or executor KV capacity.
	ErrCapacity = errors.New("skra: capacity exhausted")
	// ErrSequence reports an illegal request lifecycle transition (wrong generation, offset, or active/pending state).
	ErrSequence = errors.New("skra: invalid request generation or offset")
	// ErrInvalid reports malformed arguments, IDs, or executor inputs/outputs.
	ErrInvalid = errors.New("skra: invalid input")
	// ErrConfig reports invalid limits/identity or a WAL whose stored CONFIG disagrees with the caller.
	ErrConfig = errors.New("skra: invalid or mismatched WAL configuration")
	// ErrWatermark reports that the WAL's valid prefix ends before, or hashes differently from, <wal>.mark.
	ErrWatermark = errors.New("skra: WAL prefix does not match committed watermark")
	// ErrMissingMark reports a non-creation WAL with no <wal>.mark when Options.AcceptMissingMark is false; it wraps ErrWatermark.
	ErrMissingMark = fmt.Errorf("%w: watermark file missing", ErrWatermark)
)

const (
	maxRequests   = 64
	maxExecutorID = 128
)

// Config fixes the number of distinct IDs in the WAL and the number of
// outstanding input reservations across all requests. Each request can hold one.
type Config struct {
	MaxRequests uint16
	MaxPending  uint16
}

// Key is stable across ownership changes. Offsets start at zero per generation.
type Key struct {
	ID         string
	Generation uint64
	Offset     uint64
}

// Progress reports a tracked request ID's latest generation, next logical
// input offset, and whether it is active or holds a pending reservation.
type Progress struct {
	Generation uint64
	NextOffset uint64
	Active     bool
	Pending    bool
}

// Record is one published non-empty COMMIT output returned by Store.Read and
// InspectWAL. Offset is its zero-based position in the global WAL stream.
type Record struct {
	Offset uint64
	Key    Key
	Data   []byte
}

type request struct {
	Progress
	slot  SlotID
	input []byte
	// Deferred recovery (RecoverySession only), current generation:
	history   []ReplayPair // committed pairs, kept only during the log scan
	ckpts     []ckptRef    // CKPT records seen during the log scan
	lastCkpt  uint64       // logical cursor of the newest checkpoint written or restored
	ckptFiles []string     // checkpoint files this generation still owns, oldest first
}

type ckptRef struct {
	offset uint64
	rec    ckptRecord
}

// Options tunes a Store beyond its durable Config. Options are not written to
// the WAL and may differ between opens.
type Options struct {
	// CheckpointEvery writes a checkpoint for a slot after a commit once its
	// logical cursor has advanced by at least this many tokens since the last
	// checkpoint. 0 disables automatic checkpoints. Needs a RecoverySession.
	CheckpointEvery uint64
	// Replay selects how the logged tail is fed back during recovery. The
	// zero value is ReplayFaithful, the default.
	Replay ReplayMode
	// CheckpointKeep is how many checkpoint files each generation keeps
	// (default 2, so a corrupt newest file can fall back to the previous one).
	CheckpointKeep int
	// AcceptMissingMark lets Open continue on a WAL that holds more than its
	// creation-time content but has no <wal>.mark (a version 1 WAL, or a
	// version 2 WAL whose mark was lost or deleted). Without it Open refuses
	// with ErrMissingMark before any repair, epoch append or mark write,
	// because whole-frame loss at a frame boundary below the lost mark cannot
	// be detected. With it Open calls OnMissingMark and then writes a fresh
	// mark that vouches for the log only as it is now.
	AcceptMissingMark bool
	// OnMissingMark, if non-nil, is called once when Open proceeds on a
	// markless WAL by AcceptMissingMark, before the fresh mark is written.
	// The library writes no warning of its own.
	OnMissingMark func(MissingMark)
	// Receipt, if non-nil with Next > 0, is checked by Open under the writer
	// lock against the recovered log (every complete frame, which Open then
	// fsyncs and marks), after replay and before any torn-tail cut, the
	// watermark write and the epoch append. This is the authoritative receipt
	// check for a writer; a lock-free pre-check on InspectProven can only
	// refuse earlier. Errors: ErrConsumerAhead, ErrReceiptMismatch,
	// ErrInvalid.
	Receipt *Receipt
}

// MissingMark describes a markless WAL that Open accepted by explicit consent.
type MissingMark struct {
	Path    string // WAL path
	Version byte   // frame version of the WAL (1 = legacy)
	Bytes   int64  // WAL size found, before any torn-tail repair
}

// FastReplayNotice is the one-time notice front ends print when a token
// executor resumes with fast replay (the library prints nothing itself).
const FastReplayNotice = "notice: resumed with --replay-mode fast: continuation equality with an uninterrupted run was measured to DIVERGE in this mode (fast feeds the logged tail in large chunks, which changes the numerics); the committed prefix is unaffected; faithful replay is the default"

func resolveReplay(opts Options) (ReplayMode, error) {
	switch opts.Replay {
	case ReplayFaithful, ReplayFast, ReplayExact:
		return opts.Replay, nil
	}
	return 0, fmt.Errorf("%w: unknown replay mode %d", ErrConfig, opts.Replay)
}

type readLoc struct {
	pos  int64
	size int32
}

// Store owns one WAL exclusively via advisory flock and serializes mutations
// under mu while allowing concurrent Read calls. Do not copy a Store by value.
//
// Callers MUST call Close to flush the final watermark, shut down the executor
// session, and release the flock. Any WAL write, fsync, or Read verification
// failure, and any executor rollback failure, poisons the handle with
// ErrUnusable until it is closed and reopened. Mark-write failures after the
// WAL fsync and size check do not poison (see writeMark).
type Store struct {
	fileMu     sync.RWMutex // RLock during Read's ReadAt; Lock only in Close after mu unlocked.
	mu         sync.Mutex   // Serializes writer mutations, replay, watermarks, and failure marking.
	readMu     sync.RWMutex // Leaf lock guarding published reader state (index, pubClosed, pubFailure).
	file       *os.File
	session    Session
	config     Config
	requests   map[string]*request
	nextSlot   uint32 // widened so the last representable SlotID can be allocated
	epoch      uint64
	pending    uint16
	visible    uint64
	index      []readLoc
	end        int64
	failure    error
	closed     bool
	pubFailure error
	pubClosed  bool
	version    byte      // Frame version of this WAL, fixed by its configuration frame.
	floor      uint64    // Highest generation of any released ID; new IDs start above it.
	digest     hash.Hash // SHA-256 of WAL bytes [0, end).
	markPath   string
	opts       Options
	recov      RecoverySession // non-nil: deferred recovery and checkpoints
	ckptDir    string
	recovered  map[string]RecoveryResult
	ckptSkips  uint64 // automatic checkpoints skipped because the file could not be written
	identity   string // executor identity bound into every checkpoint file header
	replayMode ReplayMode
	ckptRefs   map[string]struct{} // checkpoint file names any CKPT record in the log names
	gc         CheckpointGC
	// missingMark is set when replay accepted a markless WAL by AcceptMissingMark.
	missingMark *MissingMark
	// tornTail is set when replay found a plausible torn tail past end; Open
	// cuts it only after every rejection gate has passed.
	tornTail bool
}

func (s *Store) fileSize() int64 {
	info, err := s.file.Stat()
	if err != nil {
		return -1
	}
	return info.Size()
}

// Open creates or replays a WAL and durably establishes the next owner epoch.
// The file's parent directory must already exist.
func Open(path string, config Config, executor Executor) (*Store, error) {
	return OpenWithOptions(path, config, executor, Options{})
}

// OpenWithOptions opens or creates a WAL with checkpoint, replay, missing-mark,
// and receipt options, returning only after the new owner epoch is fsynced.
//
// Open order under the exclusive flock: replay and verify <wal>.mark (refusing
// markless non-creation WALs before any mutation), verify committed histories,
// check Options.Receipt under the lock, cut and fsync a torn tail, fsync the
// WAL and write <wal>.mark, append and fsync the next EPOCH frame, then rebuild
// active slots from their newest valid checkpoint plus logged tail and sweep
// unlogged checkpoint files. Recovery appends only the epoch frame, so a crash
// at any point recovers identically.
//
// On an existing WAL, a rejection by the mark, missing-mark, history or
// receipt check, or an incomplete first frame that is not a prefix of this
// caller's v2 CONFIG frame (ErrCorrupt), leaves the WAL and <wal>.mark
// unmodified (a torn tail is cut only after those checks pass). Other failed Opens may still have mutated
// them: O_CREATE of a new file, a non-empty receipt rejected on a new or
// interrupted-creation file (refused before initialisation, but the created
// file stays), and any failure in or after the tail cut, mark write, epoch
// append or slot recovery (sync errors and executor errors included).
func OpenWithOptions(path string, config Config, executor Executor, opts Options) (_ *Store, retErr error) {
	if executor == nil {
		return nil, ErrConfig
	}
	identity := executor.Identity()
	if !validConfig(config, identity) {
		return nil, ErrConfig
	}
	file, err := os.OpenFile(path, os.O_RDWR|os.O_CREATE, 0600)
	if err != nil {
		return nil, err
	}
	opened := false
	defer func() {
		if !opened {
			_ = file.Close()
		}
	}()
	info, err := file.Stat()
	if err != nil {
		return nil, err
	}
	if !info.Mode().IsRegular() {
		return nil, fmt.Errorf("%w: WAL must be a regular file", ErrInvalid)
	}
	if err := lockFile(file); err != nil {
		return nil, err
	}
	session, err := executor.NewSession(config.MaxRequests)
	if err != nil {
		return nil, fmt.Errorf("executor: %w", err)
	}
	defer func() {
		if !opened {
			// Report a failed executor shutdown alongside the open error. Only
			// a non-nil shutdown error is joined, so the open error itself is
			// returned unchanged (same value) when shutdown succeeds.
			if serr := session.Shutdown(); serr != nil && retErr != nil {
				retErr = errors.Join(retErr, fmt.Errorf("executor shutdown after failed open: %w", serr))
			}
		}
	}()

	store := &Store{
		file: file, session: session, config: config,
		requests: make(map[string]*request, int(config.MaxRequests)),
		version:  walVersion, markPath: path + markSuffix, digest: sha256.New(),
		opts: opts, ckptDir: path + ".ckpt", recovered: make(map[string]RecoveryResult),
		identity: identity,
	}
	store.recov, _ = session.(RecoverySession)
	if opts.CheckpointKeep <= 0 {
		store.opts.CheckpointKeep = 2
	}
	mode, err := resolveReplay(opts)
	if err != nil {
		return nil, err
	}
	store.replayMode = mode
	if mode == ReplayExact && (store.recov == nil || config.MaxRequests != 1) {
		return nil, fmt.Errorf("%w: exact replay needs a recovery-capable executor and MaxRequests 1", ErrConfig)
	}
	if opts.CheckpointEvery > 0 && store.recov == nil {
		return nil, fmt.Errorf("%w: checkpointing needs a recovery-capable executor", ErrConfig)
	}
	r := opts.Receipt // nil unless it names a position or a previous record
	if r != nil && !(r.Next > 0 || r.PrevID != "" || r.PrevGeneration != 0 || r.PrevPrefixHash != nil) {
		r = nil
	}
	// Decide fresh-versus-existing only while holding the lock. A markless file
	// that is empty, or whose bytes are a strict prefix of the exact v2 CONFIG
	// frame for this config and identity, is an interrupted creation and is
	// initialised again; replay refuses any other incomplete first frame with
	// ErrCorrupt before anything is changed.
	err = store.replay(identity)
	if errors.Is(err, errIncompleteConfig) {
		// A new or interrupted-creation file holds no record (visible == 0),
		// so any non-empty receipt is refused before it is initialised.
		if r != nil {
			if err := store.checkReceipt(*r); err != nil {
				return nil, err
			}
		}
		if err := file.Truncate(0); err != nil {
			return nil, err
		}
		store.end, store.digest, store.version = 0, sha256.New(), walVersion
		err = store.append(frameConfig, configBody(config, identity))
	}
	if err != nil {
		return nil, err
	}
	if opts.CheckpointEvery > 0 && store.version < walVersion {
		// CKPT frames need format version 2. Refuse before the tail cut, the
		// mark write or the epoch append so the WAL is left unmodified.
		return nil, fmt.Errorf("%w: checkpointing needs WAL format version %d, this WAL is version %d", ErrConfig, walVersion, store.version)
	}
	if err := syncDirectory(filepath.Dir(path)); err != nil {
		return nil, err
	}
	// Verify every active generation's committed history before anything is
	// appended, so a log that cannot be recovered fails closed unmodified.
	if err := store.verifyActiveHistories(); err != nil {
		return nil, err
	}
	if r != nil {
		if err := store.checkReceipt(*r); err != nil {
			return nil, err
		}
	}
	if store.missingMark != nil && opts.OnMissingMark != nil {
		opts.OnMissingMark(*store.missingMark)
	}
	// Every rejection gate has passed: cut a plausible torn tail back to the
	// last complete frame (never below the mark, checked in replay) so the
	// mark write below finds the file exactly end bytes long.
	if store.tornTail {
		if err := file.Truncate(store.end); err != nil {
			return nil, err
		}
		if err := walSync(file); err != nil {
			return nil, err
		}
		store.tornTail = false
	}
	// Record the verified prefix before this owner appends anything.
	if err := store.writeMark(); err != nil {
		return nil, err
	}
	if store.epoch == math.MaxUint64 {
		return nil, fmt.Errorf("%w: owner epoch exhausted", ErrEpoch)
	}
	if err := store.mutate(entry{kind: frameEpoch, epoch: store.epoch + 1}); err != nil {
		return nil, err
	}
	if store.recov != nil {
		if err := store.recoverSlots(); err != nil {
			return nil, err
		}
		store.sweepCheckpointDir()
	}
	opened = true
	return store, nil
}

func syncDirectory(path string) error {
	dir, err := os.Open(path)
	if err != nil {
		return err
	}
	return errors.Join(dir.Sync(), dir.Close())
}

func configBody(config Config, identity string) []byte {
	body := binary.LittleEndian.AppendUint16(nil, config.MaxRequests)
	body = binary.LittleEndian.AppendUint16(body, config.MaxPending)
	return append(body, identity...)
}

func validConfig(config Config, identity string) bool {
	if config.MaxRequests == 0 || config.MaxRequests > maxRequests ||
		config.MaxPending == 0 || config.MaxPending > config.MaxRequests ||
		len(identity) == 0 || len(identity) > maxExecutorID {
		return false
	}
	for i := 0; i < len(identity); i++ {
		if identity[i] < '!' || identity[i] > '~' {
			return false
		}
	}
	return true
}

// ValidID reports whether id is a valid request ID or window event key:
// 1–64 ASCII letters, digits, '.', '_' or '-'. The CLIs validate --id with it.
func ValidID(id string) bool {
	const alphabet = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-"
	if len(id) == 0 || len(id) > maxID {
		return false
	}
	for i := 0; i < len(id); i++ {
		if !strings.ContainsRune(alphabet, rune(id[i])) {
			return false
		}
	}
	return true
}

// replay reads <wal>.mark before frame 0, validates CONFIG and missing-mark
// consent before mutating anything, and fails closed on corruption or a prefix
// shorter than the mark. It never mutates the file: a plausible torn tail
// (only after the watermark has been matched) is recorded in s.tornTail and
// cut by Open after its rejection gates.
func (s *Store) replay(identity string) error {
	mark, err := readMark(s.markPath)
	if err != nil {
		return err
	}
	reader := bufio.NewReader(s.file)
	version, kind, body, size, err := decodeFrameVersion(reader)
	if err == io.EOF || err == io.ErrUnexpectedEOF {
		if mark != nil {
			return fmt.Errorf("%w: configuration frame missing below watermark %d", ErrWatermark, mark.end)
		}
		if err == io.ErrUnexpectedEOF {
			// Interrupted creation only: every surviving byte must be a
			// prefix of the exact v2 CONFIG frame this caller would write.
			// Anything else (another config or identity, another kind, a
			// damaged body, version 1 from byte 5) is refused unchanged.
			want := encodeFrameVersion(walVersion, frameConfig, configBody(s.config, identity))
			size := s.fileSize()
			if size < 0 || size >= int64(len(want)) {
				return fmt.Errorf("%w: incomplete first frame is not a prefix of this configuration frame", ErrCorrupt)
			}
			got := make([]byte, int(size))
			if _, err := s.file.ReadAt(got, 0); err != nil {
				return err
			}
			if !bytes.Equal(got, want[:size]) {
				return fmt.Errorf("%w: incomplete first frame is not a prefix of this configuration frame", ErrCorrupt)
			}
		}
		return errIncompleteConfig
	}
	if err != nil {
		return err
	}
	if kind != frameConfig {
		return fmt.Errorf("%w: expected configuration", ErrCorrupt)
	}
	config := Config{
		MaxRequests: binary.LittleEndian.Uint16(body),
		MaxPending:  binary.LittleEndian.Uint16(body[2:]),
	}
	if !validConfig(config, string(body[4:])) {
		return fmt.Errorf("%w: invalid configuration", ErrCorrupt)
	}
	if config != s.config || string(body[4:]) != identity {
		return ErrConfig
	}
	if mark == nil {
		// Missing-mark policy, decided under the writer lock and before any
		// truncate, epoch append or mark write. Only the bare configuration
		// frame is creation-time content (a crash between creation and the
		// first mark); any byte past it, complete frame or torn tail, needs
		// consent.
		if _, err := reader.Peek(1); err != io.EOF {
			if err != nil {
				return err
			}
			if !s.opts.AcceptMissingMark {
				return fmt.Errorf("%w: %s (format v%d, %d bytes) has no %s; whole-frame loss below a lost mark cannot be ruled out",
					ErrMissingMark, s.file.Name(), version, s.fileSize(), filepath.Base(s.markPath))
			}
			s.missingMark = &MissingMark{Path: s.file.Name(), Version: version, Bytes: s.fileSize()}
		}
	}
	s.version = version
	s.end = int64(size)
	s.digest.Write(encodeFrameVersion(version, kind, body))
	matched := mark == nil
	for {
		if mark != nil && s.end == mark.end {
			if !bytes.Equal(s.digest.Sum(nil), mark.digest) {
				return fmt.Errorf("%w: prefix digest differs at byte %d", ErrWatermark, s.end)
			}
			matched = true
		}
		var frameVersion byte
		frameVersion, kind, body, size, err = decodeFrameVersion(reader)
		switch err {
		case io.EOF:
			if !matched {
				return fmt.Errorf("%w: valid prefix ends at byte %d, watermark at %d", ErrWatermark, s.end, mark.end)
			}
			return nil
		case io.ErrUnexpectedEOF:
			if !matched {
				// Checked before any repair: never cut below the watermark.
				return fmt.Errorf("%w: valid prefix ends at byte %d, watermark at %d", ErrWatermark, s.end, mark.end)
			}
			s.tornTail = true
			return nil
		case nil:
			// continue below with a valid frame
		default:
			return fmt.Errorf("WAL byte %d: %w", s.end, err)
		}
		if frameVersion != s.version {
			return fmt.Errorf("%w: frame version %d in a version %d WAL at byte %d", ErrCorrupt, frameVersion, s.version, s.end)
		}
		if kind == frameConfig {
			return fmt.Errorf("%w: repeated configuration at byte %d", ErrCorrupt, s.end)
		}
		e, err := decodeEntry(kind, body)
		if err != nil {
			return fmt.Errorf("WAL byte %d: %w", s.end, err)
		}
		if err := s.apply(&e, true); err != nil {
			return fmt.Errorf("%w at byte %d: %v", ErrCorrupt, s.end, err)
		}
		if kind == frameCommit && len(e.data) != 0 {
			if s.visible == math.MaxUint64 {
				return fmt.Errorf("%w at byte %d: %v", ErrCorrupt, s.end, ErrCapacity)
			}
			s.index = append(s.index, readLoc{pos: s.end, size: int32(size)})
			s.visible++
		}
		s.digest.Write(encodeFrameVersion(s.version, kind, body))
		s.end += int64(size)
	}
}

func (s *Store) append(kind frameKind, body []byte) error {
	return s.appendRaw(encodeFrameVersion(s.version, kind, body))
}

// appendRaw writes data at s.end and MUST fsync the WAL before advancing s.end
// or s.digest. Any short write or sync error poisons the handle with
// ErrUnusable so callers cannot append past an uncertain tail.
func (s *Store) appendRaw(data []byte) error {
	if s.end > math.MaxInt64-int64(len(data)) {
		return s.markFailed(ErrCapacity)
	}
	s.fault("before-write", data)
	s.fault("mid-frame", data)
	n, err := s.file.WriteAt(data, s.end)
	if err == nil && n != len(data) {
		err = io.ErrShortWrite
	}
	s.fault("after-write", data)
	if err == nil {
		err = walSync(s.file)
	}
	if err != nil {
		return s.markFailed(err)
	}
	s.fault("after-fsync", data)
	s.end += int64(len(data))
	s.digest.Write(data)
	return nil
}

func (s *Store) markFailed(err error) error {
	s.failure = fmt.Errorf("%w: %w", ErrUnusable, err)
	s.readMu.Lock()
	s.pubFailure = s.failure
	s.readMu.Unlock()
	return s.failure
}

func (s *Store) publishLocations(locs []readLoc) {
	if len(locs) == 0 {
		return
	}
	s.readMu.Lock()
	s.index = append(s.index, locs...)
	s.visible += uint64(len(locs))
	s.readMu.Unlock()
}

func (s *Store) ready() error {
	if s.closed {
		return ErrClosed
	}
	return s.failure
}

// Epoch returns this handle's owner token. Open never reuses a durable token.
func (s *Store) Epoch() uint64 {
	return s.epoch
}

// Close marks the Store closed, writes the final watermark (preceded by WAL
// fsync) if the handle is unpoisoned, shuts down the executor session, waits
// for in-flight Read calls to finish, and closes the WAL fd to release the
// advisory flock. Calling Close twice returns ErrClosed.
func (s *Store) Close() error {
	s.mu.Lock()
	if s.closed {
		s.mu.Unlock()
		return ErrClosed
	}
	s.closed = true
	s.readMu.Lock()
	s.pubClosed = true
	s.readMu.Unlock()
	var markErr error
	if s.failure == nil {
		markErr = s.writeMark()
	}
	shutdownErr := s.session.Shutdown()
	s.mu.Unlock()

	// Wait for any in-flight ReadAt calls to complete before closing the file descriptor.
	s.fileMu.Lock()
	closeErr := s.file.Close()
	s.fileMu.Unlock()
	return errors.Join(markErr, shutdownErr, closeErr)
}

// SyncWatermark durably advances the committed watermark to the current WAL
// end. Open and Close call it; callers may call it more often to bound how
// much synced history an undetected whole-frame loss could remove.
func (s *Store) SyncWatermark() error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if err := s.ready(); err != nil {
		return err
	}
	return s.writeMark()
}

// GenerationFloor is the highest generation of any released ID. An ID that
// is not tracked (never begun, or released) must Begin at GenerationFloor()+1.
func (s *Store) GenerationFloor() uint64 {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.floor
}

// Release forgets a finished ID so it no longer occupies a MaxRequests slot.
// key must equal the key given to Finish. Requires a version 2 WAL.
func (s *Store) Release(epoch uint64, key Key) error {
	return s.mutate(entry{kind: frameRelease, epoch: epoch, key: key})
}

// Abort drops the pending reservation at key and returns its permit. The
// logical offset does not advance. Requires a version 2 WAL.
func (s *Store) Abort(epoch uint64, key Key) error {
	return s.mutate(entry{kind: frameAbort, epoch: epoch, key: key})
}

// Begin durably opens a new generation for id at offset 0. generation MUST
// equal GenerationFloor()+1 for an untracked ID or the last generation + 1 for
// a finished ID; active IDs return ErrSequence.
func (s *Store) Begin(epoch uint64, id string, generation uint64) error {
	return s.mutate(entry{kind: frameBegin, epoch: epoch, key: Key{ID: id, Generation: generation}})
}

// Reserve durably records an input at its logical offset before returning.
// Repeating an outstanding reservation with identical bytes succeeds without
// appending; a different payload returns ErrSequence.
func (s *Store) Reserve(epoch uint64, key Key, input []byte) error {
	return s.mutate(entry{kind: frameReserve, epoch: epoch, key: key, data: input})
}

// Step executes the reserved input, fsyncs the COMMIT frame, and only then
// publishes any non-empty output to Read.
func (s *Store) Step(epoch uint64, key Key) error {
	return s.mutate(entry{kind: frameCommit, epoch: epoch, key: key})
}

// rollbackSlots rolls back the given slots. On any rollback error the
// executor's state can no longer be trusted, so the handle is poisoned and
// the joined cause returned. The caller must hold s.mu.
func (s *Store) rollbackSlots(items []BatchItem, cause error) error {
	var errs []error
	for _, item := range items {
		if err := s.session.RollbackSlot(item.Slot); err != nil {
			errs = append(errs, fmt.Errorf("slot %d: %w", item.Slot, err))
		}
	}
	if len(errs) == 0 {
		if errors.Is(cause, ErrUnusable) && s.failure == nil {
			// The session can wrap ErrUnusable after its own rollback failed.
			return s.markFailed(cause)
		}
		return cause
	}
	return s.markFailed(errors.Join(
		cause,
		fmt.Errorf("executor rollback: %w", errors.Join(errs...)),
	))
}

// StepBatch applies multiple distinct pending reservations in one batched
// executor pass (when supported via BatchSession) and one synchronized WAL
// write. Output records become visible through Read only after Sync succeeds.
func (s *Store) StepBatch(epoch uint64, keys []Key) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if err := s.ready(); err != nil {
		return err
	}
	if epoch == 0 || epoch != s.epoch {
		return ErrEpoch
	}
	if len(keys) == 0 {
		return ErrInvalid
	}

	reqs := make([]*request, len(keys))
	items := make([]BatchItem, len(keys))
	seen := make(map[string]struct{}, len(keys))
	for i, key := range keys {
		if !ValidID(key.ID) || key.Generation == 0 {
			return ErrInvalid
		}
		if _, dup := seen[key.ID]; dup {
			return ErrSequence
		}
		seen[key.ID] = struct{}{}
		r := s.requests[key.ID]
		if r == nil || !r.Active || r.Generation != key.Generation || r.NextOffset != key.Offset || !r.Pending {
			return ErrSequence
		}
		reqs[i] = r
		var in []byte
		if len(r.input) > 0 {
			in = bytes.Clone(r.input)
		}
		items[i] = BatchItem{Slot: r.slot, Input: in}
	}

	var outputs [][]byte
	if bs, ok := s.session.(BatchSession); ok {
		var err error
		outputs, err = bs.ExecuteBatch(items)
		if err != nil {
			cause := fmt.Errorf("executor: %w", err)
			if errors.Is(err, ErrUnusable) {
				return s.markFailed(cause)
			}
			return cause
		}
	} else {
		outputs = make([][]byte, len(items))
		for i, item := range items {
			out, err := s.session.Execute(item.Slot, item.Input)
			if err != nil {
				return s.rollbackSlots(items[:i], fmt.Errorf("executor: %w", err))
			}
			outputs[i] = out
		}
	}

	if len(outputs) != len(keys) {
		return s.rollbackSlots(items, fmt.Errorf("%w: executor batch output count mismatch", ErrInvalid))
	}

	var locs []readLoc
	var wire []byte
	for i, key := range keys {
		out := outputs[i]
		if len(out) > maxBlob {
			return s.rollbackSlots(items, fmt.Errorf("%w: executor result exceeds %d bytes", ErrInvalid, maxBlob))
		}
		e := entry{kind: frameCommit, epoch: epoch, key: key, data: out}
		frame := encodeFrameVersion(s.version, e.kind, e.encode())
		if len(out) != 0 {
			locs = append(locs, readLoc{pos: s.end + int64(len(wire)), size: int32(len(frame))})
		}
		wire = append(wire, frame...)
	}
	if uint64(len(locs)) > math.MaxUint64-s.visible {
		return s.rollbackSlots(items, ErrCapacity)
	}
	if err := s.appendRaw(wire); err != nil {
		return s.rollbackSlots(items, err)
	}
	for _, r := range reqs {
		r.input = nil
		r.Pending = false
		r.NextOffset++
		s.pending--
	}
	s.publishLocations(locs)
	s.maybeCheckpoint()
	return nil
}

// Batch collects multiple WAL mutations inside Store.Batch so they are written
// and fsynced once as a single group commit. Outputs become visible to Read
// only after the covering fsync succeeds. Do not retain a Batch past the
// callback return.
type Batch struct {
	store  *Store
	active bool
	wire   []byte
	locs   []readLoc
}

func (b *Batch) enqueue(e entry) error {
	if !b.active {
		return ErrClosed
	}
	if err := b.store.apply(&e, false); err != nil {
		if err == errRepeatedReservation {
			return nil
		}
		return err
	}
	relPos := int64(len(b.wire))
	frame := encodeFrameVersion(b.store.version, e.kind, e.encode())
	b.wire = append(b.wire, frame...)
	if e.kind == frameCommit && len(e.data) != 0 {
		b.locs = append(b.locs, readLoc{pos: relPos, size: int32(len(frame))})
	}
	return nil
}

// Begin queues a BEGIN frame in the batch; durable only when Store.Batch returns nil.
func (b *Batch) Begin(epoch uint64, id string, generation uint64) error {
	return b.enqueue(entry{kind: frameBegin, epoch: epoch, key: Key{ID: id, Generation: generation}})
}

// Reserve queues a RESERVE frame in the batch; durable only when Store.Batch returns nil.
func (b *Batch) Reserve(epoch uint64, key Key, input []byte) error {
	return b.enqueue(entry{kind: frameReserve, epoch: epoch, key: key, data: input})
}

// Step queues a COMMIT frame in the batch; output is published to Read only after Store.Batch fsyncs.
func (b *Batch) Step(epoch uint64, key Key) error {
	return b.enqueue(entry{kind: frameCommit, epoch: epoch, key: key})
}

// Abort queues an ABORT frame (v2 WAL) returning the pending permit; durable on Store.Batch return.
func (b *Batch) Abort(epoch uint64, key Key) error {
	return b.enqueue(entry{kind: frameAbort, epoch: epoch, key: key})
}

// Finish queues a FINISH frame closing the request's slot; durable on Store.Batch return.
func (b *Batch) Finish(epoch uint64, key Key) error {
	return b.enqueue(entry{kind: frameFinish, epoch: epoch, key: key})
}

// Release queues a RELEASE frame (v2 WAL) freeing a finished ID; durable on Store.Batch return.
func (b *Batch) Release(epoch uint64, key Key) error {
	return b.enqueue(entry{kind: frameRelease, epoch: epoch, key: key})
}

// Batch executes fn as an opt-in group commit: all frames appended through b
// are written with one WriteAt and synced with one fsync, and committed outputs
// become visible through Read only after that fsync succeeds.
//
// If fn returns a non-nil error, nothing is written to the WAL, nothing is
// published, all in-memory and executor slot transitions are rolled back, and
// the handle remains usable. If the WAL write or fsync fails, nothing is
// published, slot state is rolled back, and the handle is poisoned with ErrUnusable.
// A crash during the write is not all-or-none: recovery keeps the longest valid
// prefix of the batch's frames (see FORMAT.md).
//
// fn runs with the Store's mutex held: it must not call any other Store method
// (that would deadlock) and must use only the Batch it is given. If rolling
// back the executor itself fails, the handle is poisoned with ErrUnusable and
// both errors are returned. A Finish queued in fn deletes the request's
// checkpoint files immediately; if fn then fails, the request is restored but
// those files are not. They are an accelerator only, so the WAL is unchanged
// and the next recovery replays further.
func (s *Store) Batch(fn func(b *Batch) error) (retErr error) {
	if fn == nil {
		return ErrInvalid
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if err := s.ready(); err != nil {
		return err
	}
	tx, ok := s.session.(TransactionalSession)
	if !ok {
		return fmt.Errorf("%w: executor session does not support transactional batches", ErrConfig)
	}

	// Copy the map of request pointers by value. Slice fields (history, ckpts,
	// ckptFiles) share backing arrays with the live entries, which is safe
	// because apply reassigns slice fields rather than mutating them in place.
	// If in-place slice mutation is added to apply, this rollback would corrupt
	// the live state.
	origRequests := make(map[string]*request, len(s.requests))
	for id, r := range s.requests {
		cp := *r
		origRequests[id] = &cp
	}
	origNextSlot := s.nextSlot
	origPending := s.pending
	origFloor := s.floor

	tx.BeginTx()
	b := &Batch{store: s, active: true}
	committed := false
	defer func() {
		b.active = false
		if !committed {
			s.requests = origRequests
			s.nextSlot = origNextSlot
			s.pending = origPending
			s.floor = origFloor
			// Executor rollback can also fail; poison so uncertain slot state
			// cannot be mutated again.
			if err := tx.RollbackTx(); err != nil {
				retErr = s.markFailed(errors.Join(
					retErr,
					fmt.Errorf("executor rollback: %w", err),
				))
			}
		}
	}()

	if err := fn(b); err != nil {
		return err
	}
	b.active = false
	if len(b.wire) == 0 {
		tx.CommitTx()
		committed = true
		return nil
	}
	if uint64(len(b.locs)) > math.MaxUint64-s.visible {
		return ErrCapacity
	}
	baseEnd := s.end
	for i := range b.locs {
		b.locs[i].pos += baseEnd
	}
	if err := s.appendRaw(b.wire); err != nil {
		return err
	}
	tx.CommitTx()
	s.publishLocations(b.locs)
	committed = true
	s.maybeCheckpoint()
	return nil
}

// Finish releases request state. key.Offset must be the next input offset,
// and the request must have no outstanding reservation.
func (s *Store) Finish(epoch uint64, key Key) error {
	return s.mutate(entry{kind: frameFinish, epoch: epoch, key: key})
}

func (s *Store) mutate(e entry) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if err := s.ready(); err != nil {
		return err
	}
	if err := s.apply(&e, false); err != nil {
		if err == errRepeatedReservation {
			return nil
		}
		return err
	}
	// The mutex hides the in-memory transition until Sync succeeds. A write
	// failure poisons the handle so callers must recover from the WAL.
	startPos := s.end
	wire := encodeFrameVersion(s.version, e.kind, e.encode())
	err := s.appendRaw(wire)
	if err != nil {
		switch e.kind {
		case frameBegin:
			if r := s.requests[e.key.ID]; r != nil {
				if cerr := s.session.CloseSlot(r.slot); cerr != nil {
					return s.markFailed(errors.Join(err, fmt.Errorf("executor close slot: %w", cerr)))
				}
			}
		case frameCommit:
			if r := s.requests[e.key.ID]; r != nil {
				if rerr := s.session.RollbackSlot(r.slot); rerr != nil {
					return s.markFailed(errors.Join(err, fmt.Errorf("executor rollback: %w", rerr)))
				}
			}
		}
		return err
	}
	if e.kind == frameCommit && len(e.data) != 0 {
		s.publishLocations([]readLoc{{pos: startPos, size: int32(len(wire))}})
	}
	if e.kind == frameCommit {
		s.maybeCheckpoint()
	}
	return nil
}

var errRepeatedReservation = errors.New("identical reservation")

var errIncompleteConfig = errors.New("missing or incomplete configuration")

// deferred reports whether the Store is in the log-scan phase of Open with a
// RecoverySession. In that mode slot state is not touched: the log scan records
// history per request, and recoverSlots rebuilds slots from the newest valid
// checkpoint plus the logged tail after the scan.
func (s *Store) deferred(replay bool) bool {
	return replay && s.recov != nil
}

func (s *Store) apply(e *entry, replay bool) error {
	if e.kind == frameEpoch {
		if s.epoch == math.MaxUint64 || e.epoch != s.epoch+1 {
			return ErrEpoch
		}
		s.epoch = e.epoch
		return nil
	}
	if e.epoch == 0 || e.epoch != s.epoch {
		return ErrEpoch
	}
	if !ValidID(e.key.ID) || e.key.Generation == 0 || len(e.data) > maxBlob {
		return ErrInvalid
	}
	if s.version < walVersion && (e.kind == frameRelease || e.kind == frameAbort || e.kind == frameCkpt) {
		return fmt.Errorf("%w: frame type %d needs WAL format version %d", ErrConfig, e.kind, walVersion)
	}
	r := s.requests[e.key.ID]
	if e.kind == frameBegin {
		return s.begin(e.key, r, replay)
	}
	if e.kind == frameRelease {
		if r == nil || r.Active || r.Generation != e.key.Generation || r.NextOffset != e.key.Offset {
			return ErrSequence
		}
		delete(s.requests, e.key.ID)
		s.floor = max(s.floor, r.Generation)
		return nil
	}
	if r == nil || !r.Active || r.Generation != e.key.Generation || r.NextOffset != e.key.Offset {
		return ErrSequence
	}
	switch e.kind {
	case frameReserve:
		return s.reserve(r, e.data, replay)
	case frameCommit:
		return s.commit(r, e, replay)
	case frameCkpt:
		rec, err := decodeCkptRecord(e.data)
		if err != nil {
			return err
		}
		if s.recov == nil {
			return fmt.Errorf("%w: CKPT record for an executor without checkpoints", ErrInvalid)
		}
		if replay {
			r.ckpts = append(r.ckpts, ckptRef{offset: e.key.Offset, rec: rec})
		}
		if s.ckptRefs == nil {
			s.ckptRefs = make(map[string]struct{})
		}
		s.ckptRefs[rec.name] = struct{}{}
		return nil
	case frameAbort:
		if !r.Pending {
			return ErrSequence
		}
		r.input = nil
		r.Pending = false
		s.pending--
		return nil
	case frameFinish:
		if r.Pending {
			return ErrSequence
		}
		if s.deferred(replay) {
			// A finished generation needs no executor state: verify its
			// committed history without touching the executor.
			if err := s.recov.VerifyHistory(r.history); err != nil {
				return fmt.Errorf("executor: %w", err)
			}
			// Its checkpoint files were never handed to applyRetention (the
			// request is inactive), and every replayed CKPT record put its name
			// in ckptRefs. Drop those references so sweepCheckpointDir removes
			// the files instead of leaking them.
			for _, c := range r.ckpts {
				delete(s.ckptRefs, c.rec.name)
			}
		} else {
			if err := s.session.CloseSlot(r.slot); err != nil {
				return fmt.Errorf("executor: %w", err)
			}
			s.removeCheckpointFiles(r)
		}
		r.history, r.ckpts, r.ckptFiles, r.lastCkpt = nil, nil, nil, 0
		r.Active = false
		return nil
	default:
		// BEGIN and RELEASE were handled above; EPOCH, CONFIG and out-of-range
		// kinds were rejected earlier. Falling through here is a programming
		// error, not WAL corruption.
		return ErrInvalid
	}
}

func (s *Store) begin(key Key, r *request, replay bool) error {
	if key.Offset != 0 {
		return ErrSequence
	}
	isNew := r == nil
	var slot SlotID
	if isNew {
		if s.floor == math.MaxUint64 || key.Generation != s.floor+1 {
			return ErrSequence
		}
		if len(s.requests) == int(s.config.MaxRequests) {
			return ErrCapacity
		}
		// SlotID is uint16; the last representable slot must still be allocatable.
		if s.nextSlot > math.MaxUint16 {
			return ErrCapacity
		}
		slot = SlotID(s.nextSlot)
	} else {
		if r.Active || r.Generation == math.MaxUint64 || key.Generation != r.Generation+1 {
			return ErrSequence
		}
		slot = r.slot
	}
	if !s.deferred(replay) { // deferred recovery opens slots after the scan
		if err := s.session.OpenSlot(slot); err != nil {
			return fmt.Errorf("executor: %w", err)
		}
	}
	if isNew {
		r = &request{slot: slot}
		s.requests[key.ID] = r
		s.nextSlot++
	}
	r.Progress = Progress{Generation: key.Generation, Active: true}
	r.input = nil
	r.history, r.ckpts, r.ckptFiles, r.lastCkpt = nil, nil, nil, 0
	return nil
}

func (s *Store) reserve(r *request, input []byte, replay bool) error {
	if r.Pending {
		if !replay && bytes.Equal(r.input, input) {
			return errRepeatedReservation
		}
		return ErrSequence
	}
	if r.NextOffset == math.MaxUint64 {
		return ErrSequence
	}
	if s.pending == s.config.MaxPending {
		return ErrCapacity
	}
	if !s.deferred(replay) { // deferred: validated after the slot is rebuilt
		if err := s.validateInput(r.slot, input); err != nil {
			return err
		}
	}
	r.input = bytes.Clone(input)
	r.Pending = true
	s.pending++
	return nil
}

func (s *Store) commit(r *request, e *entry, replay bool) error {
	if !r.Pending {
		return ErrSequence
	}
	input := r.input
	if len(input) == 0 {
		input = nil
	}
	var output []byte
	if s.deferred(replay) {
		r.history = append(r.history, ReplayPair{Input: bytes.Clone(input), Output: bytes.Clone(e.data)})
		output = e.data
	} else if replay {
		if err := s.session.Replay(r.slot, bytes.Clone(input), bytes.Clone(e.data)); err != nil {
			return fmt.Errorf("executor: %w", err)
		}
		output = e.data
	} else {
		var err error
		output, err = s.session.Execute(r.slot, bytes.Clone(input))
		if err != nil {
			cause := fmt.Errorf("executor: %w", err)
			if errors.Is(err, ErrUnusable) {
				return s.markFailed(cause)
			}
			return cause
		}
		if len(output) > maxBlob {
			cause := fmt.Errorf("%w: executor result exceeds %d bytes", ErrInvalid, maxBlob)
			if rerr := s.session.RollbackSlot(r.slot); rerr != nil {
				return s.markFailed(errors.Join(cause, fmt.Errorf("executor rollback: %w", rerr)))
			}
			return cause
		}
		output = bytes.Clone(output)
	}
	if len(output) != 0 && s.visible == math.MaxUint64 {
		if !replay {
			if rerr := s.session.RollbackSlot(r.slot); rerr != nil {
				return s.markFailed(errors.Join(ErrCapacity, fmt.Errorf("executor rollback: %w", rerr)))
			}
		}
		return ErrCapacity
	}
	e.data = output
	r.input = nil
	r.Pending = false
	r.NextOffset++
	s.pending--
	return nil
}

func (s *Store) validateInput(slot SlotID, input []byte) error {
	if len(input) == 0 {
		input = nil
	}
	if err := s.session.Validate(slot, bytes.Clone(input)); err != nil {
		return fmt.Errorf("executor: %w", err)
	}
	return nil
}

// Progress returns the last generation and its next logical input offset.
func (s *Store) Progress(id string) (Progress, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if err := s.ready(); err != nil {
		return Progress{}, err
	}
	if !ValidID(id) {
		return Progress{}, ErrInvalid
	}
	if r := s.requests[id]; r != nil {
		return r.Progress, nil
	}
	return Progress{}, ErrSequence
}

// Read retrieves a committed output by zero-based publication offset in O(1)
// file I/O using the in-memory offset index. File I/O and frame verification
// run outside the writer mutex. io.EOF means that offset has yet to be published.
func (s *Store) Read(offset uint64) (Record, error) {
	s.fileMu.RLock()
	defer s.fileMu.RUnlock()

	s.readMu.RLock()
	if s.pubClosed {
		s.readMu.RUnlock()
		return Record{}, ErrClosed
	}
	if s.pubFailure != nil {
		err := s.pubFailure
		s.readMu.RUnlock()
		return Record{}, err
	}
	if offset >= uint64(len(s.index)) {
		s.readMu.RUnlock()
		return Record{}, io.EOF
	}
	loc := s.index[offset]
	s.readMu.RUnlock()

	fail := func(err error) (Record, error) {
		s.mu.Lock()
		defer s.mu.Unlock()
		return Record{}, s.markFailed(fmt.Errorf("reading committed output: %w", err))
	}
	buf := make([]byte, loc.size)
	n, err := s.file.ReadAt(buf, loc.pos)
	if err == nil && n != len(buf) {
		err = io.ErrUnexpectedEOF
	}
	if err != nil {
		return fail(err)
	}
	version, kind, body, err := decodeFrameBytes(buf)
	if err != nil {
		return fail(err)
	}
	if version != s.version || kind != frameCommit {
		return fail(fmt.Errorf("%w: unexpected frame at byte %d", ErrCorrupt, loc.pos))
	}
	e, err := decodeEntry(kind, body)
	if err != nil {
		return fail(err)
	}
	if len(e.data) == 0 {
		return fail(fmt.Errorf("%w: empty indexed commit at byte %d", ErrCorrupt, loc.pos))
	}
	return Record{Offset: offset, Key: e.key, Data: e.data}, nil
}

func (s *Store) verifyActiveHistories() error {
	if s.recov == nil {
		return nil
	}
	for id, r := range s.requests {
		if !r.Active {
			continue
		}
		if err := s.recov.VerifyHistory(r.history); err != nil {
			return fmt.Errorf("%w: committed history of %q: %v", ErrCorrupt, id, err)
		}
	}
	return nil
}

// recoverSlots rebuilds every active slot after the new epoch is durable.
func (s *Store) recoverSlots() error {
	ids := make([]string, 0, len(s.requests))
	for id, r := range s.requests {
		if r.Active {
			ids = append(ids, id)
		}
	}
	sort.Slice(ids, func(i, j int) bool { return s.requests[ids[i]].slot < s.requests[ids[j]].slot })
	for _, id := range ids {
		r := s.requests[id]
		candidates := make([]CheckpointCandidate, len(r.ckpts))
		for i, c := range r.ckpts {
			candidates[i] = CheckpointCandidate{Offset: c.offset, Meta: c.rec.meta, Data: s.loadCheckpoint(c.rec)}
		}
		res, err := s.recov.RecoverSlot(r.slot, r.history, candidates, s.replayMode)
		if err != nil {
			if errors.Is(err, ErrCapacity) {
				return fmt.Errorf("recovering %q: %w", id, err)
			}
			return fmt.Errorf("%w: recovering %q: %v", ErrCorrupt, id, err)
		}
		if r.Pending {
			if err := s.session.Validate(r.slot, bytes.Clone(r.input)); err != nil {
				return fmt.Errorf("%w: pending reservation of %q after recovery: %v", ErrCorrupt, id, err)
			}
		}
		if _, err := s.recov.SlotCursor(r.slot); err != nil {
			return err
		}
		s.recovered[id] = res
		// Periodic cadence counts from the checkpoint actually restored (0
		// when recovery replayed the whole history), not from the replayed
		// cursor, so the next interval is measured from durable acceleration.
		r.lastCkpt = res.CheckpointCursor
		r.ckptFiles = r.ckptFiles[:0]
		for _, c := range r.ckpts {
			r.ckptFiles = appendUniqueName(r.ckptFiles, c.rec.name)
		}
		protect := ""
		if res.Used >= 0 {
			protect = r.ckpts[res.Used].rec.name
		}
		s.applyRetention(r, protect)
		r.history, r.ckpts = nil, nil
	}
	return nil
}

// loadCheckpoint returns the checkpoint bytes, or nil when the file is
// missing, unreadable, or differs from the size and SHA-256 in its record.
func (s *Store) loadCheckpoint(rec ckptRecord) []byte {
	if rec.size > maxCheckpointFile {
		return nil
	}
	data, err := readRegularBounded(filepath.Join(s.ckptDir, rec.name), int64(rec.size))
	if err != nil || uint64(len(data)) != rec.size || fileSum(data) != rec.sum {
		return nil
	}
	payload, ok := unwrapCheckpointFile(data, s.identity)
	if !ok {
		return nil // written for another executor identity (model, params, or build)
	}
	return payload
}

// ReplayModeInUse reports the replay mode this handle's recovery used (and
// will report in RecoveryInfo): the validated Options.Replay.
func (s *Store) ReplayModeInUse() ReplayMode { return s.replayMode }

// RecoveryInfo reports how Open rebuilt id's active slot (checkpoint used,
// tokens replayed). ok is false for IDs that were not active at Open.
func (s *Store) RecoveryInfo(id string) (RecoveryResult, bool) {
	s.mu.Lock()
	defer s.mu.Unlock()
	res, ok := s.recovered[id]
	return res, ok
}

// CheckpointSkips counts automatic checkpoints skipped because the snapshot
// could not be taken or written, or because the CKPT frame was rejected.
// Checkpoints are accelerators, so this is not an error.
func (s *Store) CheckpointSkips() uint64 {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.ckptSkips
}
