package skra

import (
	"errors"
	"io"
)

// SlotID is a 16-bit logical request slot index bound inside an Executor
// session. Stateful native executors map each open SlotID to an internal
// sequence ID (e.g. llama_seq_id).
type SlotID uint16

// Executor is the narrow execution interface that Store drives.
//
// Each Store.Open call creates one isolated Session via NewSession, allowing
// immutable value executors (such as Window) to be reused safely across opens
// while stateful token-chunk executors (such as DeterministicTokenFake or the
// native LlamaExecutor, built with -tags native) own per-slot execution state
// for the lifetime of that Store handle.
type Executor interface {
	Identity() string
	NewSession(maxSlots uint16) (Session, error)
}

// Session owns per-slot mutable execution state for a single open Store.
// Store serializes all Session calls under its mutex; only a backend-specific
// abort trigger (such as TokenExecutor.RequestAbort) may run concurrently.
type Session interface {
	// OpenSlot binds a logical slot for a new request generation, starting
	// from empty slot state. The caller must pass a slot that is not
	// currently bound; Store allocates slot numbers from a counter capped at
	// the 16-bit slot range and returns ErrCapacity instead of reusing one.
	// Behaviour on a bound slot differs between implementations and must not
	// be relied on.
	OpenSlot(slot SlotID) error

	// Validate checks input syntax, semantics, and slot-local admissibility before
	// Reserve persists input. Validate must not mutate slot state or run expensive
	// native forward passes.
	Validate(slot SlotID, input []byte) error

	// Execute applies one reserved input on slot and returns provisional output
	// bytes (empty/nil when the step emits no published record). State mutations
	// must remain local to slot; on error the session must leave slot rolled back
	// to its last committed cursor.
	Execute(slot SlotID, input []byte) (output []byte, err error)

	// Replay reconstructs slot state from a committed (input, committedOutput)
	// pair during WAL recovery. Pure deterministic executors (e.g. Window) recompute
	// and reject forged committedOutput; token-chunk executors feed authoritative
	// logged tokens into KV state without requiring bit-identical re-sampling across
	// batch sizes.
	Replay(slot SlotID, input, committedOutput []byte) error

	// RollbackSlot discards uncommitted state on slot after a failed WAL append
	// without affecting any other slot.
	RollbackSlot(slot SlotID) error

	// CloseSlot releases all per-slot state and frees any internal sequence slot.
	CloseSlot(slot SlotID) error

	// Shutdown releases session-wide resources when Store closes or fails to open.
	Shutdown() error
}

// BatchItem pairs one open slot with its reserved input for a multi-slot batch.
type BatchItem struct {
	Slot  SlotID
	Input []byte
}

// BatchSession is an optional Session extension implemented by executors that can
// execute multiple pending slots in a single batched pass (e.g. multi-slot decode).
// On error, ExecuteBatch must roll back every slot in items to its pre-call cursor.
type BatchSession interface {
	ExecuteBatch(items []BatchItem) (outputs [][]byte, err error)
}

// TransactionalSession is an optional Session extension used by Store.Batch so
// multi-operation group-commit batches can roll back all slot state changes
// cleanly if the batch callback returns an error or WAL synchronization fails.
type TransactionalSession interface {
	BeginTx()
	CommitTx()
	RollbackTx() error
}

// Token mirrors typedef int32_t llama_token (llama.h, external to this tree).
type Token int32

// Pos mirrors typedef int32_t llama_pos (llama.h).
// A slot cursor c represents tokens at positions [0, c-1]; an empty slot has
// cursor 0 (llama_memory_seq_pos_max == -1).
type Pos int32

// TokenNull mirrors #define LLAMA_TOKEN_NULL -1 (llama.h).
const TokenNull Token = -1

// Sentinel errors returned by TokenExecutor implementations (both the QA test
// fake and native LlamaExecutor built with -tags native).
var (
	// ErrNotOpen reports an operation on a slot that is not currently open.
	ErrNotOpen = errors.New("skra: slot is not open")
	// ErrAlreadyOpen reports Open called on a slot that is already bound.
	ErrAlreadyOpen = errors.New("skra: slot is already open")
	// ErrSlotLimit reports that all concurrent sequence slots are in use.
	ErrSlotLimit = errors.New("skra: max concurrent sequences reached")
	// ErrBatchTooLarge reports a Feed or Step batch exceeding Capabilities.MaxBatchTokens.
	ErrBatchTooLarge = errors.New("skra: batch exceeds max batch tokens")
	// ErrNoKVSlot reports exhausted KV cache capacity for the sequence or pool.
	ErrNoKVSlot = errors.New("skra: KV cache has no available slot for batch")
	// ErrPosMismatch reports a token or rollback position that disagrees with the slot KV cursor.
	ErrPosMismatch = errors.New("skra: position does not match slot KV cursor")
	// ErrAborted reports an aborted forward pass; the caller MUST roll back affected slots before reuse.
	ErrAborted = errors.New("skra: decode aborted; caller must rollback affected slots")
	// ErrPartialRollback reports that the backend cannot truncate a non-zero prefix; caller MUST clear to 0 and replay.
	ErrPartialRollback = errors.New("skra: partial sequence removal unsupported; clear and replay")
	// ErrCheckpointCorrupt reports a corrupt or incompatible checkpoint payload; recovery falls back to WAL replay.
	ErrCheckpointCorrupt = errors.New("skra: checkpoint corrupt or incompatible; fall back to replay")
)

// ReplayMode controls how committed WAL tokens after a checkpoint cursor are
// fed back into KV state during recovery (Options.Replay). The zero value,
// ReplayFaithful, is the default. Modes are never written to disk.
type ReplayMode uint8

const (
	// ReplayFaithful replays the logged tail in the call shapes of the
	// original execution: each committed feed as the single Feed call it was,
	// and each decoded token as a one-token feed (the original decode fed
	// exactly one token per Step for that slot). It does not reproduce
	// cross-slot StepBatch batches. It rebuilds KV state from the logged
	// tokens and checks nothing about later tokens. On the one model and machine
	// measured it matched an uninterrupted run; that is not a general guarantee.
	ReplayFaithful ReplayMode = iota
	// ReplayFast feeds tail tokens in chunks up to Capabilities.MaxBatchTokens
	// with output logits disabled. It is quickest, and on the real model it
	// changed continuations after recovery.
	ReplayFast
	// ReplayExact feeds every tail token as its own call, including prompt
	// tokens that were originally fed in one batch. Needs a recovery-capable
	// executor and MaxRequests 1.
	ReplayExact
)

// Capabilities reports runtime limits and execution traits for a TokenExecutor.
// The native LlamaExecutor fills them from llama_n_seq_max, llama_n_ctx,
// llama_n_ctx_seq, llama_n_batch and llama_n_ubatch of its context.
type Capabilities struct {
	MaxSeq                  uint32
	MaxCtxCells             uint32
	MaxCtxPerSeq            uint32
	MaxBatchTokens          uint32
	MaxUBatchTokens         uint32
	SupportsPartialRollback bool
	SupportsCheckpoints     bool
	BitExactBatchReplay     bool
}

// Checkpoint carries a caller-verified checkpoint payload to TokenExecutor.Open.
type Checkpoint struct {
	Cursor     Pos
	PrefixHash [32]byte
	Data       []byte
}

// FeedChunk appends a contiguous slice of prompt or recovery-replay tokens to
// one slot starting at StartPos, producing no sampled output.
type FeedChunk struct {
	Slot     SlotID
	StartPos Pos
	Tokens   []Token
}

// StepInput requests one autoregressive decode step for a slot, supplying the
// explicit trigger token at KV position Pos to avoid hidden cross-call logits
// buffers across multi-slot Feed, Snapshot, Restore, and Step calls.
type StepInput struct {
	Slot  SlotID
	Pos   Pos
	Input Token
}

// StepOutput holds one slot's provisional next token from a Step batch.
type StepOutput struct {
	Slot    SlotID
	NextPos Pos
	Token   Token
	EOG     bool
}

// TokenExecutor is the stateful token-chunk execution interface (implemented by
// DeterministicTokenFake and the native LlamaExecutor). TokenChunkExecutor
// adapts any TokenExecutor into the Store's narrow Executor/Session interfaces.
type TokenExecutor interface {
	Identity() string
	Capabilities() Capabilities
	Open(slot SlotID, from *Checkpoint) error
	Feed(chunks []FeedChunk) error
	Step(inputs []StepInput) ([]StepOutput, error)
	Position(slot SlotID) (Pos, error)
	Rollback(slot SlotID, cursor Pos) error
	Snapshot(slot SlotID, w io.Writer) (written int64, cursor Pos, err error)
	RequestAbort()
	Close(slot SlotID) error
	Shutdown() error
}

// ValidIdentity reports whether id satisfies Skra's WAL config identity rules
// (1..128 bytes of printable non-space ASCII '!'..'~').
func ValidIdentity(id string) bool {
	if len(id) == 0 || len(id) > maxExecutorID {
		return false
	}
	for i := 0; i < len(id); i++ {
		if id[i] < '!' || id[i] > '~' {
			return false
		}
	}
	return true
}
