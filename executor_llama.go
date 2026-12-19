//go:build native

package skra

/*
#cgo CFLAGS: -std=c11 -I${SRCDIR}/native
#cgo LDFLAGS: -lllama -lm
#include <stdlib.h>
#include "skra_llama.h"
#include "skra_llama.c"
*/
import "C"

import (
	"bytes"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"fmt"
	"hash/crc32"
	"io"
	"math"
	"os"
	"sync"
	"unsafe"
)

// SKLL v2 checkpoint payload (all integers little-endian):
//
//	 0..4   magic "SKLL"
//	 4..8   version (currently 2)
//	 8..12  cursor (kvPos), uint32
//	12..44  PrefixHash of the logical token prefix [32]byte
//	44..46  identity length, uint16
//	46..    identity bytes
//	       token table: cursor x uint32
//	       state length, uint64
//	       native state bytes
//	       CRC-32C of everything above
//
// The CKPT record in the WAL (checkpoint.go) wraps this with size + SHA-256,
// and the store header (SKCF) wraps both with the executor identity.
const (
	llamaCkptVersion    = uint32(2)
	llamaCkptOffMagic   = 0  // 4 bytes
	llamaCkptOffVersion = 4  // 4 bytes, uint32
	llamaCkptOffCursor  = 8  // 4 bytes, uint32
	llamaCkptOffPrefix  = 12 // 32 bytes, PrefixHash
	llamaCkptOffIDLen   = 44 // 2 bytes, uint16
	llamaCkptOffID      = 46 // identity bytes
)

var (
	llamaCkptMagic = [4]byte{'S', 'K', 'L', 'L'}
	// llamaBackendOnce runs llama.cpp's process-global backend init exactly
	// once. The quiet flag is taken from whichever caller wins the race, so
	// all callers should pass the same value (skra-gen does).
	llamaBackendOnce sync.Once
)

// LlamaConfig configures a native CPU LlamaExecutor bound to one GGUF model
// and explicit context/sequence/thread bounds.
type LlamaConfig struct {
	ModelPath        string
	ModelSHA256      string // Optional precomputed 64-hex SHA-256; computed from ModelPath if empty.
	NCtx             uint32 // Explicit KV context limit (must be > 0).
	NBatch           uint32 // Max logical batch size (defaults to NCtx if 0).
	NUBatch          uint32 // Max physical micro-batch size (defaults to NBatch if 0).
	NSeqMax          uint32 // Max concurrent sequences (must be > 0).
	NThreads         int32  // Decode threads (defaults to 2 if <= 0).
	NThreadsBatch    int32  // Prompt/batch threads (defaults to NThreads if <= 0).
	KVUnified        bool   // Unified KV pool across sequences when true; per-seq split when false.
	QuietLogs        bool   // Suppress non-error llama.cpp stderr logs.
	SkipPartialProbe bool   // If false (default), empirically probes partial llama_memory_seq_rm at open.
}

type llamaSlot struct {
	seqID  int32
	tokens []Token
}

// LlamaExecutor implements TokenExecutor over public llama.h via the C shim in
// native/skra_llama.{h,c}. Do not copy it; callers MUST call Shutdown to free
// native llama.cpp memory. All methods except RequestAbort require external
// single-writer serialization (RequestAbort is safe during Feed/Step; see it).
type LlamaExecutor struct {
	ctx      *C.skra_ctx
	identity string
	caps     Capabilities
	nVocab   int32
	slots    map[SlotID]*llamaSlot
	freeSeqs []int32
	closed   bool
	abortMu  sync.RWMutex
}

var _ TokenExecutor = (*LlamaExecutor)(nil)

func hashFileSHA256(path string) (string, error) {
	f, err := os.Open(path)
	if err != nil {
		return "", err
	}
	defer f.Close()
	h := sha256.New()
	if _, err := io.Copy(h, f); err != nil {
		return "", err
	}
	return hex.EncodeToString(h.Sum(nil)), nil
}

func mapShimErr(rc C.int) error {
	switch rc {
	case C.SKRA_OK:
		return nil
	case C.SKRA_ERR_INVALID:
		return ErrInvalid
	case C.SKRA_ERR_NO_KV_SLOT:
		return ErrNoKVSlot
	case C.SKRA_ERR_ABORTED:
		return ErrAborted
	case C.SKRA_ERR_PARTIAL_RM:
		return ErrPartialRollback
	case C.SKRA_ERR_UNSUPPORTED:
		return fmt.Errorf("%w: unsupported model or memory type", ErrConfig)
	case C.SKRA_ERR_STATE:
		return ErrCheckpointCorrupt
	case C.SKRA_ERR_ALLOC:
		return fmt.Errorf("%w: native allocation failed", ErrCapacity)
	case C.SKRA_ERR_FATAL:
		return fmt.Errorf("skra: native libllama fatal error (%d)", int(rc))
	default:
		return fmt.Errorf("skra: native libllama error (%d)", int(rc))
	}
}

// NewLlamaExecutor loads a GGUF model, enforces explicit context/sequence/thread
// bounds, probes runtime capabilities (including partial llama_memory_seq_rm),
// and computes a stable ASCII identity binding model SHA-256, params, and version.
func NewLlamaExecutor(cfg LlamaConfig) (*LlamaExecutor, error) {
	if cfg.ModelPath == "" || cfg.NCtx == 0 || cfg.NSeqMax == 0 {
		return nil, fmt.Errorf("%w: ModelPath, NCtx, and NSeqMax are required", ErrConfig)
	}
	if cfg.NThreads <= 0 {
		cfg.NThreads = 2
	}
	if cfg.NThreadsBatch <= 0 {
		cfg.NThreadsBatch = cfg.NThreads
	}

	modelDigest := cfg.ModelSHA256
	if modelDigest == "" {
		var err error
		modelDigest, err = hashFileSHA256(cfg.ModelPath)
		if err != nil {
			return nil, fmt.Errorf("%w: hashing model: %v", ErrConfig, err)
		}
	}

	quietFlag := C.int(0)
	if cfg.QuietLogs {
		quietFlag = 1
	}
	llamaBackendOnce.Do(func() {
		C.skra_llama_backend_init(quietFlag)
	})

	cPath := C.CString(cfg.ModelPath)
	defer C.free(unsafe.Pointer(cPath))

	opts := C.skra_ctx_opts{
		n_ctx:            C.uint32_t(cfg.NCtx),
		n_batch:          C.uint32_t(cfg.NBatch),
		n_ubatch:         C.uint32_t(cfg.NUBatch),
		n_seq_max:        C.uint32_t(cfg.NSeqMax),
		n_threads:        C.int32_t(cfg.NThreads),
		n_threads_batch:  C.int32_t(cfg.NThreadsBatch),
		kv_unified:       0,
		probe_partial_rm: 1,
		quiet_progress:   quietFlag,
	}
	if cfg.KVUnified {
		opts.kv_unified = 1
	}
	if cfg.SkipPartialProbe {
		opts.probe_partial_rm = 0
	}

	var cctx *C.skra_ctx
	var ccaps C.skra_caps
	if rc := C.skra_ctx_open(cPath, &opts, &cctx, &ccaps); rc != C.SKRA_OK {
		return nil, mapShimErr(rc)
	}

	caps := Capabilities{
		MaxSeq:                  uint32(ccaps.n_seq_max),
		MaxCtxCells:             uint32(ccaps.n_ctx),
		MaxCtxPerSeq:            uint32(ccaps.n_ctx_seq),
		MaxBatchTokens:          uint32(ccaps.n_batch),
		MaxUBatchTokens:         uint32(ccaps.n_ubatch),
		SupportsPartialRollback: ccaps.supports_partial_rollback != 0,
		SupportsCheckpoints:     true,
		// llama.cpp does not guarantee bit-identical logits across batch sizes.
		BitExactBatchReplay: false,
	}

	// Executor identity (bound into the WAL config and every checkpoint file
	// header). It binds: the model file's SHA-256, the llama.cpp version string
	// reported by the library, n_ctx, n_ctx_seq, n_seq_max, n_batch, n_ubatch,
	// kv_unified and greedy sampling. It does NOT bind: the thread count, the
	// CPU model/ISA, or a pinned llama.cpp commit (the version string is not a
	// commit hash).
	// Identity format: bound fields are listed in the comment above. Order
	// matters — changing it invalidates every WAL and checkpoint.
	llamaVer := C.GoString(C.skra_llama_version())
	idSum := sha256.Sum256([]byte(fmt.Sprintf(
		"llama/v1|model=%s|ver=%s|ctx=%d|ctx_seq=%d|seq=%d|batch=%d|ubatch=%d|kv_unified=%v|greedy=0",
		modelDigest,
		llamaVer,
		caps.MaxCtxCells,
		caps.MaxCtxPerSeq,
		caps.MaxSeq,
		caps.MaxBatchTokens,
		caps.MaxUBatchTokens,
		cfg.KVUnified,
	)))
	identity := "llama/v1/" + hex.EncodeToString(idSum[:24])

	freeSeqs := make([]int32, caps.MaxSeq)
	for i := uint32(0); i < caps.MaxSeq; i++ {
		freeSeqs[i] = int32(caps.MaxSeq - 1 - i)
	}

	return &LlamaExecutor{
		ctx:      cctx,
		identity: identity,
		caps:     caps,
		nVocab:   int32(ccaps.n_vocab),
		slots:    make(map[SlotID]*llamaSlot, caps.MaxSeq),
		freeSeqs: freeSeqs,
	}, nil
}

// Identity returns the stable ASCII identity binding model hash, llama.cpp version, and context/batch limits.
func (e *LlamaExecutor) Identity() string {
	return e.identity
}

// Capabilities returns the runtime limits probed from the opened llama.cpp context.
func (e *LlamaExecutor) Capabilities() Capabilities {
	return e.caps
}

// VocabSize returns the loaded model's vocabulary size.
func (e *LlamaExecutor) VocabSize() int32 {
	return e.nVocab
}

// Tokenize converts UTF-8 text into model token IDs using llama_tokenize.
func (e *LlamaExecutor) Tokenize(text string, addSpecial, parseSpecial bool) ([]Token, error) {
	if e.closed {
		return nil, ErrClosed
	}
	if len(text) == 0 {
		return nil, nil
	}
	cText := C.CString(text)
	defer C.free(unsafe.Pointer(cText))
	addSp, parseSp := C.int(0), C.int(0)
	if addSpecial {
		addSp = 1
	}
	if parseSpecial {
		parseSp = 1
	}

	// llama_tokenize returns the token count, or the negated count if the
	// buffer is too small; both the peek call (nil buffer) and the real call
	// below use that convention.
	n := C.skra_tokenize(e.ctx, cText, C.int32_t(len(text)), nil, 0, addSp, parseSp)
	if n == 0 {
		return nil, nil
	}
	need := int32(n)
	if need < 0 {
		need = -need
	}
	out := make([]Token, need)
	got := C.skra_tokenize(
		e.ctx, cText, C.int32_t(len(text)),
		(*C.int32_t)(unsafe.Pointer(&out[0])), C.int32_t(len(out)),
		addSp, parseSp,
	)
	if got < 0 {
		return nil, fmt.Errorf("%w: llama_tokenize failed (%d)", ErrInvalid, int(got))
	}
	return out[:got], nil
}

// Detokenize converts token IDs back to UTF-8 text using llama_detokenize.
func (e *LlamaExecutor) Detokenize(tokens []Token) (string, error) {
	if e.closed {
		return "", ErrClosed
	}
	if len(tokens) == 0 {
		return "", nil
	}
	tokPtr := (*C.int32_t)(unsafe.Pointer(&tokens[0]))
	// llama_detokenize returns the byte count, or the negated count if the
	// buffer is too small; both calls below use that convention.
	n := C.skra_detokenize(e.ctx, tokPtr, C.int32_t(len(tokens)), nil, 0)
	if n == 0 {
		return "", nil
	}
	need := int32(n)
	if need < 0 {
		need = -need
	}
	buf := make([]byte, need)
	got := C.skra_detokenize(e.ctx, tokPtr, C.int32_t(len(tokens)), (*C.char)(unsafe.Pointer(&buf[0])), C.int32_t(len(buf)))
	if got < 0 {
		return "", fmt.Errorf("%w: llama_detokenize failed (%d)", ErrInvalid, int(got))
	}
	return string(buf[:got]), nil
}

// Open binds slot to a free llama.cpp sequence and clears its KV state. When
// from is non-nil, Open verifies the SKLL v2 CRC, identity, cursor, and
// PrefixHash before loading native KV state; failures leave the slot closed.
func (e *LlamaExecutor) Open(slot SlotID, from *Checkpoint) error {
	if e.closed {
		return ErrClosed
	}
	if _, exists := e.slots[slot]; exists {
		return ErrAlreadyOpen
	}
	if len(e.freeSeqs) == 0 {
		return ErrSlotLimit
	}
	seqID := e.freeSeqs[len(e.freeSeqs)-1]
	e.freeSeqs = e.freeSeqs[:len(e.freeSeqs)-1]

	// Return seqID to the free pool on any failure below; the happy path
	// records it in e.slots[slot] and clears the guard.
	committed := false
	defer func() {
		if !committed {
			e.freeSeqs = append(e.freeSeqs, seqID)
		}
	}()

	if rc := C.skra_seq_clear(e.ctx, C.int32_t(seqID)); rc != C.SKRA_OK {
		return mapShimErr(rc)
	}

	var restoredTokens []Token
	if from != nil {
		tokens, rawState, err := decodeLlamaCheckpoint(from, e.identity, e.nVocab)
		if err != nil {
			return err
		}
		if uint32(len(tokens)) > e.caps.MaxCtxPerSeq {
			return ErrNoKVSlot
		}
		if len(rawState) == 0 {
			return fmt.Errorf("%w: empty native state payload", ErrCheckpointCorrupt)
		}
		rc := C.skra_seq_state_load(
			e.ctx,
			C.int32_t(seqID),
			(*C.uint8_t)(unsafe.Pointer(&rawState[0])),
			C.size_t(len(rawState)),
			C.int32_t(from.Cursor),
		)
		if rc != C.SKRA_OK {
			_ = C.skra_seq_clear(e.ctx, C.int32_t(seqID))
			return fmt.Errorf("%w: native restore failed (%v)", ErrCheckpointCorrupt, mapShimErr(rc))
		}
		restoredTokens = tokens
	}

	e.slots[slot] = &llamaSlot{seqID: seqID, tokens: restoredTokens}
	committed = true
	return nil
}

// Feed evaluates prompt or replay tokens without sampling logits. On abort or
// fatal error, slot mirrors are resynced to llama.cpp pos_max so Rollback sees
// the actual KV cursor.
func (e *LlamaExecutor) Feed(chunks []FeedChunk) error {
	if e.closed {
		return ErrClosed
	}
	if len(chunks) == 0 {
		return fmt.Errorf("%w: empty feed batch", ErrInvalid)
	}

	var total uint32
	expected := make(map[SlotID]Pos, len(chunks))
	for _, ch := range chunks {
		st, ok := e.slots[ch.Slot]
		if !ok {
			return fmt.Errorf("%w: slot %d", ErrNotOpen, ch.Slot)
		}
		if len(ch.Tokens) == 0 {
			return fmt.Errorf("%w: empty token slice for slot %d", ErrInvalid, ch.Slot)
		}
		expPos, seen := expected[ch.Slot]
		if !seen {
			expPos = Pos(len(st.tokens))
		}
		if ch.StartPos != expPos {
			return fmt.Errorf("%w: slot %d got pos %d want %d", ErrPosMismatch, ch.Slot, ch.StartPos, expPos)
		}
		n := uint32(len(ch.Tokens))
		total += n
		if total > e.caps.MaxBatchTokens {
			return ErrBatchTooLarge
		}
		if uint32(expPos)+n > e.caps.MaxCtxPerSeq {
			return ErrNoKVSlot
		}
		for _, tok := range ch.Tokens {
			if tok < 0 || int32(tok) >= e.nVocab {
				return fmt.Errorf("%w: token %d out of vocab [0,%d)", ErrInvalid, tok, e.nVocab)
			}
		}
		expected[ch.Slot] = expPos + Pos(n)
	}

	cItems := make([]C.skra_feed_token, 0, total)
	for _, ch := range chunks {
		st := e.slots[ch.Slot]
		for i, tok := range ch.Tokens {
			cItems = append(cItems, C.skra_feed_token{
				seq_id: C.int32_t(st.seqID),
				pos:    C.int32_t(ch.StartPos + Pos(i)),
				token:  C.int32_t(tok),
			})
		}
	}

	rc := C.skra_feed_batch(e.ctx, &cItems[0], C.int32_t(len(cItems)))
	if rc != C.SKRA_OK {
		// On abort or fatal error, llama_process may leave partially processed ubatches
		// in KV memory; sync our slot mirror lengths against actual pos_max so Rollback
		// knows the true memory cursor.
		if rc == C.SKRA_ERR_ABORTED || rc == C.SKRA_ERR_FATAL {
			e.resyncDirtySlots(chunks)
		}
		return mapShimErr(rc)
	}

	for _, ch := range chunks {
		st := e.slots[ch.Slot]
		st.tokens = append(st.tokens, ch.Tokens...)
	}
	return nil
}

// resyncDirtySlots re-pairs each slot's token mirror with the KV after a
// failed (aborted or fatal) Feed. The mirror is only appended to after a
// successful Feed, so a failed Feed leaves it at its pre-feed length; the
// native cache may hold fewer tokens (the feed or its cleanup removed some).
// The mirror is therefore truncated down to the native pos_max + 1 when that is
// shorter; it is never extended, and it is left unchanged when the position
// query fails or the native length is not shorter.
func (e *LlamaExecutor) resyncDirtySlots(chunks []FeedChunk) {
	seen := make(map[SlotID]struct{}, len(chunks))
	for _, ch := range chunks {
		if _, ok := seen[ch.Slot]; ok {
			continue
		}
		seen[ch.Slot] = struct{}{}
		st := e.slots[ch.Slot]
		var pmin, pmax C.int32_t
		if C.skra_seq_pos(e.ctx, C.int32_t(st.seqID), &pmin, &pmax) == C.SKRA_OK {
			actualLen := int(pmax) + 1
			if actualLen < 0 {
				actualLen = 0
			}
			if actualLen < len(st.tokens) {
				st.tokens = st.tokens[:actualLen]
			}
		}
	}
}

// Step runs one greedy decode step per input slot and returns provisional next tokens.
func (e *LlamaExecutor) Step(inputs []StepInput) ([]StepOutput, error) {
	if e.closed {
		return nil, ErrClosed
	}
	if len(inputs) == 0 {
		return nil, fmt.Errorf("%w: empty step batch", ErrInvalid)
	}
	if uint32(len(inputs)) > e.caps.MaxBatchTokens {
		return nil, ErrBatchTooLarge
	}

	seen := make(map[SlotID]struct{}, len(inputs))
	cIn := make([]C.skra_step_in, len(inputs))
	for i, in := range inputs {
		if _, dup := seen[in.Slot]; dup {
			return nil, fmt.Errorf("%w: duplicate slot %d in step batch", ErrInvalid, in.Slot)
		}
		seen[in.Slot] = struct{}{}
		st, ok := e.slots[in.Slot]
		if !ok {
			return nil, fmt.Errorf("%w: slot %d", ErrNotOpen, in.Slot)
		}
		if in.Pos != Pos(len(st.tokens)) {
			return nil, fmt.Errorf("%w: slot %d got pos %d want %d", ErrPosMismatch, in.Slot, in.Pos, len(st.tokens))
		}
		if uint32(len(st.tokens)+1) > e.caps.MaxCtxPerSeq {
			return nil, ErrNoKVSlot
		}
		if in.Input < 0 || int32(in.Input) >= e.nVocab {
			return nil, fmt.Errorf("%w: token %d out of vocab [0,%d)", ErrInvalid, in.Input, e.nVocab)
		}
		cIn[i] = C.skra_step_in{
			seq_id: C.int32_t(st.seqID),
			pos:    C.int32_t(in.Pos),
			token:  C.int32_t(in.Input),
		}
	}

	cOut := make([]C.skra_step_out, len(inputs))
	rc := C.skra_step_batch(e.ctx, &cIn[0], C.int32_t(len(cIn)), &cOut[0])
	if rc != C.SKRA_OK {
		return nil, mapShimErr(rc)
	}

	outs := make([]StepOutput, len(inputs))
	for i, in := range inputs {
		st := e.slots[in.Slot]
		st.tokens = append(st.tokens, in.Input)
		outs[i] = StepOutput{
			Slot:    in.Slot,
			NextPos: Pos(len(st.tokens)),
			Token:   Token(cOut[i].token),
			EOG:     cOut[i].is_eog != 0,
		}
	}
	return outs, nil
}

// Position queries llama.cpp for slot's current KV cursor (0 when empty).
func (e *LlamaExecutor) Position(slot SlotID) (Pos, error) {
	if e.closed {
		return 0, ErrClosed
	}
	st, ok := e.slots[slot]
	if !ok {
		return 0, fmt.Errorf("%w: slot %d", ErrNotOpen, slot)
	}
	var pmin, pmax C.int32_t
	if rc := C.skra_seq_pos(e.ctx, C.int32_t(st.seqID), &pmin, &pmax); rc != C.SKRA_OK {
		return 0, mapShimErr(rc)
	}
	if pmax < 0 {
		return 0, nil
	}
	return Pos(pmax + 1), nil
}

// Rollback truncates slot's KV cache back to cursor, returning ErrPartialRollback
// if the backend cannot remove a non-zero suffix.
func (e *LlamaExecutor) Rollback(slot SlotID, cursor Pos) error {
	if e.closed {
		return ErrClosed
	}
	st, ok := e.slots[slot]
	if !ok {
		return fmt.Errorf("%w: slot %d", ErrNotOpen, slot)
	}
	if cursor < 0 {
		return fmt.Errorf("%w: negative rollback cursor %d", ErrPosMismatch, cursor)
	}
	var pmin, pmax C.int32_t
	if rc := C.skra_seq_pos(e.ctx, C.int32_t(st.seqID), &pmin, &pmax); rc != C.SKRA_OK {
		return mapShimErr(rc)
	}
	actualLen := int(pmax) + 1
	if actualLen < 0 {
		actualLen = 0
	}
	// effectivePos is the greater of the llama.cpp cursor and our token
	// mirror. They can disagree after a partial Feed: the mirror keeps the
	// pre-abort logical length, but resyncDirtySlots may have truncated it
	// to pos_max, so the KV cursor is the truer bound.
	effectivePos := max(actualLen, len(st.tokens))
	if int(cursor) > effectivePos {
		return fmt.Errorf("%w: rollback cursor %d exceeds slot position %d", ErrPosMismatch, cursor, effectivePos)
	}
	if rc := C.skra_seq_rollback(e.ctx, C.int32_t(st.seqID), C.int32_t(cursor)); rc != C.SKRA_OK {
		return mapShimErr(rc)
	}
	if int(cursor) < len(st.tokens) {
		st.tokens = st.tokens[:cursor]
	}
	return nil
}

// Snapshot writes slot's CRC32C-checked SKLL v2 envelope and opaque llama.cpp
// sequence state to w after checking KV bounds against the token mirror.
func (e *LlamaExecutor) Snapshot(slot SlotID, w io.Writer) (int64, Pos, error) {
	if e.closed {
		return 0, 0, ErrClosed
	}
	if w == nil {
		return 0, 0, fmt.Errorf("%w: nil writer", ErrInvalid)
	}
	st, ok := e.slots[slot]
	if !ok {
		return 0, 0, fmt.Errorf("%w: slot %d", ErrNotOpen, slot)
	}

	var pmin, pmax C.int32_t
	if rc := C.skra_seq_pos(e.ctx, C.int32_t(st.seqID), &pmin, &pmax); rc != C.SKRA_OK {
		return 0, 0, mapShimErr(rc)
	}
	cursor := Pos(len(st.tokens))
	if cursor == 0 {
		if pmax != -1 {
			return 0, 0, fmt.Errorf("%w: empty slot has non-empty KV pos_max=%d", ErrPosMismatch, pmax)
		}
	} else if pmin != 0 || pmax != C.int32_t(cursor-1) {
		return 0, 0, fmt.Errorf("%w: KV bounds [%d,%d] != [0,%d]", ErrPosMismatch, pmin, pmax, cursor-1)
	}

	var stateSize C.size_t
	if rc := C.skra_seq_state_size(e.ctx, C.int32_t(st.seqID), &stateSize); rc != C.SKRA_OK {
		return 0, 0, mapShimErr(rc)
	}
	if stateSize == 0 {
		return 0, 0, fmt.Errorf("%w: zero native sequence state size", ErrCheckpointCorrupt)
	}
	raw := make([]byte, uint64(stateSize))
	var written C.size_t
	if rc := C.skra_seq_state_save(
		e.ctx,
		C.int32_t(st.seqID),
		(*C.uint8_t)(unsafe.Pointer(&raw[0])),
		stateSize,
		&written,
	); rc != C.SKRA_OK {
		return 0, 0, mapShimErr(rc)
	}
	raw = raw[:uint64(written)]

	prefixHash := PrefixHash(st.tokens)
	idBytes := []byte(e.identity)
	if len(idBytes) == 0 || len(idBytes) > math.MaxUint16 {
		return 0, 0, fmt.Errorf("%w: invalid executor identity length %d", ErrCheckpointCorrupt, len(idBytes))
	}
	header := make([]byte, llamaCkptOffID+len(idBytes)+len(st.tokens)*4+8)
	copy(header[llamaCkptOffMagic:llamaCkptOffVersion], llamaCkptMagic[:])
	binary.LittleEndian.PutUint32(header[llamaCkptOffVersion:], llamaCkptVersion)
	binary.LittleEndian.PutUint32(header[llamaCkptOffCursor:], uint32(cursor))
	copy(header[llamaCkptOffPrefix:llamaCkptOffIDLen], prefixHash[:])
	binary.LittleEndian.PutUint16(header[llamaCkptOffIDLen:], uint16(len(idBytes)))
	copy(header[llamaCkptOffID:], idBytes)
	off := llamaCkptOffID + len(idBytes)
	for _, tok := range st.tokens {
		binary.LittleEndian.PutUint32(header[off:off+4], uint32(tok))
		off += 4
	}
	binary.LittleEndian.PutUint64(header[off:off+8], uint64(len(raw)))

	crc := crc32.Checksum(header, crcTable)
	crc = crc32.Update(crc, crcTable, raw)
	var trailer [4]byte
	binary.LittleEndian.PutUint32(trailer[:], crc)

	var total int64
	for _, part := range [][]byte{header, raw, trailer[:]} {
		n, err := w.Write(part)
		total += int64(n)
		if err != nil {
			return total, 0, err
		}
		if n != len(part) {
			return total, 0, io.ErrShortWrite
		}
	}
	return total, cursor, nil
}

func decodeLlamaCheckpoint(ckpt *Checkpoint, expectedIdentity string, nVocab int32) ([]Token, []byte, error) {
	if ckpt.Cursor < 0 {
		return nil, nil, fmt.Errorf("%w: negative cursor", ErrCheckpointCorrupt)
	}
	minBase := llamaCkptOffID + 8 + 4 // fixed header (incl. idLen) + stateLen + CRC32C
	if len(ckpt.Data) < minBase {
		return nil, nil, fmt.Errorf("%w: truncated checkpoint (%d < %d)", ErrCheckpointCorrupt, len(ckpt.Data), minBase)
	}
	if !bytes.Equal(ckpt.Data[llamaCkptOffMagic:llamaCkptOffVersion], llamaCkptMagic[:]) {
		return nil, nil, fmt.Errorf("%w: bad checkpoint magic", ErrCheckpointCorrupt)
	}
	if ver := binary.LittleEndian.Uint32(ckpt.Data[llamaCkptOffVersion:llamaCkptOffCursor]); ver != llamaCkptVersion {
		return nil, nil, fmt.Errorf("%w: unsupported checkpoint version %d", ErrCheckpointCorrupt, ver)
	}
	bodyLen := len(ckpt.Data) - 4
	gotCRC := binary.LittleEndian.Uint32(ckpt.Data[bodyLen:])
	wantCRC := crc32.Checksum(ckpt.Data[:bodyLen], crcTable)
	if gotCRC != wantCRC {
		return nil, nil, fmt.Errorf("%w: checkpoint CRC mismatch", ErrCheckpointCorrupt)
	}
	storedCursor := Pos(binary.LittleEndian.Uint32(ckpt.Data[llamaCkptOffCursor:llamaCkptOffPrefix]))
	if storedCursor != ckpt.Cursor {
		return nil, nil, fmt.Errorf("%w: checkpoint cursor %d != expected %d", ErrCheckpointCorrupt, storedCursor, ckpt.Cursor)
	}
	if !bytes.Equal(ckpt.Data[llamaCkptOffPrefix:llamaCkptOffIDLen], ckpt.PrefixHash[:]) {
		return nil, nil, fmt.Errorf("%w: checkpoint prefix hash does not match log", ErrCheckpointCorrupt)
	}
	idLen := int(binary.LittleEndian.Uint16(ckpt.Data[llamaCkptOffIDLen:llamaCkptOffID]))
	off := llamaCkptOffID
	if idLen == 0 || idLen > bodyLen-off-8 {
		return nil, nil, fmt.Errorf("%w: invalid checkpoint identity length %d", ErrCheckpointCorrupt, idLen)
	}
	storedIdentity := string(ckpt.Data[off : off+idLen])
	if storedIdentity != expectedIdentity {
		return nil, nil, fmt.Errorf("%w: checkpoint identity %q != executor %q", ErrCheckpointCorrupt, storedIdentity, expectedIdentity)
	}
	off += idLen
	tokBytes := int(ckpt.Cursor) * 4
	if tokBytes < 0 || tokBytes > bodyLen-off-8 {
		return nil, nil, fmt.Errorf("%w: truncated checkpoint token table", ErrCheckpointCorrupt)
	}
	tokens := make([]Token, ckpt.Cursor)
	for i := range tokens {
		tok := Token(binary.LittleEndian.Uint32(ckpt.Data[off : off+4]))
		if tok < 0 || int32(tok) >= nVocab {
			return nil, nil, fmt.Errorf("%w: checkpoint token %d out of vocab", ErrCheckpointCorrupt, tok)
		}
		tokens[i] = tok
		off += 4
	}
	if PrefixHash(tokens) != ckpt.PrefixHash {
		return nil, nil, fmt.Errorf("%w: checkpoint token prefix hash mismatch", ErrCheckpointCorrupt)
	}
	stateLen := binary.LittleEndian.Uint64(ckpt.Data[off : off+8])
	off += 8
	if uint64(bodyLen-off) != stateLen {
		return nil, nil, fmt.Errorf("%w: checkpoint state length mismatch", ErrCheckpointCorrupt)
	}
	return tokens, ckpt.Data[off : off+int(stateLen)], nil
}

// RequestAbort sets the atomic abort flag for an in-flight Feed or Step. It
// may run concurrently with Feed/Step, and is serialized against Shutdown by
// abortMu so a close cannot free the context while the flag is being set.
func (e *LlamaExecutor) RequestAbort() {
	e.abortMu.RLock()
	defer e.abortMu.RUnlock()
	if !e.closed && e.ctx != nil {
		C.skra_ctx_set_abort(e.ctx, 1)
	}
}

// Close clears slot's KV sequence and returns its sequence ID to the free pool.
func (e *LlamaExecutor) Close(slot SlotID) error {
	if e.closed {
		return ErrClosed
	}
	st, ok := e.slots[slot]
	if !ok {
		return fmt.Errorf("%w: slot %d", ErrNotOpen, slot)
	}
	rc := C.skra_seq_clear(e.ctx, C.int32_t(st.seqID))
	delete(e.slots, slot)
	e.freeSeqs = append(e.freeSeqs, st.seqID)
	return mapShimErr(rc)
}

// Shutdown frees the native llama.cpp context and model. Subsequent calls return ErrClosed.
func (e *LlamaExecutor) Shutdown() error {
	e.abortMu.Lock()
	defer e.abortMu.Unlock()
	if e.closed {
		return ErrClosed
	}
	e.closed = true
	C.skra_ctx_close(e.ctx)
	e.ctx = nil
	e.slots = nil
	e.freeSeqs = nil
	return nil
}

// LlamaVocab loads only the vocabulary metadata of a GGUF model (vocab_only=true,
// no weights) so tools like skra-gen read can detokenize committed TOKENS records
// quickly without allocating model weights or KV caches. Callers MUST call Close
// and must not share a LlamaVocab concurrently.
type LlamaVocab struct {
	v      *C.skra_vocab
	closed bool
}

// OpenLlamaVocab opens a vocab-only handle for modelPath.
func OpenLlamaVocab(modelPath string, quiet bool) (*LlamaVocab, error) {
	if modelPath == "" {
		return nil, fmt.Errorf("%w: model path required", ErrConfig)
	}
	quietFlag := C.int(0)
	if quiet {
		quietFlag = 1
	}
	llamaBackendOnce.Do(func() {
		C.skra_llama_backend_init(quietFlag)
	})
	cPath := C.CString(modelPath)
	defer C.free(unsafe.Pointer(cPath))
	var v *C.skra_vocab
	if rc := C.skra_vocab_open(cPath, quietFlag, &v); rc != C.SKRA_OK {
		return nil, mapShimErr(rc)
	}
	return &LlamaVocab{v: v}, nil
}

// Detokenize converts token IDs into UTF-8 text via llama_detokenize.
func (v *LlamaVocab) Detokenize(tokens []Token) (string, error) {
	if v.closed {
		return "", ErrClosed
	}
	if len(tokens) == 0 {
		return "", nil
	}
	tokPtr := (*C.int32_t)(unsafe.Pointer(&tokens[0]))
	// llama_detokenize returns the byte count, or the negated count if the
	// buffer is too small; both calls below use that convention.
	n := C.skra_vocab_detokenize(v.v, tokPtr, C.int32_t(len(tokens)), nil, 0)
	if n == 0 {
		return "", nil
	}
	need := int32(n)
	if need < 0 {
		need = -need
	}
	buf := make([]byte, need)
	got := C.skra_vocab_detokenize(v.v, tokPtr, C.int32_t(len(tokens)), (*C.char)(unsafe.Pointer(&buf[0])), C.int32_t(len(buf)))
	if got < 0 {
		return "", fmt.Errorf("%w: llama_detokenize failed (%d)", ErrInvalid, int(got))
	}
	return string(buf[:got]), nil
}

// Close releases the vocab-only model handle.
func (v *LlamaVocab) Close() error {
	if v.closed {
		return ErrClosed
	}
	v.closed = true
	C.skra_vocab_close(v.v)
	v.v = nil
	return nil
}
