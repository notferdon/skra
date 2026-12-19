package skra

import (
	"bytes"
	"crypto/sha256"
	"encoding/binary"
	"errors"
	"fmt"
	"io"
)

// ReplayPair is one committed (reserved input, committed output) pair of a
// slot's current generation, in logical-offset order.
type ReplayPair struct {
	Input  []byte
	Output []byte
}

// CheckpointCandidate is a CKPT record the Store found in the log for a slot's
// current generation. Offset is the number of committed pairs the checkpoint
// covers. Data is nil when the store-level checks failed (file missing, wrong
// size or SHA-256); the session must then skip the candidate.
type CheckpointCandidate struct {
	Offset uint64
	Meta   []byte
	Data   []byte
}

// RecoveryResult reports how RecoverSlot rebuilt a slot.
type RecoveryResult struct {
	Used int // Index into candidates of the restored checkpoint, or -1.
	// CheckpointCursor is the slot cursor (the SlotCursor unit) the restored
	// checkpoint covered, or 0 when no checkpoint was restored.
	CheckpointCursor uint64
	ReplayedTokens   uint64     // Tokens fed into the executor after the checkpoint cursor.
	FeedCalls        uint64     // TokenExecutor.Feed calls made by the replay.
	Mode             ReplayMode // Replay mode actually used for the tail.
}

// replaySegment is a KV range fed by one committed pair, and its shape.
type replaySegment struct {
	start  Pos
	n      int
	single bool // decode tokens: originally one token per call
}

// RecoverySession is an optional Session extension. When a Session implements
// it, Open defers all executor work during the log scan and rebuilds each
// active slot after the new epoch is durable:
//
//  1. VerifyHistory checks the committed pairs of a finished generation
//     without touching executor state (a finished slot needs no KV state).
//  2. RecoverSlot opens the slot, restores the newest candidate whose cursor
//     and prefix hash match the history, then feeds the remaining logged tokens.
//     A candidate that does not match is skipped; with none it starts empty.
//     It never derives output from a checkpoint: the log stays authoritative.
//  3. SnapshotSlot and SlotCursor serve the live checkpoint rule.
type RecoverySession interface {
	VerifyHistory(history []ReplayPair) error
	RecoverSlot(slot SlotID, history []ReplayPair, candidates []CheckpointCandidate, mode ReplayMode) (RecoveryResult, error)
	SnapshotSlot(slot SlotID, w io.Writer) (meta []byte, err error)
	SlotCursor(slot SlotID) (uint64, error)
}

var _ RecoverySession = (*tokenChunkSession)(nil)

// tokenMetaSize is the token session's CKPT meta:
//
//	version u8 | logical token count u32 | PrefixHash [32] | EOG flag u8
const (
	tokenMetaSize = 1 + 4 + 32 + 1

	tokenMetaOffVersion = 0
	tokenMetaOffCount   = 1  // 4 bytes, uint32 LE
	tokenMetaOffHash    = 5  // 32 bytes
	tokenMetaOffEOG     = 37 // 1 byte, 0 or 1
	tokenMetaVersion    = 1
)

func encodeTokenMeta(tokens []Token, eog bool) []byte {
	meta := make([]byte, tokenMetaSize)
	meta[tokenMetaOffVersion] = tokenMetaVersion
	binary.LittleEndian.PutUint32(meta[tokenMetaOffCount:], uint32(len(tokens)))
	hash := PrefixHash(tokens)
	copy(meta[tokenMetaOffHash:tokenMetaOffEOG], hash[:])
	if eog {
		meta[tokenMetaOffEOG] = 1
	}
	return meta
}

// tokenHistory derives the logical token sequence purely from the log.
type tokenHistory struct {
	tokens []Token
	lens   []int           // lens[k] = logical tokens after k committed pairs.
	eogs   []bool          // eogs[k] = EOG reached after k committed pairs.
	segs   []replaySegment // KV range each pair fed, in order
}

// kvOf is the KV cursor for n logical tokens: all but the pending trigger.
func kvOf(n int) Pos {
	if n == 0 {
		return 0
	}
	return Pos(n - 1)
}

// deriveTokenHistory re-checks every committed pair structurally (the same
// admissibility rules as Validate and Replay) without calling the executor.
func (s *tokenChunkSession) deriveTokenHistory(history []ReplayPair) (tokenHistory, error) {
	h := tokenHistory{lens: []int{0}, eogs: []bool{false}}
	eog := false
	for i, pair := range history {
		if len(pair.Input) == 0 {
			return h, fmt.Errorf("pair %d: %w: empty token-chunk input", i, ErrInvalid)
		}
		if eog {
			return h, fmt.Errorf("pair %d: %w: input after EOG", i, ErrInvalid)
		}
		switch pair.Input[0] {
		case tokenOpFeed:
			tokens, err := DecodeTokenFeed(pair.Input)
			if err != nil {
				return h, fmt.Errorf("pair %d: %w", i, err)
			}
			if uint32(len(tokens)) > s.caps.MaxBatchTokens {
				return h, fmt.Errorf("pair %d: %w", i, ErrBatchTooLarge)
			}
			if len(pair.Output) != 0 {
				return h, fmt.Errorf("pair %d: feed commit must not carry output bytes", i)
			}
			h.tokens = append(h.tokens, tokens...)
		case tokenOpStep:
			maxTokens, err := DecodeTokenStep(pair.Input)
			if err != nil {
				return h, fmt.Errorf("pair %d: %w", i, err)
			}
			if len(h.tokens) == 0 {
				return h, fmt.Errorf("pair %d: step before any fed token", i)
			}
			rec, err := DecodeTokensRecord(pair.Output)
			if err != nil {
				return h, fmt.Errorf("pair %d: invalid committed TOKENS record: %w", i, err)
			}
			if rec.StartPos != Pos(len(h.tokens)) {
				return h, fmt.Errorf("pair %d: TOKENS start pos %d != expected %d", i, rec.StartPos, len(h.tokens))
			}
			if uint32(len(rec.Tokens)) > maxTokens {
				return h, fmt.Errorf("pair %d: TOKENS count %d exceeds requested %d", i, len(rec.Tokens), maxTokens)
			}
			h.tokens = append(h.tokens, rec.Tokens...)
			if PrefixHash(h.tokens) != rec.PrefixHash {
				return h, fmt.Errorf("pair %d: committed TOKENS prefix hash mismatch", i)
			}
			eog = rec.EOG
		default:
			return h, fmt.Errorf("pair %d: %w: unknown token-chunk op %d", i, ErrInvalid, pair.Input[0])
		}
		if len(h.tokens) > 0 && uint32(len(h.tokens)-1) > s.caps.MaxCtxPerSeq {
			return h, fmt.Errorf("pair %d: %w: %w", i, ErrCapacity, ErrNoKVSlot)
		}
		// Before appending the new length, record the KV range this pair fed.
		prevLen := h.lens[len(h.lens)-1]
		prevKV := kvOf(prevLen)
		newKV := kvOf(len(h.tokens))
		h.segs = append(h.segs, replaySegment{
			start:  prevKV,
			n:      int(newKV - prevKV),
			single: pair.Input[0] == tokenOpStep,
		})
		h.lens = append(h.lens, len(h.tokens))
		h.eogs = append(h.eogs, eog)
	}
	return h, nil
}

func (s *tokenChunkSession) VerifyHistory(history []ReplayPair) error {
	_, err := s.deriveTokenHistory(history)
	return err
}

func (s *tokenChunkSession) SlotCursor(slot SlotID) (uint64, error) {
	st, ok := s.slots[slot]
	if !ok {
		return 0, fmt.Errorf("%w: slot %d", ErrNotOpen, slot)
	}
	return uint64(len(st.logicalTokens)), nil
}

// SnapshotSlot writes the executor's KV snapshot (cursor = kvPos) and returns
// meta binding it to the logical prefix it was taken at.
func (s *tokenChunkSession) SnapshotSlot(slot SlotID, w io.Writer) ([]byte, error) {
	st, ok := s.slots[slot]
	if !ok {
		return nil, fmt.Errorf("%w: slot %d", ErrNotOpen, slot)
	}
	if len(st.logicalTokens) == 0 {
		return nil, fmt.Errorf("%w: empty slot has nothing to checkpoint", ErrInvalid)
	}
	_, cursor, err := s.exec.Snapshot(slot, w)
	if err != nil {
		return nil, err
	}
	if cursor != st.kvPos {
		return nil, fmt.Errorf("%w: snapshot cursor %d != slot cursor %d", ErrPosMismatch, cursor, st.kvPos)
	}
	return encodeTokenMeta(st.logicalTokens, st.eogReached), nil
}

// checkCandidate reports why a candidate cannot be used, or the KV cursor
// it restores to.
func (h tokenHistory) checkCandidate(c CheckpointCandidate) (Pos, error) {
	if c.Data == nil {
		return 0, errors.New("checkpoint file missing or failed store checks")
	}
	if c.Offset == 0 || c.Offset >= uint64(len(h.lens)) {
		return 0, fmt.Errorf("checkpoint offset %d outside committed history %d", c.Offset, len(h.lens)-1)
	}
	if len(c.Meta) != tokenMetaSize || c.Meta[tokenMetaOffVersion] != tokenMetaVersion {
		return 0, errors.New("checkpoint meta format")
	}
	n := h.lens[c.Offset]
	storedN := binary.LittleEndian.Uint32(c.Meta[tokenMetaOffCount:tokenMetaOffHash])
	if int(storedN) != n || n == 0 {
		return 0, fmt.Errorf("checkpoint cursor %d != log cursor %d", storedN, n)
	}
	want := PrefixHash(h.tokens[:n])
	if !bytes.Equal(c.Meta[tokenMetaOffHash:tokenMetaOffEOG], want[:]) {
		return 0, errors.New("checkpoint prefix hash does not match the log")
	}
	// EOG byte must be 0/1 and match the log; check range first for format errors.
	if c.Meta[tokenMetaOffEOG] > 1 || (c.Meta[tokenMetaOffEOG] == 1) != h.eogs[c.Offset] {
		return 0, errors.New("checkpoint EOG flag does not match the log")
	}
	return Pos(n - 1), nil
}

func (s *tokenChunkSession) RecoverSlot(slot SlotID, history []ReplayPair, candidates []CheckpointCandidate, mode ReplayMode) (RecoveryResult, error) {
	res := RecoveryResult{Used: -1}
	if _, open := s.slots[slot]; open {
		return res, fmt.Errorf("%w: slot %d", ErrAlreadyOpen, slot)
	}
	h, err := s.deriveTokenHistory(history)
	if err != nil {
		return res, err
	}
	kvTarget := Pos(0)
	if len(h.tokens) > 0 {
		kvTarget = Pos(len(h.tokens) - 1)
	}

	opened := false
	start := Pos(0)
	for i := len(candidates) - 1; i >= 0 && !opened; i-- {
		cursor, err := h.checkCandidate(candidates[i])
		if err != nil || cursor > kvTarget {
			continue
		}
		ck := &Checkpoint{Cursor: cursor, PrefixHash: PrefixHash(h.tokens[:cursor]), Data: candidates[i].Data}
		if err := s.exec.Open(slot, ck); err != nil {
			continue // corrupt or incompatible: fall back to an older one or to replay
		}
		if pos, err := s.exec.Position(slot); err != nil || pos != cursor {
			_ = s.exec.Close(slot)
			continue
		}
		opened, start, res.Used = true, cursor, i
		res.CheckpointCursor = uint64(cursor) + 1 // cursor is Pos(n-1) for an n-token checkpoint
	}
	if !opened {
		if err := s.exec.Open(slot, nil); err != nil {
			return res, wrapTokenErr(err)
		}
	}
	faultAt("recover-restore") // test injection point: fail after restore, before tail replay
	fail := func(err error) (RecoveryResult, error) {
		_ = s.exec.Close(slot)
		return res, wrapTokenErr(err)
	}

	res.Mode = mode
	feed := func(from Pos, toks []Token) error {
		if err := s.exec.Feed([]FeedChunk{{Slot: slot, StartPos: from, Tokens: toks}}); err != nil {
			return err
		}
		res.FeedCalls++
		faultAt("recover-tail") // test injection point: fail after a tail feed
		return nil
	}
	switch mode {
	case ReplayFaithful:
		for _, seg := range h.segs {
			end := seg.start + Pos(seg.n)
			if seg.n == 0 || end <= start {
				continue
			}
			from := max(seg.start, start) // a checkpoint sits on a pair boundary; max() is defensive
			if seg.single {
				for p := from; p < end; p++ {
					if err := feed(p, h.tokens[p:p+1]); err != nil {
						return fail(err)
					}
				}
			} else if err := feed(from, h.tokens[from:end]); err != nil {
				return fail(err)
			}
		}
	case ReplayFast, ReplayExact:
		step := int(s.caps.MaxBatchTokens)
		if mode == ReplayExact {
			step = 1
		}
		tail := h.tokens[start:kvTarget]
		for off := 0; off < len(tail); off += step {
			end := min(off+step, len(tail))
			if err := feed(start+Pos(off), tail[off:end]); err != nil {
				return fail(err)
			}
		}
	default:
		return fail(fmt.Errorf("%w: replay mode %d", ErrConfig, mode))
	}
	res.ReplayedTokens = uint64(kvTarget - start)
	if pos, err := s.exec.Position(slot); err != nil {
		return fail(err)
	} else if pos != kvTarget {
		return fail(fmt.Errorf("%w: recovered cursor %d != %d", ErrPosMismatch, pos, kvTarget))
	}
	st := &tokenSlotState{kvPos: kvTarget, logicalTokens: h.tokens, eogReached: h.eogs[len(h.eogs)-1]}
	if len(h.tokens) > 0 {
		st.hasTrigger, st.trigger = true, h.tokens[len(h.tokens)-1]
	}
	s.slots[slot] = st
	return res, nil
}

// CKPT record data (inside a frameCkpt entry whose key is the slot's
// (ID, generation, next offset) at checkpoint time):
//
//	version u8 = 1 | file size u64 | file SHA-256 [32] | name length u8 | name |
//	meta length u16 | session meta
const (
	ckptRecordVersion = 1

	ckptRecOffVersion = 0
	ckptRecOffSize    = 1  // 8 bytes, uint64 LE
	ckptRecOffSum     = 9  // 32 bytes
	ckptRecOffNameLen = 41 // 1 byte
	ckptRecOffName    = 42
)

type ckptRecord struct {
	size uint64
	sum  [32]byte
	name string
	meta []byte
}

func (c ckptRecord) encode() []byte {
	b := make([]byte, ckptRecOffName+len(c.name)+2+len(c.meta))
	b[ckptRecOffVersion] = ckptRecordVersion
	binary.LittleEndian.PutUint64(b[ckptRecOffSize:], c.size)
	copy(b[ckptRecOffSum:], c.sum[:])
	b[ckptRecOffNameLen] = byte(len(c.name))
	copy(b[ckptRecOffName:], c.name)
	off := ckptRecOffName + len(c.name)
	binary.LittleEndian.PutUint16(b[off:], uint16(len(c.meta)))
	copy(b[off+2:], c.meta)
	return b
}

func validCkptName(name string) bool {
	if len(name) == 0 || len(name) > 200 || name[0] == '.' {
		return false
	}
	for i := 0; i < len(name); i++ {
		c := name[i]
		if !(c >= 'a' && c <= 'z' || c >= 'A' && c <= 'Z' || c >= '0' && c <= '9' || c == '.' || c == '_' || c == '-') {
			return false
		}
	}
	return true
}

func decodeCkptRecord(data []byte) (ckptRecord, error) {
	var c ckptRecord
	if len(data) < ckptRecOffNameLen+1 || data[ckptRecOffVersion] != ckptRecordVersion {
		return c, fmt.Errorf("%w: CKPT record header", ErrCorrupt)
	}
	c.size = binary.LittleEndian.Uint64(data[ckptRecOffSize:ckptRecOffSum])
	copy(c.sum[:], data[ckptRecOffSum:ckptRecOffNameLen])
	nameLen := int(data[ckptRecOffNameLen])
	if len(data) < ckptRecOffName+nameLen+2 {
		return c, fmt.Errorf("%w: CKPT record name", ErrCorrupt)
	}
	c.name = string(data[ckptRecOffName : ckptRecOffName+nameLen])
	metaOff := ckptRecOffName + nameLen
	metaLen := int(binary.LittleEndian.Uint16(data[metaOff:]))
	if len(data) != metaOff+2+metaLen || !validCkptName(c.name) {
		return c, fmt.Errorf("%w: CKPT record layout", ErrCorrupt)
	}
	c.meta = bytes.Clone(data[metaOff+2:])
	return c, nil
}

func fileSum(data []byte) [32]byte { return sha256.Sum256(data) }

// Checkpoint file layout: a store header binding the file to the
// executor identity it was written by, then the executor's snapshot bytes.
//
//	magic "SKCF" | version u8 = 1 | identity length u8 | identity | executor snapshot
//
// The executor identity covers the model hash, the context parameters and the
// llama.cpp version string (see NewLlamaExecutor for the exact list), so a
// snapshot from a different model or configuration is never loaded even when
// its token prefix matches the log. Provenance scope: it does NOT bind the
// thread count, the CPU model/ISA, or a pinned llama.cpp commit (the version
// string is what the library reports, not a commit hash), so it cannot detect
// numeric drift from those. The CKPT record's size and
// SHA-256 cover the whole file, header included.
var ckptFileMagic = [4]byte{'S', 'K', 'C', 'F'}

const ckptFileVersion = 1

func wrapCheckpointFile(identity string, snapshot []byte) []byte {
	b := make([]byte, 0, 6+len(identity)+len(snapshot))
	b = append(b, ckptFileMagic[:]...)
	b = append(b, ckptFileVersion, byte(len(identity)))
	b = append(b, identity...)
	return append(b, snapshot...)
}

// unwrapCheckpointFile returns the executor snapshot when the header is
// well-formed and names exactly identity.
func unwrapCheckpointFile(data []byte, identity string) ([]byte, bool) {
	if len(data) < 6 || !bytes.Equal(data[:4], ckptFileMagic[:]) || data[4] != ckptFileVersion {
		return nil, false
	}
	n := int(data[5])
	if len(data) < 6+n || string(data[6:6+n]) != identity || len(data) == 6+n {
		return nil, false
	}
	return data[6+n:], true
}
