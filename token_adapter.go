package skra

import (
	"errors"
	"fmt"
	"slices"
	"sync"
)

// TokenChunkExecutor adapts a TokenExecutor factory into Skra's Executor and
// Session interfaces. Identity is fixed at construction; NewSession is safe
// across opens and reuses the initial factory instance once.
type TokenChunkExecutor struct {
	mu       sync.Mutex
	identity string
	factory  func() (TokenExecutor, error)
	first    TokenExecutor
}

var _ Executor = (*TokenChunkExecutor)(nil)

// NewTokenChunkExecutor wraps a TokenExecutor factory. It invokes factory once
// to validate and capture Identity, reusing that instance for the first Store
// session and calling factory again on subsequent Store.Open reopens.
func NewTokenChunkExecutor(factory func() (TokenExecutor, error)) (*TokenChunkExecutor, error) {
	if factory == nil {
		return nil, fmt.Errorf("%w: nil token executor factory", ErrConfig)
	}
	first, err := factory()
	if err != nil {
		return nil, err
	}
	if first == nil {
		return nil, fmt.Errorf("%w: factory returned nil token executor", ErrConfig)
	}
	id := first.Identity()
	if !ValidIdentity(id) {
		_ = first.Shutdown()
		return nil, fmt.Errorf("%w: invalid token executor identity", ErrConfig)
	}
	return &TokenChunkExecutor{
		identity: id,
		factory:  factory,
		first:    first,
	}, nil
}

// Identity returns the validated TokenExecutor identity captured at construction.
func (e *TokenChunkExecutor) Identity() string {
	return e.identity
}

// NewSession returns an isolated Session backed by a TokenExecutor whose
// identity MUST match e.Identity().
func (e *TokenChunkExecutor) NewSession(maxSlots uint16) (Session, error) {
	e.mu.Lock()
	exec := e.first
	e.first = nil
	e.mu.Unlock()

	if exec == nil {
		var err error
		exec, err = e.factory()
		if err != nil {
			return nil, err
		}
		if exec == nil {
			return nil, fmt.Errorf("%w: factory returned nil token executor", ErrConfig)
		}
		if exec.Identity() != e.identity {
			_ = exec.Shutdown()
			return nil, fmt.Errorf("%w: token executor identity changed across sessions", ErrConfig)
		}
	}
	caps := exec.Capabilities()
	if caps.MaxSeq == 0 || caps.MaxBatchTokens == 0 || caps.MaxCtxCells == 0 {
		_ = exec.Shutdown()
		return nil, fmt.Errorf("%w: invalid token executor capabilities", ErrConfig)
	}
	return &tokenChunkSession{
		exec:  exec,
		caps:  caps,
		slots: make(map[SlotID]*tokenSlotState, maxSlots),
	}, nil
}

type tokenSlotSnapshot struct {
	kvPos      Pos
	hasTrigger bool
	trigger    Token
	logicalLen int
	eogReached bool
}

type tokenSlotState struct {
	kvPos         Pos
	hasTrigger    bool
	trigger       Token
	logicalTokens []Token
	eogReached    bool
	hasRollback   bool
	rollback      tokenSlotSnapshot
}

func (st *tokenSlotState) captureRollback() {
	st.hasRollback = true
	st.rollback = tokenSlotSnapshot{
		kvPos:      st.kvPos,
		hasTrigger: st.hasTrigger,
		trigger:    st.trigger,
		logicalLen: len(st.logicalTokens),
		eogReached: st.eogReached,
	}
}

type tokenTxSlot struct {
	kvPos         Pos
	hasTrigger    bool
	trigger       Token
	logicalTokens []Token
	eogReached    bool
}

type tokenChunkSession struct {
	exec       TokenExecutor
	caps       Capabilities
	slots      map[SlotID]*tokenSlotState
	inTx       bool
	txSlots    map[SlotID]tokenTxSlot
	txReopened map[SlotID]bool
}

var (
	_ Session              = (*tokenChunkSession)(nil)
	_ BatchSession         = (*tokenChunkSession)(nil)
	_ TransactionalSession = (*tokenChunkSession)(nil)
)

func (s *tokenChunkSession) BeginTx() {
	s.inTx = true
	s.txSlots = make(map[SlotID]tokenTxSlot, len(s.slots))
	s.txReopened = make(map[SlotID]bool)
	for id, st := range s.slots {
		s.txSlots[id] = tokenTxSlot{
			kvPos:         st.kvPos,
			hasTrigger:    st.hasTrigger,
			trigger:       st.trigger,
			logicalTokens: slices.Clone(st.logicalTokens),
			eogReached:    st.eogReached,
		}
	}
}

func (s *tokenChunkSession) CommitTx() {
	s.inTx = false
	s.txSlots = nil
	s.txReopened = nil
	for _, st := range s.slots {
		st.hasRollback = false
	}
}

// RollbackTx restores all slots to their BeginTx cursors. It handles three
// cases: slots opened during the transaction are closed and dropped; slots
// closed during the transaction (or closed and reopened, txReopened) are
// reopened/cleared and re-fed from logicalTokens; unchanged slots are rolled
// back in place (with a clear-and-replay fallback for ErrPartialRollback).
func (s *tokenChunkSession) RollbackTx() error {
	if !s.inTx {
		return nil
	}
	var firstErr error
	// (1) Opened during the transaction: close the backend and drop it.
	for id := range s.slots {
		if _, existed := s.txSlots[id]; !existed {
			if err := s.exec.Close(id); err != nil && firstErr == nil {
				firstErr = err
			}
			delete(s.slots, id)
		}
	}
	for id, orig := range s.txSlots {
		_, stillOpen := s.slots[id]
		if !stillOpen {
			// (2a) Closed during the transaction: reopen at 0 and replay.
			if err := s.exec.Open(id, nil); err != nil {
				if firstErr == nil {
					firstErr = err
				}
				continue
			}
			if orig.kvPos > 0 {
				if err := s.feedChunked(id, 0, orig.logicalTokens[:orig.kvPos]); err != nil && firstErr == nil {
					firstErr = err
				}
			}
		} else if s.txReopened[id] {
			// (2b) Closed and reopened: clear the fresh KV and replay.
			if err := s.exec.Rollback(id, 0); err != nil {
				if firstErr == nil {
					firstErr = err
				}
			} else if orig.kvPos > 0 {
				if err := s.feedChunked(id, 0, orig.logicalTokens[:orig.kvPos]); err != nil && firstErr == nil {
					firstErr = err
				}
			}
		} else {
			// (2c) Still open, unchanged topology: roll back in place.
			err := s.exec.Rollback(id, orig.kvPos)
			if errors.Is(err, ErrPartialRollback) {
				if clearErr := s.exec.Rollback(id, 0); clearErr != nil {
					err = clearErr
				} else if orig.kvPos > 0 {
					err = s.feedChunked(id, 0, orig.logicalTokens[:orig.kvPos])
				} else {
					err = nil
				}
			}
			if err != nil && firstErr == nil {
				firstErr = err
			}
		}
		s.slots[id] = &tokenSlotState{
			kvPos:         orig.kvPos,
			hasTrigger:    orig.hasTrigger,
			trigger:       orig.trigger,
			logicalTokens: orig.logicalTokens,
			eogReached:    orig.eogReached,
		}
	}
	s.inTx = false
	s.txSlots = nil
	s.txReopened = nil
	return firstErr
}

// wrapTokenErr folds capacity-adjacent errors into ErrCapacity while
// preserving the specific kind: callers can check errors.Is(err, ErrCapacity)
// to gate the exit code, and errors.Is(err, ErrNoKVSlot) to log the detail.
func wrapTokenErr(err error) error {
	if err == nil {
		return nil
	}
	if errors.Is(err, ErrSlotLimit) || errors.Is(err, ErrNoKVSlot) {
		return fmt.Errorf("%w: %w", ErrCapacity, err)
	}
	return err
}

// OpenSlot opens slot in the token executor, which rejects an already bound
// slot with ErrAlreadyOpen (see the Session.OpenSlot precondition).
func (s *tokenChunkSession) OpenSlot(slot SlotID) error {
	if err := s.exec.Open(slot, nil); err != nil {
		return wrapTokenErr(err)
	}
	s.slots[slot] = &tokenSlotState{}
	return nil
}

func (s *tokenChunkSession) Validate(slot SlotID, input []byte) error {
	st, ok := s.slots[slot]
	if !ok {
		return fmt.Errorf("%w: slot %d", ErrNotOpen, slot)
	}
	if len(input) == 0 {
		return fmt.Errorf("%w: empty token-chunk input", ErrInvalid)
	}
	if st.eogReached {
		return fmt.Errorf("%w: slot %d already reached EOG", ErrInvalid, slot)
	}
	switch input[0] {
	case tokenOpFeed:
		tokens, err := DecodeTokenFeed(input)
		if err != nil {
			return err
		}
		if uint32(len(tokens)) > s.caps.MaxBatchTokens {
			return fmt.Errorf("%w: %w", ErrInvalid, ErrBatchTooLarge)
		}
		feedLen := len(tokens)
		if !st.hasTrigger {
			feedLen-- // Last token is held as pending trigger until next Feed/Step.
		}
		if uint32(st.kvPos)+uint32(feedLen) > s.caps.MaxCtxPerSeq {
			return fmt.Errorf("%w: %w", ErrCapacity, ErrNoKVSlot)
		}
		return nil
	case tokenOpStep:
		if _, err := DecodeTokenStep(input); err != nil {
			return err
		}
		if !st.hasTrigger {
			return fmt.Errorf("%w: slot %d requires at least one fed prompt token before step", ErrInvalid, slot)
		}
		if uint32(st.kvPos)+1 > s.caps.MaxCtxPerSeq {
			return fmt.Errorf("%w: %w", ErrCapacity, ErrNoKVSlot)
		}
		return nil
	default:
		return fmt.Errorf("%w: unknown token-chunk op %d", ErrInvalid, input[0])
	}
}

// rollbackItems rolls back the given batch items and returns cause. If any
// rollback fails, executor state can no longer be trusted, so the returned
// error wraps ErrUnusable alongside both causes; Store poisons the handle.
func (s *tokenChunkSession) rollbackItems(items []BatchItem, cause error) error {
	var errs []error
	for _, item := range items {
		if err := s.RollbackSlot(item.Slot); err != nil {
			errs = append(errs, fmt.Errorf("slot %d: %w", item.Slot, err))
		}
	}
	if len(errs) == 0 {
		return cause
	}
	return fmt.Errorf("%w: %w", ErrUnusable, errors.Join(
		cause,
		fmt.Errorf("executor rollback: %w", errors.Join(errs...)),
	))
}

func (s *tokenChunkSession) Execute(slot SlotID, input []byte) ([]byte, error) {
	st, ok := s.slots[slot]
	if !ok {
		return nil, fmt.Errorf("%w: slot %d", ErrNotOpen, slot)
	}
	if err := s.Validate(slot, input); err != nil {
		return nil, err
	}
	st.captureRollback()

	switch input[0] {
	case tokenOpFeed:
		tokens, err := DecodeTokenFeed(input)
		if err != nil {
			return nil, err
		}
		if err := s.applyFeed(slot, st, tokens); err != nil {
			return nil, s.rollbackItems([]BatchItem{{Slot: slot}}, wrapTokenErr(err))
		}
		return nil, nil
	case tokenOpStep:
		maxTokens, err := DecodeTokenStep(input)
		if err != nil {
			return nil, err
		}
		out, err := s.applyStep(slot, st, maxTokens)
		if err != nil {
			return nil, s.rollbackItems([]BatchItem{{Slot: slot}}, wrapTokenErr(err))
		}
		return out, nil
	default:
		return nil, fmt.Errorf("%w: unknown token-chunk op %d", ErrInvalid, input[0])
	}
}

func (s *tokenChunkSession) applyFeed(slot SlotID, st *tokenSlotState, tokens []Token) error {
	var toFeed []Token
	var nextTrigger Token
	if !st.hasTrigger {
		if len(tokens) > 1 {
			toFeed = tokens[:len(tokens)-1]
		}
		nextTrigger = tokens[len(tokens)-1]
	} else {
		toFeed = make([]Token, 0, len(tokens))
		toFeed = append(toFeed, st.trigger)
		toFeed = append(toFeed, tokens[:len(tokens)-1]...)
		nextTrigger = tokens[len(tokens)-1]
	}
	if len(toFeed) > 0 {
		if err := s.feedChunked(slot, st.kvPos, toFeed); err != nil {
			return err
		}
		st.kvPos += Pos(len(toFeed))
	}
	st.hasTrigger = true
	st.trigger = nextTrigger
	st.logicalTokens = append(st.logicalTokens, tokens...)
	return nil
}

func (s *tokenChunkSession) applyStep(slot SlotID, st *tokenSlotState, maxTokens uint32) ([]byte, error) {
	startPos := Pos(len(st.logicalTokens))
	emitted := make([]Token, 0, maxTokens)
	eog := false

	for i := uint32(0); i < maxTokens; i++ {
		if uint32(st.kvPos)+1 > s.caps.MaxCtxPerSeq {
			if len(emitted) == 0 {
				return nil, ErrNoKVSlot
			}
			break
		}
		outs, err := s.exec.Step([]StepInput{{
			Slot:  slot,
			Pos:   st.kvPos,
			Input: st.trigger,
		}})
		if err != nil {
			return nil, err
		}
		if len(outs) != 1 || outs[0].Slot != slot {
			return nil, fmt.Errorf("%w: unexpected step output", ErrInvalid)
		}
		st.kvPos = outs[0].NextPos
		st.trigger = outs[0].Token
		emitted = append(emitted, outs[0].Token)
		if outs[0].EOG {
			eog = true
			break
		}
	}
	st.logicalTokens = append(st.logicalTokens, emitted...)
	st.eogReached = eog
	return EncodeTokensRecord(TokensRecord{
		StartPos:   startPos,
		EOG:        eog,
		Tokens:     emitted,
		PrefixHash: PrefixHash(st.logicalTokens),
	})
}

// ExecuteBatch runs multiple pending slots together. When all items are decode
// steps, each round executes a single multi-slot TokenExecutor.Step batch; on
// any error or abort every slot in items is rolled back to its committed cursor.
func (s *tokenChunkSession) ExecuteBatch(items []BatchItem) ([][]byte, error) {
	if len(items) == 0 {
		return nil, fmt.Errorf("%w: empty batch", ErrInvalid)
	}
	allStep := true
	stepLimits := make([]uint32, len(items))
	for i, item := range items {
		if err := s.Validate(item.Slot, item.Input); err != nil {
			return nil, err
		}
		if item.Input[0] != tokenOpStep {
			allStep = false
			continue
		}
		maxTokens, err := DecodeTokenStep(item.Input)
		if err != nil {
			return nil, err
		}
		stepLimits[i] = maxTokens
	}
	if !allStep {
		return s.executeSerialBatch(items)
	}
	return s.executeStepBatch(items, stepLimits)
}

// executeSerialBatch executes mixed feed/step items one at a time, rolling back
// previously applied slots if a later item fails.
func (s *tokenChunkSession) executeSerialBatch(items []BatchItem) ([][]byte, error) {
	outputs := make([][]byte, len(items))
	for i, item := range items {
		out, err := s.Execute(item.Slot, item.Input)
		if err != nil {
			return nil, s.rollbackItems(items[:i], err)
		}
		outputs[i] = out
	}
	return outputs, nil
}

// executeStepBatch runs the all-step fast path: each round advances every active
// slot in one batched Step call, then encodes each slot's committed TOKENS record.
func (s *tokenChunkSession) executeStepBatch(items []BatchItem, stepLimits []uint32) ([][]byte, error) {
	startPositions := make([]Pos, len(items))
	emitted := make([][]Token, len(items))
	done := make([]bool, len(items))
	eogFlags := make([]bool, len(items))
	for i, item := range items {
		st := s.slots[item.Slot]
		st.captureRollback()
		startPositions[i] = Pos(len(st.logicalTokens))
		emitted[i] = make([]Token, 0, stepLimits[i])
	}

	for {
		active := make([]int, 0, len(items))
		for i, item := range items {
			if done[i] {
				continue
			}
			st := s.slots[item.Slot]
			if uint32(len(emitted[i])) >= stepLimits[i] || uint32(st.kvPos)+1 > s.caps.MaxCtxPerSeq {
				done[i] = true
				continue
			}
			active = append(active, i)
		}
		if len(active) == 0 {
			break
		}
		for off := 0; off < len(active); off += int(s.caps.MaxBatchTokens) {
			end := min(off+int(s.caps.MaxBatchTokens), len(active))
			sub := active[off:end]
			inputs := make([]StepInput, len(sub))
			for j, idx := range sub {
				slot := items[idx].Slot
				st := s.slots[slot]
				inputs[j] = StepInput{
					Slot:  slot,
					Pos:   st.kvPos,
					Input: st.trigger,
				}
			}
			outs, err := s.exec.Step(inputs)
			if err != nil {
				return nil, s.rollbackItems(items, wrapTokenErr(err))
			}
			if len(outs) != len(sub) {
				return nil, s.rollbackItems(items, fmt.Errorf("%w: step batch length mismatch", ErrInvalid))
			}
			for j, idx := range sub {
				st := s.slots[items[idx].Slot]
				st.kvPos = outs[j].NextPos
				st.trigger = outs[j].Token
				emitted[idx] = append(emitted[idx], outs[j].Token)
				if outs[j].EOG {
					eogFlags[idx] = true
					done[idx] = true
				}
			}
		}
	}

	// Previous slots' logicalTokens may have been mutated by this loop; on
	// failure, rollbackItems truncates them back via each slot's snapshot.
	// The per-slot snapshot is captured at the top of executeStepBatch, so the
	// rollback restores the pre-call state regardless of how far we got.
	outputs := make([][]byte, len(items))
	for i, item := range items {
		if len(emitted[i]) == 0 {
			return nil, s.rollbackItems(items, wrapTokenErr(ErrNoKVSlot))
		}
		st := s.slots[item.Slot]
		st.logicalTokens = append(st.logicalTokens, emitted[i]...)
		st.eogReached = eogFlags[i]
		encoded, err := EncodeTokensRecord(TokensRecord{
			StartPos:   startPositions[i],
			EOG:        eogFlags[i],
			Tokens:     emitted[i],
			PrefixHash: PrefixHash(st.logicalTokens),
		})
		if err != nil {
			return nil, s.rollbackItems(items, err)
		}
		outputs[i] = encoded
	}
	return outputs, nil
}

// Replay rebuilds KV cache state directly from the authoritative committed WAL
// records via TokenExecutor.Feed, verifying structure, cursor alignment,
// bounds, and running PrefixHash without requiring bit-identical re-sampling
// across batch sizes.
func (s *tokenChunkSession) Replay(slot SlotID, input, committedOutput []byte) error {
	st, ok := s.slots[slot]
	if !ok {
		return fmt.Errorf("%w: slot %d", ErrNotOpen, slot)
	}
	if err := s.Validate(slot, input); err != nil {
		return err
	}
	switch input[0] {
	case tokenOpFeed:
		if len(committedOutput) != 0 {
			return errors.New("feed commit must not carry output bytes")
		}
		tokens, err := DecodeTokenFeed(input)
		if err != nil {
			return err
		}
		return wrapTokenErr(s.applyFeed(slot, st, tokens))
	case tokenOpStep:
		maxTokens, err := DecodeTokenStep(input)
		if err != nil {
			return err
		}
		rec, err := DecodeTokensRecord(committedOutput)
		if err != nil {
			return fmt.Errorf("invalid committed TOKENS record: %w", err)
		}
		if rec.StartPos != Pos(len(st.logicalTokens)) {
			return fmt.Errorf("committed TOKENS start pos %d != expected %d", rec.StartPos, len(st.logicalTokens))
		}
		if uint32(len(rec.Tokens)) > maxTokens {
			return fmt.Errorf("committed TOKENS count %d exceeds requested %d", len(rec.Tokens), maxTokens)
		}
		candidate := make([]Token, len(st.logicalTokens)+len(rec.Tokens))
		copy(candidate, st.logicalTokens)
		copy(candidate[len(st.logicalTokens):], rec.Tokens)
		if PrefixHash(candidate) != rec.PrefixHash {
			return errors.New("committed TOKENS prefix hash mismatch")
		}

		// Feed [prevTrigger, rec.Tokens[:len-1]] into KV memory and hold rec.Tokens[len-1]
		// as the next trigger token.
		toFeed := make([]Token, 0, len(rec.Tokens))
		toFeed = append(toFeed, st.trigger)
		toFeed = append(toFeed, rec.Tokens[:len(rec.Tokens)-1]...)
		if err := s.feedChunked(slot, st.kvPos, toFeed); err != nil {
			return wrapTokenErr(err)
		}
		st.kvPos += Pos(len(toFeed))
		st.trigger = rec.Tokens[len(rec.Tokens)-1]
		st.logicalTokens = candidate
		st.eogReached = rec.EOG
		return nil
	default:
		return fmt.Errorf("%w: unknown token-chunk op %d", ErrInvalid, input[0])
	}
}

func (s *tokenChunkSession) feedChunked(slot SlotID, startPos Pos, tokens []Token) error {
	pos := startPos
	step := int(s.caps.MaxBatchTokens)
	for off := 0; off < len(tokens); off += step {
		end := min(off+step, len(tokens))
		chunk := tokens[off:end]
		if err := s.exec.Feed([]FeedChunk{{
			Slot:     slot,
			StartPos: pos,
			Tokens:   chunk,
		}}); err != nil {
			return err
		}
		pos += Pos(len(chunk))
	}
	return nil
}

func (s *tokenChunkSession) RollbackSlot(slot SlotID) error {
	st, ok := s.slots[slot]
	if !ok || !st.hasRollback {
		return nil
	}
	snap := st.rollback
	err := s.exec.Rollback(slot, snap.kvPos)
	if errors.Is(err, ErrPartialRollback) {
		// Fallback when backend cannot partially truncate: whole-sequence clear + replay.
		if clearErr := s.exec.Rollback(slot, 0); clearErr != nil {
			return clearErr
		}
		if snap.kvPos > 0 {
			if feedErr := s.feedChunked(slot, 0, st.logicalTokens[:snap.kvPos]); feedErr != nil {
				return feedErr
			}
		}
		err = nil
	}
	if err != nil {
		return err
	}
	st.kvPos = snap.kvPos
	st.hasTrigger = snap.hasTrigger
	st.trigger = snap.trigger
	st.logicalTokens = st.logicalTokens[:snap.logicalLen]
	st.eogReached = snap.eogReached
	st.hasRollback = false
	return nil
}

func (s *tokenChunkSession) CloseSlot(slot SlotID) error {
	if s.inTx {
		if _, existed := s.txSlots[slot]; existed {
			s.txReopened[slot] = true
		}
	}
	delete(s.slots, slot)
	return s.exec.Close(slot)
}

func (s *tokenChunkSession) Shutdown() error {
	s.slots = nil
	return s.exec.Shutdown()
}
