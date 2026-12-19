// Package main implements skra-gen, the durable token-chunk generation CLI.
// This file holds the executor-independent core compiled in default builds (for
// pure-Go fake tests); main.go (-tags native) wires the llama.cpp backend.
package main

import (
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"math"
	"time"

	"github.com/notferdon/skra"
)

// Exit codes:
//
//	0 - success
//	2 - CLI usage / flag error
//	3 - invalid input / prompt error
//	4 - store, WAL, recovery, or native model error (includes the missing-mark refusal)
//	5 - capacity or KV exhaustion error (ErrCapacity / ErrNoKVSlot / ErrSlotLimit)
//	6 - consumer ahead of log: --from is beyond the committed records
//	7 - paused: SIGINT/SIGTERM received; state is durable; continue with --resume
//	8 - consumer receipt does not match the log (--expect-prev-* differ from record --from - 1)
//	9 - unproven tail: the read points past the watermarked prefix
const (
	exitOK       = 0
	exitUsage    = 2
	exitInput    = 3
	exitStore    = 4
	exitCapacity = 5
	exitAhead    = 6
	exitPaused   = 7
	exitReceipt  = 8
	exitUnproven = 9 // a read receipt/offset points into complete frames after the watermark
)

type exitError struct {
	code int
	err  error
}

func (e *exitError) Error() string { return e.err.Error() }
func (e *exitError) Unwrap() error { return e.err }

func usageError(format string, args ...any) error {
	return &exitError{code: exitUsage, err: fmt.Errorf(format, args...)}
}

var errPaused = errors.New("paused")

type tokenLine struct {
	Offset     uint64       `json:"offset"`
	ID         string       `json:"id"`
	Generation uint64       `json:"generation"`
	StartPos   skra.Pos     `json:"start_pos"`
	Tokens     []skra.Token `json:"tokens"`
	EOG        bool         `json:"eog"`
	Text       string       `json:"text,omitempty"`
	PrefixHash string       `json:"prefix_hash,omitempty"`
}

type genBackend interface {
	Executor() (*skra.TokenChunkExecutor, error)
	// Tokenize and MaxBatchTokens MUST only be called after Executor has run
	// (the writer open). Detokenize is also called before Executor on the
	// read-only finished-generation backfill, so an implementation must be able
	// to decode from the model vocabulary alone at that point.
	Tokenize(text string) ([]skra.Token, error)
	Detokenize(tokens []skra.Token) (string, error)
	MaxBatchTokens() int
	LoadDuration() time.Duration
}

type genParams struct {
	WAL             string
	ID              string
	Prompt          string
	MaxTokens       int
	Chunk           int
	CheckpointEvery uint64
	// MarkEvery refreshes the committed watermark (<wal>.mark) after every
	// MarkEvery committed generation chunks, independent of CheckpointEvery.
	// 0 disables the periodic refresh (Open and Close still write the mark).
	MarkEvery   int
	Resume      bool
	Replay      skra.ReplayMode
	MaxRequests uint
	MaxPending  uint
	Generation  uint64
	Finish      bool
	// Receipt is the consumer's persisted receipt (see skra.Receipt). nil or
	// Next == 0 is UNANCHORED: the legacy behaviour, where records committed
	// before this run are not re-emitted. It is validated read-only BEFORE the
	// WAL is opened for writing; with Next > 0 every durable record from Next on
	// is emitted (backfill) before new work, so a record committed but not yet
	// shown when a previous run died is delivered (possibly twice, if the
	// consumer received it but did not persist its receipt).
	Receipt           *skra.Receipt
	AcceptMissingMark bool
	Sidecar           *genSidecar // written (atomically) on a successful non-resume open
	// Stop, when closed, requests a graceful pause at the next chunk boundary.
	Stop <-chan struct{}
}

// checkMissingMark is skra-gen's early advisory check; skra.MarkPolicy
// classifies the same cases and Store.Open repeats the check under the writer
// lock. The policy itself is documented on Options.AcceptMissingMark.
func checkMissingMark(wal string, accept bool) (string, error) {
	policy, err := skra.MarkPolicy(wal, accept)
	if errors.Is(err, skra.ErrMissingMark) {
		return "", fmt.Errorf("%w. Compare with an independent record (consumer offset, backup), then rerun with --accept-missing-mark to re-mark it as it is now", err)
	}
	return policy, err
}

// maxFlagRequests is the WAL MaxRequests / MaxPending limit (the store's
// maxRequests, 64).
const maxFlagRequests = 64

// validateGenLimits refuses flag values that a narrowing conversion would
// silently wrap or reinterpret: --max-requests / --max-pending must be 0
// (automatic) or 1..64 (and pending not above requests when both are given),
// --ctx and --batch must fit uint32, and --threads must be 1..MaxInt32. It
// runs after any sidecar values are applied, so stored values are checked too.
func validateGenLimits(maxRequests, maxPending, nCtx, nBatch uint, nThreads int) error {
	if maxRequests > maxFlagRequests {
		return usageError("--max-requests must be 0 (automatic) or 1..%d, got %d", maxFlagRequests, maxRequests)
	}
	if maxPending > maxFlagRequests {
		return usageError("--max-pending must be 0 (automatic) or 1..%d, got %d", maxFlagRequests, maxPending)
	}
	if maxRequests > 0 && maxPending > maxRequests {
		return usageError("--max-pending %d exceeds --max-requests %d", maxPending, maxRequests)
	}
	if nCtx == 0 || nBatch == 0 {
		return usageError("--ctx and --batch must be > 0")
	}
	if uint64(nCtx) > math.MaxUint32 || uint64(nBatch) > math.MaxUint32 {
		return usageError("--ctx and --batch must be at most %d", uint64(math.MaxUint32))
	}
	if nThreads <= 0 || int64(nThreads) > math.MaxInt32 {
		return usageError("--threads must be 1..%d, got %d", math.MaxInt32, nThreads)
	}
	return nil
}

// resolveConfig prefers the existing WAL config (the identity must not drift);
// otherwise derive defaults from flags. On --resume a read failure is fatal.
func resolveConfig(p genParams) (skra.Config, error) {
	if cfg, _, err := skra.ReadWALConfig(p.WAL); err == nil {
		return cfg, nil
	} else if p.Resume {
		return skra.Config{}, fmt.Errorf("reading existing WAL config for --resume: %w", err)
	}
	if p.MaxRequests > maxFlagRequests || p.MaxPending > maxFlagRequests {
		return skra.Config{}, usageError("--max-requests and --max-pending must each be 0 (automatic) or 1..%d", maxFlagRequests)
	}
	mr := uint16(p.MaxRequests)
	if mr == 0 {
		if p.Replay == skra.ReplayExact {
			mr = 1
		} else {
			mr = 2
		}
	}
	mp := uint16(p.MaxPending)
	if mp == 0 {
		mp = mr
	}
	if mp > mr {
		// Open would reject this as ErrConfig (exit 4); it is a flag error.
		return skra.Config{}, usageError("--max-pending %d exceeds the %d concurrent requests in effect; raise --max-requests", mp, mr)
	}
	return skra.Config{MaxRequests: mr, MaxPending: mp}, nil
}

// precheckReceipt validates p.Receipt against the proven WAL view before the
// writer opens, returning the parsed receipt, anchor label, read-only backfill
// inspection, and whether the target generation already finished.
func precheckReceipt(p genParams, policy string, stderr io.Writer) (
	receipt skra.Receipt, anchor string, inspection *skra.Inspection, finished bool, err error,
) {
	if p.Receipt != nil {
		receipt = *p.Receipt
	}
	anchor = "unanchored"
	if policy == skra.MarkNew || policy == skra.MarkIncompleteCreation {
		if receipt.Next > 0 {
			return receipt, anchor, nil, false, skra.CheckConsumerOffset(receipt.Next, 0)
		}
		return receipt, anchor, nil, false, nil
	}

	// Read-only pre-check on the proven view; a receipt into the unproven
	// tail is left to Open (Options.Receipt), which adopts that tail.
	in, err := skra.InspectProven(p.WAL)
	if err != nil {
		return receipt, anchor, nil, false, err
	}
	anchor, err = in.CheckReceipt(receipt)
	if errors.Is(err, skra.ErrUnprovenTail) {
		anchor = receiptLevel(receipt)
		fmt.Fprintf(stderr, "note: the receipt points into the %s; the writer Open adopts, fsyncs and re-marks it and re-checks the receipt under the lock\n", in.UnprovenNotice())
		return receipt, anchor, nil, false, nil
	}
	if err != nil {
		return receipt, anchor, nil, false, err
	}

	// A finished generation cannot be resumed, but a consumer that missed
	// its last durable records still gets them: backfill read-only and stop.
	if p.Resume && receipt.Next > 0 {
		if st, reqErr := in.Request(p.ID); reqErr == nil && !st.Active {
			inCopy := in
			return receipt, anchor, &inCopy, true, nil
		}
	}
	inCopy := in
	return receipt, anchor, &inCopy, false, nil
}

func generate(p genParams, b genBackend, stdout, stderr io.Writer) (err error) {
	policy, err := checkMissingMark(p.WAL, p.AcceptMissingMark)
	if err != nil {
		return err
	}
	storeCfg, err := resolveConfig(p)
	if err != nil {
		return err
	}

	// Pre-check the receipt read-only before Open appends an epoch frame or
	// emission starts.
	receipt, anchor, inspection, finished, err := precheckReceipt(p, policy, stderr)
	if err != nil {
		return err
	}
	if finished {
		if err := emitRecords(inspection.Records[receipt.Next:], b.Detokenize, stdout); err != nil {
			return err
		}
		st, _ := inspection.Request(p.ID)
		fmt.Fprintf(stderr, "finished id=%s generation=%d anchor=%s backfilled=%d; nothing to generate (EOG or --finish ended it)\n",
			p.ID, st.Generation, anchor, inspection.CommittedRecords-receipt.Next)
		return nil
	}
	if p.Resume && anchor == "unanchored" {
		fmt.Fprintf(stderr, "note: unanchored resume (no --from): records committed before this run are not re-emitted; pass --from with the consumer's receipt to receive them\n")
	}

	tokExec, err := b.Executor()
	if err != nil {
		return err
	}
	tOpen := time.Now()
	var openReceipt *skra.Receipt
	if receipt.Next > 0 {
		openReceipt = &receipt // authoritative re-check under the writer lock
	}
	store, err := skra.OpenWithOptions(p.WAL, storeCfg, tokExec, skra.Options{
		CheckpointEvery:   p.CheckpointEvery,
		Replay:            p.Replay,
		AcceptMissingMark: p.AcceptMissingMark, // authoritative check, under the writer lock
		OnMissingMark:     missingMarkWarning(stderr),
		Receipt:           openReceipt,
	})
	if err != nil {
		return err
	}
	openDur := time.Since(tOpen)
	// closeStore closes the writer exactly once. The deferred call is the
	// safety net for early-return error paths, where the close error is
	// intentionally dropped in favor of the primary error. Success returns
	// that hold the writer (the end of generation and the adopted-tail
	// backfill) call closeStore themselves and return its error.
	closeStore := func() error {
		if store == nil {
			return nil
		}
		err := store.Close()
		store = nil
		return err
	}
	defer func() { _ = closeStore() }()
	if !p.Resume && p.Sidecar != nil {
		if err := writeSidecar(p.WAL, *p.Sidecar); err != nil {
			return err
		}
	}

	epoch := store.Epoch()
	var key skra.Key
	var alreadyTokens int
	var eogReached bool
	var nextReadOffset uint64

	// readFrom advances nextReadOffset past committed records. Records matching
	// matchGen (when > 0) count into alreadyTokens and any EOG into eogReached,
	// exactly once. If emit is true those records are also printed. Three call
	// shapes:
	//
	//	readFrom(false, 0)    - just catch the read cursor up to the committed tail
	//	readFrom(false, gen)  - count how many tokens of gen are already durable
	//	readFrom(true, gen)   - emit new tokens of gen as they appear
	readFrom := func(emit bool, matchGen uint64) error {
		for {
			rec, err := store.Read(nextReadOffset)
			if errors.Is(err, io.EOF) {
				return nil
			}
			if err != nil {
				return err
			}
			nextReadOffset++
			tr, err := skra.DecodeTokensRecord(rec.Data)
			if err != nil {
				return err
			}
			if matchGen > 0 && rec.Key.ID == p.ID && rec.Key.Generation == matchGen {
				alreadyTokens += len(tr.Tokens)
				if tr.EOG {
					eogReached = true
				}
			}
			if !emit {
				continue
			}
			if err := emitRecords([]skra.Record{rec}, b.Detokenize, stdout); err != nil {
				return err
			}
		}
	}
	// backfill emits already committed records from the receipt's offset
	// (validated before Open) without counting them into alreadyTokens again.
	backfill := func() error {
		if receipt.Next == 0 {
			return nil
		}
		var recs []skra.Record
		for off := receipt.Next; off < nextReadOffset; off++ {
			rec, err := store.Read(off)
			if err != nil {
				return err
			}
			recs = append(recs, rec)
		}
		return emitRecords(recs, b.Detokenize, stdout)
	}

	if p.Resume {
		prog, err := store.Progress(p.ID)
		if err != nil {
			return fmt.Errorf("cannot resume %q: %w", p.ID, err)
		}
		if !prog.Active && receipt.Next > 0 {
			// The generation finished in the tail Open just adopted (the
			// proven view did not show it): deliver from the receipt and stop.
			if err := readFrom(false, 0); err != nil {
				return err
			}
			if err := backfill(); err != nil {
				return err
			}
			fmt.Fprintf(stderr, "finished id=%s generation=%d anchor=%s backfilled=%d; nothing to generate (EOG or --finish ended it)\n",
				p.ID, prog.Generation, anchor, nextReadOffset-receipt.Next)
			return closeStore()
		}
		if !prog.Active {
			return fmt.Errorf("%w: request %q generation %d is not active (it finished: EOG was reached or --finish was set); a finished generation cannot be resumed", skra.ErrSequence, p.ID, prog.Generation)
		}
		if p.Generation != 0 && p.Generation != prog.Generation {
			return fmt.Errorf("%w: active generation for %q is %d, not %d", skra.ErrSequence, p.ID, prog.Generation, p.Generation)
		}
		key = skra.Key{ID: p.ID, Generation: prog.Generation, Offset: prog.NextOffset}
		if err := readFrom(false, prog.Generation); err != nil {
			return err
		}
		if err := backfill(); err != nil {
			return err
		}
		if recInfo, ok := store.RecoveryInfo(p.ID); ok {
			if recInfo.Mode == skra.ReplayFast {
				fmt.Fprintln(stderr, skra.FastReplayNotice) // once: one Open per process
			}
			fmt.Fprintf(stderr, "recovered id=%s anchor=%s epoch=%d generation=%d replay_mode=%s checkpoint_used=%d replayed_tokens=%d feed_calls=%d open=%v\n",
				p.ID, anchor, epoch, prog.Generation, replayModeName(recInfo.Mode), recInfo.Used, recInfo.ReplayedTokens, recInfo.FeedCalls, openDur.Round(time.Microsecond))
		}
		if prog.Pending {
			if err := store.Step(epoch, key); err != nil {
				return err
			}
			key.Offset++
			if err := readFrom(true, key.Generation); err != nil {
				return err
			}
		}
	} else {
		promptTokens, err := b.Tokenize(p.Prompt)
		if err != nil {
			return &exitError{code: exitInput, err: err}
		}
		if len(promptTokens) == 0 {
			return &exitError{code: exitInput, err: errors.New("prompt tokenized to 0 tokens")}
		}
		if err := readFrom(false, 0); err != nil {
			return err
		}
		if err := backfill(); err != nil {
			return err
		}
		gen := p.Generation
		if gen == 0 {
			if prog, err := store.Progress(p.ID); err == nil {
				if prog.Active {
					return fmt.Errorf("%w: request %q generation %d is already active (use --resume)", skra.ErrSequence, p.ID, prog.Generation)
				}
				gen = prog.Generation + 1
			} else {
				gen = store.GenerationFloor() + 1
			}
		}
		if err := store.Begin(epoch, p.ID, gen); err != nil {
			return err
		}
		key = skra.Key{ID: p.ID, Generation: gen, Offset: 0}
		// The whole prompt is fed before a pause is honoured: resume cannot
		// recover prompt tokens that were never committed.
		maxBatch := b.MaxBatchTokens()
		for off := 0; off < len(promptTokens); off += maxBatch {
			end := min(off+maxBatch, len(promptTokens))
			payload, err := skra.EncodeTokenFeed(promptTokens[off:end])
			if err != nil {
				return err
			}
			if err := store.Reserve(epoch, key, payload); err != nil {
				return err
			}
			if err := store.Step(epoch, key); err != nil {
				return err
			}
			key.Offset++
		}
	}

	stopped := func() bool {
		if p.Stop == nil {
			return false
		}
		select {
		case <-p.Stop:
			return true
		default:
			return false
		}
	}

	tGen := time.Now()
	newTokens, chunks := 0, 0
	paused := false
	for !eogReached && alreadyTokens < p.MaxTokens {
		if stopped() {
			paused = true
			break
		}
		want := min(p.Chunk, p.MaxTokens-alreadyTokens)
		payload, err := skra.EncodeTokenStep(uint32(want))
		if err != nil {
			return err
		}
		if err := store.Reserve(epoch, key, payload); err != nil {
			return err
		}
		if err := store.Step(epoch, key); err != nil {
			return err
		}
		key.Offset++
		tokensBefore := alreadyTokens
		if err := readFrom(true, key.Generation); err != nil {
			return err
		}
		newTokens += alreadyTokens - tokensBefore
		chunks++
		if p.MarkEvery > 0 && chunks%p.MarkEvery == 0 {
			if err := store.SyncWatermark(); err != nil {
				return err
			}
		}
	}
	genDur := time.Since(tGen)

	if paused {
		// Every chunk above is already committed (fsynced) before Step returned.
		// A final checkpoint makes the resume cheap; failure to write it is not
		// fatal (the log is the truth), only slower to resume.
		ckpt := "written"
		if err := store.Checkpoint(epoch, p.ID); err != nil {
			ckpt = "skipped (" + err.Error() + ")"
		}
		if err := store.SyncWatermark(); err != nil {
			return err
		}
		if err := closeStore(); err != nil {
			return err
		}
		fmt.Fprintf(stderr, "paused id=%s generation=%d epoch=%d total_tokens=%d checkpoint=%s; continue with --resume\n",
			p.ID, key.Generation, epoch, alreadyTokens, ckpt)
		return errPaused
	}

	if eogReached || p.Finish {
		if err := store.Finish(epoch, key); err != nil {
			return err
		}
	}
	if err := closeStore(); err != nil {
		return err
	}
	tokPerSec := 0.0
	if newTokens > 0 && genDur > 0 {
		tokPerSec = float64(newTokens) / genDur.Seconds()
	}
	fmt.Fprintf(stderr, "done id=%s epoch=%d new_tokens=%d total_tokens=%d eog=%v load=%v gen=%v tok_s=%.1f\n",
		p.ID, epoch, newTokens, alreadyTokens, eogReached, b.LoadDuration().Round(time.Millisecond), genDur.Round(time.Millisecond), tokPerSec)
	return nil
}

// parseReceipt completes a receipt from flag values; usage errors exit 2.
func parseReceipt(r skra.Receipt, hashHex string) (skra.Receipt, error) {
	if hashHex != "" {
		h, err := hex.DecodeString(hashHex)
		if err != nil || len(h) != 32 {
			return r, usageError("--expect-prev-hash must be 64 hex digits")
		}
		r.PrevPrefixHash = h
	}
	hasPrev := r.PrevID != "" || r.PrevGeneration != 0 || r.PrevPrefixHash != nil
	if hasPrev {
		if r.Next == 0 {
			return r, usageError("--expect-prev-* require --from > 0")
		}
		if r.PrevID == "" || r.PrevGeneration == 0 || r.PrevPrefixHash == nil {
			return r, usageError("--expect-prev-id, --expect-prev-generation and --expect-prev-hash go together")
		}
	}
	return r, nil
}

// exitCode maps an error from generate/readTokenLines to the documented codes.
func exitCode(err error) int {
	var ce *exitError
	switch {
	case err == nil:
		return exitOK
	case errors.Is(err, errPaused):
		return exitPaused
	case errors.As(err, &ce):
		return ce.code
	case errors.Is(err, skra.ErrConsumerAhead):
		return exitAhead
	case errors.Is(err, skra.ErrReceiptMismatch):
		return exitReceipt
	case errors.Is(err, skra.ErrUnprovenTail):
		return exitUnproven
	case errors.Is(err, skra.ErrCapacity), errors.Is(err, skra.ErrNoKVSlot), errors.Is(err, skra.ErrSlotLimit):
		return exitCapacity
	case errors.Is(err, skra.ErrInvalid):
		return exitInput
	default:
		return exitStore
	}
}

func replayModeName(mode skra.ReplayMode) string {
	switch mode {
	case skra.ReplayFaithful:
		return "faithful"
	case skra.ReplayFast:
		return "fast"
	case skra.ReplayExact:
		return "exact"
	default:
		return fmt.Sprintf("unknown(%d)", mode)
	}
}

// missingMarkWarning reports a markless WAL that Open accepted by consent.
func missingMarkWarning(stderr io.Writer) func(skra.MissingMark) {
	return func(m skra.MissingMark) {
		fmt.Fprintf(stderr, "warning: %s.mark was missing (format v%d, %d bytes); continuing by explicit --accept-missing-mark: a fresh mark now vouches for the log as it is, with no proof that nothing was lost before now\n",
			m.Path, m.Version, m.Bytes)
	}
}

func receiptLevel(r skra.Receipt) string {
	switch {
	case r.Next == 0:
		return "unanchored"
	case r.PrevID == "" && r.PrevGeneration == 0 && r.PrevPrefixHash == nil:
		return "offset-only"
	default:
		return "receipt"
	}
}
