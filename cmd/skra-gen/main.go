//go:build native

package main

import (
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"os/signal"
	"strings"
	"syscall"
	"time"

	"github.com/notferdon/skra"
)

func main() {
	stop := make(chan struct{})
	sigs := make(chan os.Signal, 1)
	signal.Notify(sigs, syscall.SIGINT, syscall.SIGTERM)
	// Process-lifetime signal relay; main exits when executeWithStop returns.
	go func() {
		<-sigs
		// First signal: pause at the next chunk boundary. Restore default
		// handling so a second signal kills the process; that is also safe
		// (the log is crash-consistent), only without the final checkpoint.
		signal.Reset(syscall.SIGINT, syscall.SIGTERM)
		close(stop)
	}()
	os.Exit(executeWithStop(os.Args[1:], os.Stdout, os.Stderr, stop))
}

// execute is executeWithStop without the signal channel; it exists so
// tests can drive the CLI without installing signal handlers.
func execute(args []string, stdout, stderr io.Writer) int {
	return executeWithStop(args, stdout, stderr, nil)
}

func executeWithStop(args []string, stdout, stderr io.Writer, stop <-chan struct{}) int {
	if len(args) == 0 {
		fmt.Fprintln(stderr, usageText())
		return exitUsage
	}

	var err error
	switch args[0] {
	case "-h", "--help", "help":
		fmt.Fprintln(stdout, usageText())
		return exitOK
	case "read":
		err = runRead(args[1:], stdout, stderr)
	case "gen":
		err = runGen(args[1:], stdout, stderr, stop)
	default:
		err = runGen(args, stdout, stderr, stop)
	}

	if errors.Is(err, flag.ErrHelp) {
		fmt.Fprintln(stdout, usageText())
		return exitOK
	}
	if err == nil {
		return exitOK
	}
	if !errors.Is(err, errPaused) {
		fmt.Fprintln(stderr, err)
	}
	var ce *exitError
	if errors.As(err, &ce) && ce.code == exitUsage {
		fmt.Fprintln(stderr, usageText())
	}
	return exitCode(err)
}

// usageText is one big literal so the help output is grep-able and diffable.
// TrimSpace strips the leading/trailing newlines the literal carries; the
// indented interior is preserved verbatim.
func usageText() string {
	return strings.TrimSpace(`
usage:
  skra-gen --model PATH --wal PATH --id NAME (--prompt TEXT | --prompt-file FILE) --max-tokens N [flags]
  skra-gen --wal PATH --id NAME --resume [--max-tokens N] [flags]
  skra-gen read --wal PATH [--model PATH] [--id NAME] [--from K [--expect-prev-id ID --expect-prev-generation G --expect-prev-hash HEX]] [--count M] [--include-unproven]
                          read stops at the proven (watermarked) prefix; complete frames after the mark may never have been
                          fsynced and are reported on stderr. --include-unproven prints them with a warning.

generate flags:
  --model PATH            GGUF model path (required; on --resume defaults to the one recorded in <wal>.gen.json)
  --wal PATH              WAL file path (required)
  --id NAME               Logical request ID (1..64 ASCII [A-Za-z0-9._-], required)
  --prompt TEXT           Prompt text (required unless --resume or --prompt-file)
  --prompt-file FILE      Read prompt text from file
  --max-tokens N          Target total generated tokens for this generation (required, >0; recorded for --resume)
  --chunk N               Tokens per committed TOKENS record (default 4)
  --checkpoint-every K    Checkpoint every K logical tokens (0 = disabled)
  --mark-every C          Refresh the committed watermark <wal>.mark every C committed chunks (default 8; 0 = only at open/close/pause).
                          Independent of --checkpoint-every. Bounds the window in which whole-frame loss can go undetected;
                          it does not prove the disk honours fsync.
  --resume                Reopen existing WAL, recover active --id, and continue to --max-tokens.
                          Flags not given are taken from <wal>.gen.json (written when the WAL was created);
                          the WAL's executor identity is still checked and a mismatch fails closed.
receipt (consumer anchor; checked read-only on the proven (watermarked) prefix BEFORE the WAL is opened for writing,
         then re-checked authoritatively by Open under the writer lock before anything is appended):
  --from K                The consumer's persisted next GLOBAL publication offset. K > committed records: exit 6.
                          K inside the complete but unproven tail: generate lets Open adopt, fsync and re-mark it, then
                          re-checks; read refuses with exit 9 and says how to recover.
                          K <= committed: every durable record from K on is emitted first (backfill), then new work.
                          Omitted or 0: UNANCHORED (legacy): records committed before this run are NOT re-emitted.
  --expect-prev-id ID, --expect-prev-generation G, --expect-prev-hash HEX
                          Identity of record K-1 as the consumer last saw it (its id, generation and prefix_hash).
                          Any mismatch (log replaced or regrown with a different tail): exit 8. Without them, --from is
                          offset-only and cannot detect a different tail of the same length.
  --accept-missing-mark   Proceed on a non-empty WAL whose <wal>.mark is missing (otherwise refused, exit 4)
  --replay-mode MODE      Recovery replay mode: faithful (default), fast, or exact (exact requires --max-requests 1).
                          fast: continuations after resume were measured to DIVERGE from an uninterrupted run; a resume
                          in fast mode prints a one-time notice.
  --ctx N                 KV context cells n_ctx (default 256)
  --batch N               Logical batch size n_batch (default 128)
  --threads N             CPU threads for llama.cpp (default 2). Not part of the executor identity: continuation
                          equality after resume was measured only with unchanged threads; a change is warned about.
                          The identity (and every checkpoint file's header) binds: model file SHA-256, the llama.cpp
                          version string, n_ctx, n_seq/ctx per seq, kv_unified, n_batch, n_ubatch. It does NOT bind:
                          threads, CPU model/ISA, or a pinned llama.cpp commit (the version string is not a commit).
  --max-requests N        WAL MaxRequests on creation (default 1 for exact replay, else 2)
  --max-pending N         WAL MaxPending on creation (default matches --max-requests)
  --generation N          Explicit generation number (0 = automatic)
  --finish                Finalize the generation when --max-tokens is reached. A finished generation (this, or EOG)
                          can no longer be resumed; without --finish it stays active and --resume can extend it.

pause:
  SIGINT/SIGTERM during generation pauses at the next chunk boundary: every committed chunk is already durable;
  skra-gen writes a final checkpoint, refreshes <wal>.mark, closes, and exits 7. A second signal kills immediately
  (still crash-safe). Pause applies only while the generation is active; the prompt is fed completely first.

exit codes:
  0  success
  2  usage / flag error
  3  invalid input / prompt error
  4  store, WAL, recovery, or native model error (includes a refused missing watermark)
  5  capacity / KV cache exhaustion error
  6  consumer ahead of log (--from beyond committed records)
  7  paused by SIGINT/SIGTERM; continue with --resume
  8  consumer receipt does not match the log (--expect-prev-* differ from record K-1)
  9  read: --from K points into the complete but unproven tail after the watermark (see --include-unproven)
`)
}

type llamaBackend struct {
	cfg    skra.LlamaConfig
	active *skra.LlamaExecutor
	// vocab is a vocab-only handle opened on first use when Detokenize is
	// called before the executor exists (the read-only finished backfill). It
	// is opened once, cached, and released by Close.
	vocab *skra.LlamaVocab
	load  time.Duration
}

// Close releases the cached vocab-only handle, if any. The executor is owned
// and shut down by the store.
func (b *llamaBackend) Close() {
	if b.vocab != nil {
		_ = b.vocab.Close()
		b.vocab = nil
	}
}

func (b *llamaBackend) Executor() (*skra.TokenChunkExecutor, error) {
	return skra.NewTokenChunkExecutor(func() (skra.TokenExecutor, error) {
		t0 := time.Now()
		ex, err := skra.NewLlamaExecutor(b.cfg)
		b.load = time.Since(t0)
		if err != nil {
			return nil, err
		}
		b.active = ex
		return ex, nil
	})
}
func (b *llamaBackend) Tokenize(text string) ([]skra.Token, error) {
	return b.active.Tokenize(text, true, false)
}
func (b *llamaBackend) Detokenize(t []skra.Token) (string, error) {
	if b.active != nil {
		return b.active.Detokenize(t)
	}
	// No executor yet (finished-generation backfill is read-only): decode with
	// a lazily opened vocab-only handle instead of dereferencing nil.
	if b.vocab == nil {
		v, err := skra.OpenLlamaVocab(b.cfg.ModelPath, true)
		if err != nil {
			return "", err
		}
		b.vocab = v
	}
	return b.vocab.Detokenize(t)
}
func (b *llamaBackend) MaxBatchTokens() int         { return int(b.active.Capabilities().MaxBatchTokens) }
func (b *llamaBackend) LoadDuration() time.Duration { return b.load }

func runGen(args []string, stdout, stderr io.Writer, stop <-chan struct{}) error {
	fs := flag.NewFlagSet("skra-gen", flag.ContinueOnError)
	fs.SetOutput(io.Discard)

	var (
		modelPath, walPath, id, promptText, promptFile, replayModeStr string
		maxTokens, chunkSize, nThreads, markEvery                     int
		checkpointEvery, generation                                   uint64
		resume, finishOnLimit, acceptMissingMark                      bool
		nCtx, nBatch, maxRequests, maxPending                         uint
	)
	fs.StringVar(&modelPath, "model", "", "GGUF model path")
	fs.StringVar(&walPath, "wal", "", "WAL path")
	fs.StringVar(&id, "id", "", "request ID")
	fs.StringVar(&promptText, "prompt", "", "prompt text")
	fs.StringVar(&promptFile, "prompt-file", "", "prompt file")
	fs.IntVar(&maxTokens, "max-tokens", 0, "target generated token count")
	fs.IntVar(&chunkSize, "chunk", 4, "tokens per committed TOKENS record")
	fs.Uint64Var(&checkpointEvery, "checkpoint-every", 0, "checkpoint interval in logical tokens")
	fs.IntVar(&markEvery, "mark-every", 8, "refresh <wal>.mark every C committed chunks (0 = only open/close/pause)")
	fs.BoolVar(&resume, "resume", false, "resume active slot from existing WAL")
	var rf receiptFlags
	rf.register(fs)
	fs.BoolVar(&acceptMissingMark, "accept-missing-mark", false, "proceed on a non-empty WAL without <wal>.mark")
	fs.StringVar(&replayModeStr, "replay-mode", "faithful", "recovery replay mode: faithful (default), fast, or exact")
	fs.UintVar(&nCtx, "ctx", 256, "KV context size")
	fs.UintVar(&nBatch, "batch", 128, "logical batch size")
	fs.IntVar(&nThreads, "threads", 2, "CPU threads")
	fs.UintVar(&maxRequests, "max-requests", 0, "WAL MaxRequests")
	fs.UintVar(&maxPending, "max-pending", 0, "WAL MaxPending")
	fs.Uint64Var(&generation, "generation", 0, "explicit generation")
	fs.BoolVar(&finishOnLimit, "finish", false, "finish slot when --max-tokens reached")

	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return err
		}
		return usageError("%v", err)
	}
	if fs.NArg() != 0 {
		return usageError("unexpected argument %q", fs.Arg(0))
	}
	set := map[string]bool{}
	fs.Visit(func(f *flag.Flag) { set[f.Name] = true })

	// Validation is grouped by failure class: exitUsage for bad flags,
	// exitInput for values the model would reject (bad ID, empty prompt).
	// --resume's sidecar reads are treated as usage errors (exit 2) so a
	// user with a stale sidecar sees the "delete it" hint with usage text.
	if walPath == "" || id == "" {
		return usageError("--wal and --id are required")
	}
	if resume {
		side, err := readSidecar(walPath)
		if err != nil {
			return usageError("%v", err)
		}
		if side != nil {
			if !set["model"] {
				modelPath = side.Model
			}
			if !set["ctx"] {
				nCtx = side.Ctx
			}
			if !set["batch"] {
				nBatch = side.Batch
			}
			if !set["threads"] {
				nThreads = side.Threads
			} else if nThreads != side.Threads {
				fmt.Fprintf(stderr, "warning: --threads %d differs from the %d this WAL was created with; the committed prefix is unaffected, but continuation equality was only measured with unchanged threads\n", nThreads, side.Threads)
			}
			if !set["chunk"] {
				chunkSize = side.Chunk
			}
			if !set["checkpoint-every"] {
				checkpointEvery = side.CheckpointEvery
			}
			if !set["mark-every"] {
				markEvery = side.MarkEvery
			}
			if !set["replay-mode"] {
				replayModeStr = side.ReplayMode
			}
			if !set["max-tokens"] {
				maxTokens = side.MaxTokens
			}
		}
	}
	if modelPath == "" {
		return usageError("--model is required (no <wal>.gen.json to take it from)")
	}
	if !skra.ValidID(id) {
		return &exitError{code: exitInput, err: fmt.Errorf("invalid --id %q", id)}
	}
	if maxTokens <= 0 {
		return usageError("--max-tokens must be > 0")
	}
	if chunkSize <= 0 {
		return usageError("--chunk must be > 0")
	}
	if markEvery < 0 {
		return usageError("--mark-every must be >= 0")
	}
	if err := validateGenLimits(maxRequests, maxPending, nCtx, nBatch, nThreads); err != nil {
		return err
	}
	if promptText != "" && promptFile != "" {
		return usageError("--prompt and --prompt-file are mutually exclusive")
	}

	var replayMode skra.ReplayMode
	switch replayModeStr {
	case "", "faithful":
		replayMode = skra.ReplayFaithful
	case "fast":
		replayMode = skra.ReplayFast
	case "exact":
		replayMode = skra.ReplayExact
	default:
		return usageError("invalid --replay-mode %q (want faithful, fast, or exact)", replayModeStr)
	}

	if promptFile != "" {
		raw, err := os.ReadFile(promptFile)
		if err != nil {
			return &exitError{code: exitInput, err: fmt.Errorf("reading --prompt-file: %w", err)}
		}
		promptText = string(raw)
	}
	if !resume && promptText == "" {
		return &exitError{code: exitInput, err: errors.New("--prompt or --prompt-file is required unless --resume is set")}
	}

	nSeqMax := walSeqMax(walPath, maxRequests, replayMode)

	backend := &llamaBackend{cfg: skra.LlamaConfig{
		ModelPath:     modelPath,
		NCtx:          uint32(nCtx),
		NBatch:        uint32(nBatch),
		NUBatch:       uint32(nBatch),
		NSeqMax:       nSeqMax,
		NThreads:      int32(nThreads),
		NThreadsBatch: int32(nThreads),
		KVUnified:     true,
		QuietLogs:     true,
	}}
	defer backend.Close()
	p := genParams{
		WAL: walPath, ID: id, Prompt: promptText, MaxTokens: maxTokens, Chunk: chunkSize,
		CheckpointEvery: checkpointEvery, MarkEvery: markEvery, Resume: resume, Replay: replayMode,
		MaxRequests: maxRequests, MaxPending: maxPending, Generation: generation, Finish: finishOnLimit,
		AcceptMissingMark: acceptMissingMark, Stop: stop,
		Sidecar: &genSidecar{Model: modelPath, Ctx: nCtx, Batch: nBatch, Threads: nThreads, Chunk: chunkSize,
			CheckpointEvery: checkpointEvery, MarkEvery: markEvery, ReplayMode: replayModeStr, MaxTokens: maxTokens},
	}
	receipt, err := rf.resolve()
	if err != nil {
		return err
	}
	p.Receipt = &receipt
	return generate(p, backend, stdout, stderr)
}

// walSeqMax picks n_seq_max, which is part of the executor identity and
// must match the WAL's MaxRequests. Prefer the existing WAL's value (the
// WAL is authoritative); otherwise use the --max-requests flag; otherwise
// default per replay mode. If the WAL exists but is unreadable, the guess
// here may be wrong and Open will fail closed.
func walSeqMax(walPath string, flagValue uint, replay skra.ReplayMode) uint32 {
	if cfg, _, err := skra.ReadWALConfig(walPath); err == nil {
		return uint32(cfg.MaxRequests)
	}
	if flagValue > 0 {
		return uint32(flagValue)
	}
	if replay == skra.ReplayExact {
		return 1
	}
	return 2
}

func runRead(args []string, stdout, stderr io.Writer) error {
	fs := flag.NewFlagSet("skra-gen read", flag.ContinueOnError)
	fs.SetOutput(io.Discard)

	var (
		walPath   string
		modelPath string
		filterID  string
		count     uint64
		inclUnpr  bool
	)
	fs.StringVar(&walPath, "wal", "", "WAL path")
	fs.StringVar(&modelPath, "model", "", "optional GGUF model path for vocab-only token decoding")
	fs.StringVar(&filterID, "id", "", "optional request ID filter (printing only; --from stays a global offset)")
	var rf receiptFlags
	rf.register(fs)
	fs.Uint64Var(&count, "count", 0, "maximum records to print (0 = all)")
	fs.BoolVar(&inclUnpr, "include-unproven", false, "also print complete records after the watermark (diagnostic: they may never have been fsynced)")

	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return err
		}
		return usageError("%v", err)
	}
	if fs.NArg() != 0 {
		return usageError("unexpected argument %q", fs.Arg(0))
	}
	if walPath == "" {
		return usageError("--wal is required")
	}

	explicitModel := modelPath != ""
	if !explicitModel {
		if envModel := os.Getenv("SKRA_MODEL_PATH"); envModel != "" {
			if _, statErr := os.Stat(envModel); statErr == nil {
				modelPath = envModel
			}
		}
	}
	var detok func([]skra.Token) (string, error)
	if modelPath != "" {
		v, err := skra.OpenLlamaVocab(modelPath, true)
		if err != nil {
			if explicitModel {
				return err
			}
			fmt.Fprintf(stderr, "warning: vocab decode skipped (%v)\n", err)
		} else {
			defer v.Close()
			detok = v.Detokenize
		}
	}
	receipt, err := rf.resolve()
	if err != nil {
		return err
	}
	return readTokenLinesView(walPath, receipt, count, filterID, detok, stdout, stderr, inclUnpr)
}

// receiptFlags registers and resolves the canonical receipt flags shared by
// generate and read. Register before Parse; resolve only after Parse.
type receiptFlags struct {
	receipt skra.Receipt
	hash    string
}

func (rf *receiptFlags) register(fs *flag.FlagSet) {
	fs.Uint64Var(&rf.receipt.Next, "from", 0, "consumer's persisted next GLOBAL publication offset (0 = unanchored)")
	fs.StringVar(&rf.receipt.PrevID, "expect-prev-id", "", "id of record from-1 as the consumer saw it")
	fs.Uint64Var(&rf.receipt.PrevGeneration, "expect-prev-generation", 0, "generation of record from-1")
	fs.StringVar(&rf.hash, "expect-prev-hash", "", "prefix_hash (hex) of record from-1")
}

func (rf *receiptFlags) resolve() (skra.Receipt, error) {
	return parseReceipt(rf.receipt, rf.hash)
}
