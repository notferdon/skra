// Package main implements the skra CLI: pure-Go count-window execution (run)
// and lock-free WAL reading, progress, diagnostic inspection, and verification
// (read, progress, inspect, verify).
package main

import (
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"strconv"
	"strings"

	"github.com/notferdon/skra"
)

// Exit codes. 0 = success; 1 is verify --format-only's format failure;
// 2-9 map to specific failure classes (see usage text for each command).
const (
	exitFormat   = 1 // verify --format-only: WAL unreadable or format check failed
	exitUsage    = 2
	exitInput    = 3
	exitStore    = 4
	exitCapacity = 5
	exitAhead    = 6 // consumer's --from is beyond the log's committed records
	exitUnproven = 9 // consumer's --from points into complete frames after the watermark
)

const topUsage = "usage: skra <run|read|progress|inspect|verify> [flags]"

type exitError struct {
	code int
	err  error
}

func (e *exitError) Error() string { return e.err.Error() }
func (e *exitError) Unwrap() error { return e.err }

func main() {
	os.Exit(execute(os.Args[1:], os.Stdin, os.Stdout, os.Stderr))
}

func execute(args []string, stdin io.Reader, stdout, stderr io.Writer) int {
	if len(args) == 0 {
		fmt.Fprintln(stderr, topUsage)
		return exitUsage
	}

	var err error
	switch args[0] {
	case "run":
		err = runCommand(args[1:], stdin, stdout, stderr)
	case "read":
		err = readCommand(args[1:], stdout, stderr)
	case "progress":
		err = progressCommand(args[1:], stdout, stderr)
	case "inspect":
		err = inspectCommand(args[1:], stdout)
	case "verify":
		err = verifyCommand(args[1:], stdout)
	default:
		err = usageError("unknown command %q", args[0])
	}
	if errors.Is(err, flag.ErrHelp) {
		// flag's -h convention: help goes to stdout, exit 0.
		fmt.Fprintln(stdout, helpText(args[0]))
		return 0
	}
	if err != nil {
		fmt.Fprintln(stderr, err)
	}
	code := exitCode(err)
	if code == exitUsage {
		fmt.Fprintln(stderr, helpText(args[0]))
	}
	return code
}

func exitCode(err error) int {
	if err == nil {
		return 0
	}
	var status *exitError
	switch {
	case errors.As(err, &status):
		return status.code
	case errors.Is(err, skra.ErrInvalid):
		return exitInput
	case errors.Is(err, skra.ErrConsumerAhead):
		return exitAhead
	case errors.Is(err, skra.ErrUnprovenTail):
		return exitUnproven
	case errors.Is(err, skra.ErrCapacity):
		return exitCapacity
	default:
		return exitStore
	}
}

func helpText(command string) string {
	switch command {
	case "run":
		return `usage: skra run --wal PATH --window EVENTS,KEYS --id NAME [--generation N]
       [--max-requests N --max-pending N] [--input FILE|-] [--csv]
       [--resume] [--accept-missing-mark]

Reads JSONL or CSV events from --input (or stdin); exits 4 if a non-empty
WAL has no <wal>.mark and --accept-missing-mark is not given.`
	case "read":
		return `usage: skra read --wal PATH [--from N] [--count M] [--include-unproven]

Read-only; takes no lock; stops at the watermarked prefix unless
--include-unproven. Exit 6 if N > committed records, exit 9 if N points
into the unproven tail.`
	case "progress":
		return `usage: skra progress --wal PATH --id NAME [--include-unproven]

Read-only; takes no lock; reports progress as of the watermarked prefix
unless --include-unproven.`
	case "inspect":
		return `usage: skra inspect --wal PATH

Read-only summary of any Skra WAL; takes no lock.`
	case "verify":
		return `usage: skra verify --wal PATH [--format-only]

Read-only; takes no lock. Checks framing, CRCs, epochs and the <wal>.mark
SHA-256 (exit 4 on failure). --format-only runs library VerifyWAL only:
it still checks the WAL format (including the configuration frame's
limits) and the mark's structure, extent and complete-frame boundary, but
omits the SHA-256 comparison, and exits 1 on failure.`
	default:
		return topUsage
	}
}

func commandFlags(name string) *flag.FlagSet {
	flags := flag.NewFlagSet(name, flag.ContinueOnError)
	// Suppress flag's default usage; we print our own via helpText.
	flags.SetOutput(io.Discard)
	return flags
}

func parseFlags(flags *flag.FlagSet, args []string) error {
	if err := flags.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return err
		}
		return usageError("%v", err)
	}
	if flags.NArg() != 0 {
		return usageError("unexpected argument %q", flags.Arg(0))
	}
	return nil
}

func requireFlag(name, value string) error {
	if value == "" {
		return usageError("--%s is required", name)
	}
	return nil
}

func usageError(format string, args ...any) error {
	return &exitError{code: exitUsage, err: fmt.Errorf(format, args...)}
}

func verifyCommand(args []string, stdout io.Writer) error {
	flags := commandFlags("verify")
	var path string
	var formatOnly bool
	flags.StringVar(&path, "wal", "", "WAL path")
	flags.BoolVar(&formatOnly, "format-only", false,
		"library VerifyWAL only: check the WAL format, configuration limits and the mark's structure, extent and frame boundary, but not its SHA-256")
	if err := parseFlags(flags, args); err != nil {
		return err
	}
	if err := requireFlag("wal", path); err != nil {
		return err
	}

	// VerifyWAL validates complete-frame framing, CRCs and epochs, and checks
	// the mark's structure, extent and frame boundary without comparing its SHA-256.
	// --format-only stops here; a failure is a format error (exit 1) rather
	// than a store error (exit 4).
	summary, err := skra.VerifyWAL(path)
	if err != nil {
		if formatOnly {
			return &exitError{code: exitFormat, err: err}
		}
		return err
	}

	var b strings.Builder
	fmt.Fprintf(&b, "epoch=%d\n", summary.Epoch)
	fmt.Fprintf(&b, "wal_frames=%d\n", summary.Frames)
	fmt.Fprintf(&b, "committed_records=%d\n", summary.CommittedRecords)
	fmt.Fprintf(&b, "committed_offset=%s\n", committedOffset(summary))
	fmt.Fprintf(&b, "complete_bytes=%d\n", summary.CompleteBytes)
	fmt.Fprintf(&b, "torn_tail_bytes=%d\n", summary.TornTailBytes)
	if !formatOnly {
		watermark, err := checkWatermark(path, summary)
		if err != nil {
			return err
		}
		fmt.Fprintf(&b, "watermark=%s\n", watermark)
	}
	_, err = io.WriteString(stdout, b.String())
	return err
}

func committedOffset(s skra.WALSummary) string {
	if s.CommittedRecords == 0 {
		return "none"
	}
	return strconv.FormatUint(s.CommittedRecords-1, 10)
}
