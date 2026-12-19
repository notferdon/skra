package main

import (
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"math"
	"strings"

	"github.com/notferdon/skra"
)

type outputRecord struct {
	Offset        uint64          `json:"offset"`
	ID            string          `json:"id"`
	Generation    uint64          `json:"generation"`
	RequestOffset uint64          `json:"request_offset"`
	Data          json.RawMessage `json:"data"`
}

func readCommand(args []string, stdout, stderr io.Writer) error {
	flags := commandFlags("read")
	var path string
	var from, count uint64
	var includeUnproven bool
	flags.StringVar(&path, "wal", "", "WAL path")
	flags.Uint64Var(&from, "from", 0, "starting publication offset")
	flags.Uint64Var(&count, "count", math.MaxUint64, "maximum number of outputs")
	addIncludeUnproven(flags, &includeUnproven)
	if err := parseFlags(flags, args); err != nil {
		return err
	}
	if err := requireFlag("wal", path); err != nil {
		return err
	}
	in, err := inspectWindowWAL(path, includeUnproven)
	if err != nil {
		return err
	}
	if _, err := in.CheckReceipt(skra.Receipt{Next: from}); err != nil {
		if errors.Is(err, skra.ErrUnprovenTail) {
			return fmt.Errorf("%w; %s", err, unprovenAdvice(in))
		}
		return err
	}
	unprovenNotice(in, stderr)
	encoder := json.NewEncoder(stdout)
	for offset, emitted := from, uint64(0); offset < in.CommittedRecords && emitted < count; offset, emitted = offset+1, emitted+1 {
		record := in.Records[offset]
		if err := encoder.Encode(outputRecord{
			Offset:        record.Offset,
			ID:            record.Key.ID,
			Generation:    record.Key.Generation,
			RequestOffset: record.Key.Offset,
			Data:          json.RawMessage(record.Data),
		}); err != nil {
			return err
		}
	}
	return nil
}

func progressCommand(args []string, stdout, stderr io.Writer) error {
	flags := commandFlags("progress")
	var path, id string
	var includeUnproven bool
	flags.StringVar(&path, "wal", "", "WAL path")
	flags.StringVar(&id, "id", "", "request ID")
	addIncludeUnproven(flags, &includeUnproven)
	if err := parseFlags(flags, args); err != nil {
		return err
	}
	if err := requireFlag("wal", path); err != nil {
		return err
	}
	if err := requireFlag("id", id); err != nil {
		return err
	}
	if !skra.ValidID(id) {
		return usageError("--id must contain 1–64 ASCII letters, digits, dots, underscores or hyphens")
	}
	in, err := inspectWindowWAL(path, includeUnproven)
	if err != nil {
		return err
	}
	unprovenNotice(in, stderr)
	progress, err := in.Request(id)
	if err != nil {
		return err
	}
	_, err = fmt.Fprintf(stdout, "id=%s generation=%d next_offset=%d active=%t pending=%t\n",
		id, progress.Generation, progress.NextOffset, progress.Active, progress.Pending)
	return err
}

func inspectCommand(args []string, stdout io.Writer) error {
	flags := commandFlags("inspect")
	var path string
	flags.StringVar(&path, "wal", "", "WAL path")
	if err := parseFlags(flags, args); err != nil {
		return err
	}
	if err := requireFlag("wal", path); err != nil {
		return err
	}
	in, err := skra.InspectWAL(path)
	if err != nil {
		return err
	}
	var b strings.Builder
	fmt.Fprintf(&b, "format_version=%d\nexecutor=%s\nmax_requests=%d\nmax_pending=%d\n", in.Version, in.Identity, in.Config.MaxRequests, in.Config.MaxPending)
	fmt.Fprintf(&b, "epoch=%d\nwal_frames=%d\ncommitted_records=%d\ncomplete_bytes=%d\ntorn_tail_bytes=%d\n", in.Epoch, in.Frames, in.CommittedRecords, in.CompleteBytes, in.TornTailBytes)
	fmt.Fprintf(&b, "watermark=%s\nwatermark_end=%d\nwriter_lock=%s\ngeneration_floor=%d\nrequests=%d\n", in.Watermark, in.WatermarkEnd, in.WriterLock, in.GenerationFloor, len(in.Requests))
	fmt.Fprintf(&b, "proven_bytes=%d\nproven_records=%d\nunproven_frames=%d\nunproven_records=%d\n", in.ProvenBytes, in.ProvenRecords, in.UnprovenFrames, in.UnprovenRecords)
	for _, r := range in.Requests {
		state := "finished"
		if r.Active {
			state = "active"
		}
		fmt.Fprintf(&b, "request id=%s generation=%d next_offset=%d state=%s pending=%t checkpoints=%d\n", r.ID, r.Generation, r.NextOffset, state, r.Pending, r.Checkpoints)
	}
	if in.WriterLock == "held" {
		b.WriteString("note=a writer holds this WAL; complete frames whose fsync has not returned may be included\n")
	}
	if in.UnprovenFrames > 0 {
		b.WriteString("note=diagnostic view: this summary includes the ")
		b.WriteString(in.UnprovenNotice())
		b.WriteString("; read and progress stop at the proven prefix by default\n")
	}
	_, err = io.WriteString(stdout, b.String())
	return err
}

// inspectWindowWAL reads a window-executor WAL lock-free and read-only,
// refusing other executors. It stops at a valid watermark by default;
// includeUnproven returns every complete frame instead.
func inspectWindowWAL(path string, includeUnproven bool) (skra.Inspection, error) {
	inspect := skra.InspectProven
	if includeUnproven {
		inspect = skra.InspectWAL
	}
	in, err := inspect(path)
	if err != nil {
		return in, err
	}
	if _, _, err := windowFromIdentity(in.Config, in.Identity); err != nil {
		return skra.Inspection{}, err
	}
	return in, nil
}

func windowFromIdentity(config skra.Config, identity string) (skra.Config, skra.Window, error) {
	spec, ok := strings.CutPrefix(identity, "count-window/v1/")
	events, keys, split := strings.Cut(spec, "/")
	if !ok || !split {
		return skra.Config{}, skra.Window{}, fmt.Errorf("unsupported WAL executor %q", identity)
	}
	window, err := parseWindow(events + "," + keys)
	if err != nil {
		return skra.Config{}, skra.Window{}, fmt.Errorf("invalid WAL executor %q: %w", identity, err)
	}
	if window.Identity() != identity {
		return skra.Config{}, skra.Window{}, fmt.Errorf("noncanonical WAL executor %q", identity)
	}
	return config, window, nil
}

func addIncludeUnproven(flags *flag.FlagSet, v *bool) {
	flags.BoolVar(v, "include-unproven", false,
		"also show complete frames after the watermark (diagnostic: they may never have been fsynced)")
}

func unprovenAdvice(in skra.Inspection) string {
	advice := "to make it durable, open the WAL as its writer (e.g. skra run --resume with the same input: Open adopts the tail, fsyncs it and re-marks it under the writer lock), or pass --include-unproven to read it anyway (not proven durable)"
	if in.WriterLock == "held" {
		advice = "a writer holds this WAL: its next watermark (Close) will prove these frames; " + advice
	}
	return advice
}

// unprovenNotice tells the reader on stderr what the default view left out,
// or, with --include-unproven, that unproven records are included.
func unprovenNotice(in skra.Inspection, stderr io.Writer) {
	if in.UnprovenFrames == 0 {
		return
	}
	if in.ProvenView {
		fmt.Fprintf(stderr, "notice: stopped at the proven prefix; %s; %s\n", in.UnprovenNotice(), unprovenAdvice(in))
		return
	}
	fmt.Fprintf(stderr, "warning: --include-unproven: output includes the %s\n", in.UnprovenNotice())
}
