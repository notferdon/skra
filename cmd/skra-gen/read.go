package main

// Read path: committed TOKENS records out of a token WAL, and the JSON-line
// output shared by generation, backfill and read.

import (
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"

	"github.com/notferdon/skra"
)

// readTokenLines prints committed TOKENS records of a token WAL, read-only.
// r.Next is a GLOBAL publication offset (the consumer's persisted receipt); the
// receipt is checked before anything is printed. filterID only filters what
// is printed; it never changes what an offset means.
// It is readTokenLinesView with a discarded stderr and the proven view.
func readTokenLines(wal string, r skra.Receipt, count uint64, filterID string, detok func([]skra.Token) (string, error), stdout io.Writer) error {
	return readTokenLinesView(wal, r, count, filterID, detok, stdout, io.Discard, false)
}

// unprovenAdvice is skra-gen's recovery instruction for an unproven tail.
const unprovenAdvice = "to make it durable, open the WAL as its writer: skra-gen --resume " +
	"(with --from and the --expect-prev-* receipt) adopts the tail, fsyncs it " +
	"and re-marks it under the writer lock, then delivers from your receipt; " +
	"or pass --include-unproven to read it anyway (not proven durable)"

// readTokenLinesView is readTokenLines with the view selectable: by default
// it stops at the proven (watermarked) prefix and reports the unproven tail
// on stderr; includeUnproven reads the diagnostic view with a warning.
func readTokenLinesView(wal string, r skra.Receipt, count uint64, filterID string, detok func([]skra.Token) (string, error), stdout, stderr io.Writer, includeUnproven bool) error {
	inspect := skra.InspectProven
	if includeUnproven {
		inspect = skra.InspectWAL
	}
	view, err := inspect(wal)
	if err != nil {
		return err
	}
	if _, err := view.CheckReceipt(r); err != nil {
		if errors.Is(err, skra.ErrUnprovenTail) {
			return fmt.Errorf("%w; %s", err, unprovenAdvice)
		}
		return err
	}
	if view.UnprovenFrames > 0 {
		if includeUnproven {
			fmt.Fprintf(stderr, "warning: --include-unproven: output includes the %s\n", view.UnprovenNotice())
		} else {
			fmt.Fprintf(stderr, "notice: stopped at the proven prefix; %s; %s\n", view.UnprovenNotice(), unprovenAdvice)
		}
	}
	var recs []skra.Record
	for _, rec := range view.Records[r.Next:] {
		if filterID != "" && rec.Key.ID != filterID {
			continue
		}
		recs = append(recs, rec)
		if count > 0 && uint64(len(recs)) == count {
			break
		}
	}
	return emitRecords(recs, detok, stdout)
}

// emitRecords prints TOKENS records as JSON lines; the one output path shared
// by generation, backfill and read.
func emitRecords(recs []skra.Record, detok func([]skra.Token) (string, error), stdout io.Writer) error {
	for _, rec := range recs {
		tr, err := skra.DecodeTokensRecord(rec.Data)
		if err != nil {
			// Format err with %v so DecodeTokensRecord's ErrInvalid is not
			// wrapped (exitCode maps ErrInvalid to exit 3 instead of exit 4).
			return fmt.Errorf("%w at publication offset %d: %v", skra.ErrCorrupt, rec.Offset, err)
		}
		var text string
		if detok != nil {
			if text, err = detok(tr.Tokens); err != nil {
				return err
			}
		}
		line, err := json.Marshal(tokenLine{
			Offset: rec.Offset, ID: rec.Key.ID, Generation: rec.Key.Generation,
			StartPos: tr.StartPos, Tokens: tr.Tokens, EOG: tr.EOG, Text: text,
			PrefixHash: hex.EncodeToString(tr.PrefixHash[:]),
		})
		if err != nil {
			return err
		}
		if _, err := fmt.Fprintln(stdout, string(line)); err != nil {
			return err
		}
	}
	return nil
}
