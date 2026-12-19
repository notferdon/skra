package main

import (
	"errors"
	"fmt"

	"github.com/notferdon/skra"
)

// checkWatermark adds the SHA-256 prefix check over WAL[0, end) to VerifyWAL.
// VerifyWAL checks watermark structure, extent and frame-boundary position
// only; without this digest check, verify would miss content tampering below
// the mark. Returns "absent" or "ok", or an error wrapping skra.ErrWatermark.
func checkWatermark(path string, summary skra.WALSummary) (string, error) {
	end, err := skra.VerifiedMarkEnd(path)
	if errors.Is(err, skra.ErrMissingMark) {
		return "absent", nil
	}
	if err != nil {
		return "", err
	}
	// Open never matches a mark that ends at byte 0 (no frame ends there).
	if end == 0 {
		return "", fmt.Errorf("%w: watermark at byte 0 attests no frame", skra.ErrWatermark)
	}
	if end > summary.CompleteBytes {
		return "", fmt.Errorf("%w: complete WAL prefix ends at byte %d, watermark at %d",
			skra.ErrWatermark, summary.CompleteBytes, end)
	}
	return "ok", nil
}
