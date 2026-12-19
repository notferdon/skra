//go:build linux

package skra

import (
	"bufio"
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"syscall"
)

// openWAL opens path read-only without blocking on a writer's flock, verifies
// it is a regular file, and returns the file plus its FileInfo. The caller
// must Close the file.
func openWAL(path string) (*os.File, os.FileInfo, error) {
	file, err := os.OpenFile(path, os.O_RDONLY|syscall.O_NONBLOCK, 0)
	if err != nil {
		return nil, nil, err
	}
	info, err := file.Stat()
	if err != nil {
		file.Close()
		return nil, nil, err
	}
	if !info.Mode().IsRegular() {
		file.Close()
		return nil, nil, fmt.Errorf("%w: WAL must be a regular file", ErrInvalid)
	}
	return file, info, nil
}

// errNotRegular reports that a path that must be a regular file is not one.
var errNotRegular = errors.New("not a regular file")

// readRegularBounded reads at most limit+1 bytes of the regular file at path
// without blocking on a FIFO (O_NONBLOCK) or allocating the size of an
// arbitrary file. A result longer than limit means the file is longer than the
// caller allows; callers reject it by length. A non-regular file returns
// errNotRegular.
func readRegularBounded(path string, limit int64) ([]byte, error) {
	f, err := os.OpenFile(path, os.O_RDONLY|syscall.O_NONBLOCK, 0)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	info, err := f.Stat()
	if err != nil {
		return nil, err
	}
	if !info.Mode().IsRegular() {
		return nil, errNotRegular
	}
	return io.ReadAll(io.LimitReader(f, limit+1))
}

// createTempExclusive creates path for writing with O_EXCL so a pre-planted
// file or symlink is never followed or truncated. A stale entry at path is
// unlinked first (unlink does not follow a symlink); if another entry appears
// between the unlink and the create, the exclusive create fails instead.
func createTempExclusive(path string) (*os.File, error) {
	if err := os.Remove(path); err != nil && !errors.Is(err, os.ErrNotExist) {
		return nil, err
	}
	return os.OpenFile(path, os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0600)
}

// WALSummary describes the checksum-valid frame prefix seen by VerifyWAL.
type WALSummary struct {
	Epoch            uint64
	Frames           uint64
	CommittedRecords uint64 // Also the next publication offset.
	CompleteBytes    int64
	TornTailBytes    int64
}

// VerifyWAL inspects a regular WAL file without taking the writer lock,
// repairing the file, or running an executor. Use a closed WAL or a stable
// copy for a definitive inspection. Concurrent writes can be seen before sync.
func VerifyWAL(path string) (WALSummary, error) {
	file, info, err := openWAL(path)
	if err != nil {
		return WALSummary{}, err
	}
	defer file.Close()
	size := info.Size()
	section := io.NewSectionReader(file, 0, size)
	reader := bufio.NewReader(section)
	version, kind, configBody, width, err := decodeFrameVersion(reader)
	if err == io.EOF || err == io.ErrUnexpectedEOF {
		return WALSummary{}, fmt.Errorf("%w: missing or incomplete configuration", ErrCorrupt)
	}
	if err != nil {
		return WALSummary{}, err
	}
	if kind != frameConfig || len(configBody) < 5 {
		return WALSummary{}, fmt.Errorf("%w: expected configuration", ErrCorrupt)
	}
	// Open rejects a CONFIG frame whose limits or identity are invalid even
	// though its checksum is valid; verification must agree.
	if !validConfig(Config{MaxRequests: binary.LittleEndian.Uint16(configBody[:2]), MaxPending: binary.LittleEndian.Uint16(configBody[2:4])}, string(configBody[4:])) {
		return WALSummary{}, fmt.Errorf("%w: invalid configuration", ErrCorrupt)
	}
	summary := WALSummary{Frames: 1, CompleteBytes: int64(width)}
	// A mark is only meaningful at a complete-frame boundary: Open compares
	// the digest only at a frame end equal to the mark's end.
	mark, markErr := readMark(path + markSuffix)
	markAtBoundary := mark != nil && summary.CompleteBytes == mark.end
	// VerifyWAL walks frames independently of InspectWAL: it does not build
	// the request map or Records slice (only counts commit frames), so it is
	// cheaper and lock-free but cannot report per-ID state. Both share
	// decodeFrameVersion and decodeEntry for the actual framing and entry
	// checks.
	for summary.CompleteBytes < size {
		frameVersion, kind, body, width, err := decodeFrameVersion(reader)
		if err == io.EOF || err == io.ErrUnexpectedEOF {
			position, seekErr := section.Seek(0, io.SeekCurrent)
			if seekErr != nil {
				return WALSummary{}, seekErr
			}
			if position != size {
				return WALSummary{}, fmt.Errorf("WAL shortened during verification: %w", io.ErrUnexpectedEOF)
			}
			summary.TornTailBytes = size - summary.CompleteBytes
			break
		}
		if err != nil {
			return WALSummary{}, fmt.Errorf("WAL byte %d: %w", summary.CompleteBytes, err)
		}
		if frameVersion != version {
			return WALSummary{}, fmt.Errorf("%w: mixed frame versions at byte %d", ErrCorrupt, summary.CompleteBytes)
		}
		if kind == frameConfig {
			return WALSummary{}, fmt.Errorf("%w: repeated configuration at byte %d", ErrCorrupt, summary.CompleteBytes)
		}
		entry, err := decodeEntry(kind, body)
		if err != nil {
			return WALSummary{}, fmt.Errorf("WAL byte %d: %w", summary.CompleteBytes, err)
		}
		if kind == frameEpoch {
			if summary.Epoch == math.MaxUint64 || entry.epoch != summary.Epoch+1 {
				return WALSummary{}, fmt.Errorf("%w: invalid owner epoch at byte %d", ErrCorrupt, summary.CompleteBytes)
			}
			summary.Epoch = entry.epoch
		} else if entry.epoch == 0 || entry.epoch != summary.Epoch {
			return WALSummary{}, fmt.Errorf("%w: entry epoch mismatch at byte %d", ErrCorrupt, summary.CompleteBytes)
		}
		if kind == frameCommit && len(entry.data) > 0 {
			summary.CommittedRecords++
		}
		summary.Frames++
		summary.CompleteBytes += int64(width)
		if mark != nil && summary.CompleteBytes == mark.end {
			markAtBoundary = true
		}
	}
	// Open refuses a WAL whose valid prefix ends before its committed
	// watermark; report the same condition instead of a clean summary.
	if markErr != nil {
		return WALSummary{}, markErr
	}
	if mark != nil && !markAtBoundary && summary.CompleteBytes >= mark.end {
		return summary, fmt.Errorf("%w: watermark end %d is not a complete frame boundary", ErrWatermark, mark.end)
	}
	if mark != nil && summary.CompleteBytes < mark.end {
		// On a watermark-mismatch error, the partial summary (frames and
		// records counted before the check) is still returned. Most callers
		// just want the error and ignore it.
		return summary, fmt.Errorf("%w: valid prefix ends at byte %d, watermark at %d", ErrWatermark, summary.CompleteBytes, mark.end)
	}
	return summary, nil
}

// ReadWALConfig returns the configuration and executor identity recorded in a
// WAL's first frame, so tools can reopen a WAL without being told its limits.
// It takes no lock, writes nothing and verifies the frame checksum.
func ReadWALConfig(path string) (Config, string, error) {
	file, info, err := openWAL(path)
	if err != nil {
		return Config{}, "", err
	}
	defer file.Close()
	_, kind, body, _, err := decodeFrameVersion(bufio.NewReader(io.NewSectionReader(file, 0, info.Size())))
	if err == io.EOF || err == io.ErrUnexpectedEOF {
		return Config{}, "", fmt.Errorf("%w: missing or incomplete configuration", ErrCorrupt)
	}
	if err != nil {
		return Config{}, "", err
	}
	if kind != frameConfig || len(body) < 5 {
		return Config{}, "", fmt.Errorf("%w: expected configuration", ErrCorrupt)
	}
	config := Config{MaxRequests: binary.LittleEndian.Uint16(body[:2]), MaxPending: binary.LittleEndian.Uint16(body[2:4])}
	return config, string(body[4:]), nil
}
