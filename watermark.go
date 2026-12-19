//go:build linux

package skra

import (
	"bufio"
	"bytes"
	"crypto/sha256"
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"os"
	"path/filepath"
	"syscall"
)

// The committed watermark lives beside the WAL at <wal>.mark. It is
// independent of the WAL: a 52-byte record replaced by temp file, fsync,
// rename and directory fsync. It records a WAL length that was synced when the
// mark was written and the SHA-256 of WAL bytes [0, length). (A CRC32C chain
// cannot serve: every frame ends with its own CRC32C, so a running CRC32C
// over whole frames is a constant residue independent of content.)
//
//	magic "SKRM" | version u8 = 1 | 3 zero bytes | end u64 |
//	sha256 [32]byte | crc32c u32 over the preceding 48 bytes
//
// Replay fails with ErrWatermark if the WAL's valid prefix ends before the
// mark, or if the bytes up to the mark hash differently. A missing mark is
// accepted only for creation-time content (an empty file, an incomplete
// configuration frame, or the configuration frame and nothing else: a crash
// between creation and the first mark). Any other markless WAL (version 1, or
// a lost or deleted mark) fails with ErrMissingMark unless
// Options.AcceptMissingMark is set; see MarkPolicy.
const (
	markSuffix  = ".mark"
	markSize    = 52
	markVersion = 1
)

var markMagic = [4]byte{'S', 'K', 'R', 'M'}

type watermark struct {
	end    int64
	digest []byte
}

func encodeMark(m watermark) []byte {
	b := make([]byte, markSize)
	copy(b, markMagic[:])
	b[4] = markVersion
	binary.LittleEndian.PutUint64(b[8:], uint64(m.end))
	copy(b[16:48], m.digest)
	binary.LittleEndian.PutUint32(b[48:], frameCRC(b[:48]))
	return b
}

// parseMark validates the mark file's header and returns its watermark, or a
// descriptive error. The layout is documented at the top of the file.
func parseMark(b []byte) (*watermark, error) {
	if len(b) != markSize {
		return nil, fmt.Errorf("size %d, want %d", len(b), markSize)
	}
	if !bytes.Equal(b[:4], markMagic[:]) {
		return nil, errors.New("bad magic")
	}
	if b[4] != markVersion {
		return nil, fmt.Errorf("version %d, want %d", b[4], markVersion)
	}
	if !bytes.Equal(b[5:8], []byte{0, 0, 0}) {
		return nil, errors.New("reserved bytes not zero")
	}
	if got, want := binary.LittleEndian.Uint32(b[48:]), frameCRC(b[:48]); got != want {
		return nil, fmt.Errorf("crc %#x != %#x", got, want)
	}
	end := binary.LittleEndian.Uint64(b[8:])
	if end > 1<<62 {
		return nil, fmt.Errorf("watermark length %d out of range", end)
	}
	return &watermark{end: int64(end), digest: bytes.Clone(b[16:48])}, nil
}

func readMark(path string) (*watermark, error) {
	b, err := readRegularBounded(path, markSize)
	if errors.Is(err, fs.ErrNotExist) {
		return nil, nil
	}
	if errors.Is(err, errNotRegular) {
		return nil, fmt.Errorf("%w: unreadable watermark %s: not a regular file", ErrWatermark, path)
	}
	if err != nil {
		return nil, err
	}
	wm, err := parseMark(b)
	if err != nil {
		return nil, fmt.Errorf("%w: unreadable watermark %s: %v", ErrWatermark, path, err)
	}
	return wm, nil
}

// walSync fsyncs the WAL file. It is a variable only so tests can observe
// the order of syncs and mark writes and inject sync failures.
var walSync = func(f *os.File) error { return f.Sync() }

// markTrace, when non-nil (tests only), observes mark-write steps.
var markTrace func(event string, end int64)

// writeMark is the only path that writes <wal>.mark (Open, Close,
// SyncWatermark, and so skra-gen's periodic refresh), with the writer lock
// held. It fsyncs the WAL and checks the file is exactly s.end bytes before
// attesting that prefix, so a mark never covers unsynced bytes. An fsync,
// stat or size failure poisons the handle (ErrUnusable). A later failure
// (temp-file create, write, sync, rename or directory sync) is returned as an
// error without poisoning: the handle stays usable and a following mark write
// or Open re-attests the prefix. Until the rename the previous mark stays; if
// only the final directory sync fails, the newer mark is already in place but
// may not be durable (it attests only bytes fsynced and size-checked above).
// This is also how Open adopts complete frames a dead owner left in the page
// cache: they are fsynced before any mark covers them.
func (s *Store) writeMark() error {
	if err := walSync(s.file); err != nil {
		return s.markFailed(fmt.Errorf("fsync WAL before watermark: %w", err))
	}
	info, err := s.file.Stat()
	if err != nil {
		return s.markFailed(err)
	}
	if info.Size() != s.end {
		return s.markFailed(fmt.Errorf("%w: WAL is %d bytes, watermark would attest %d", ErrWatermark, info.Size(), s.end))
	}
	if markTrace != nil {
		markTrace("mark-tmp-write", s.end)
	}
	tmp := s.markPath + ".tmp"
	f, err := createTempExclusive(tmp)
	if err != nil {
		return err
	}
	// Remove the temp file if anything below fails; a successful Rename
	// makes it disappear on its own.
	committed := false
	defer func() {
		if !committed {
			_ = os.Remove(tmp)
		}
	}()
	_, err = f.Write(encodeMark(watermark{end: s.end, digest: s.digest.Sum(nil)}))
	if err == nil {
		err = f.Sync()
	}
	if err = errors.Join(err, f.Close()); err != nil {
		return err
	}
	if markTrace != nil {
		markTrace("mark-rename", s.end)
	}
	if err := os.Rename(tmp, s.markPath); err != nil {
		return err
	}
	committed = true
	return syncDirectory(filepath.Dir(s.markPath))
}

// MarkPolicy outcomes classify whether Open requires missing-mark consent.
const (
	// MarkPresent means <wal>.mark exists; Open verifies its digest under lock.
	MarkPresent = "present"
	// MarkNew means the WAL does not exist yet or is zero bytes.
	MarkNew = "new"
	// MarkIncompleteCreation means the first frame is incomplete. Open
	// re-initialises it only if its bytes are a prefix of the caller's exact
	// v2 CONFIG frame; otherwise Open fails with ErrCorrupt, unchanged.
	MarkIncompleteCreation = "incomplete-creation"
	// MarkCreationOnly means only the initial CONFIG frame exists, with no trailing bytes.
	MarkCreationOnly = "creation-only"
	// MarkAcceptedMissing means a non-creation markless WAL was accepted via explicit consent.
	MarkAcceptedMissing = "accepted-missing"
)

// MarkPolicy classifies path the way Open's missing-mark check does, without
// taking the lock or modifying anything, so a front end can refuse early with
// a friendlier message (Open repeats the check under the writer lock). It
// returns ErrMissingMark when Open would refuse (accept false). A present mark
// is reported, not verified.
func MarkPolicy(path string, accept bool) (string, error) {
	if _, err := os.Stat(path + markSuffix); err == nil {
		return MarkPresent, nil
	} else if !errors.Is(err, fs.ErrNotExist) {
		return "", err
	}
	file, err := os.OpenFile(path, os.O_RDONLY|syscall.O_NONBLOCK, 0)
	if errors.Is(err, fs.ErrNotExist) {
		return MarkNew, nil
	}
	if err != nil {
		return "", err
	}
	defer file.Close()
	info, err := file.Stat()
	if err != nil {
		return "", err
	}
	if info.Size() == 0 {
		return MarkNew, nil
	}
	version, _, _, width, err := decodeFrameVersion(bufio.NewReader(file))
	if err == io.EOF || err == io.ErrUnexpectedEOF {
		return MarkIncompleteCreation, nil
	}
	if err != nil {
		return "", err
	}
	if int64(width) == info.Size() {
		return MarkCreationOnly, nil
	}
	// By this point the WAL exists, has content, and is not creation-only —
	// the mark is missing on a non-trivial log. Accepting it requires explicit
	// consent because whole-frame loss below a lost mark cannot be ruled out.
	if accept {
		return MarkAcceptedMissing, nil
	}
	return "", fmt.Errorf("%w: %s (format v%d, %d bytes) has no %s; whole-frame loss below a lost mark cannot be ruled out",
		ErrMissingMark, path, version, info.Size(), filepath.Base(path+markSuffix))
}

// VerifiedMarkEnd returns the end of the WAL prefix that path's watermark
// attests, after checking that the mark is readable and that the SHA-256 of
// WAL[0, end) equals the mark's digest. It is read-only and lock-free (a
// caller that then mutates the WAL must hold the writer lock and call it again
// under that lock). A missing mark returns ErrMissingMark; an unreadable,
// overlong or mismatched mark returns ErrWatermark.
func VerifiedMarkEnd(path string) (int64, error) {
	mark, err := readMark(path + markSuffix)
	if err != nil {
		return 0, err
	}
	if mark == nil {
		return 0, fmt.Errorf("%w: no %s", ErrMissingMark, filepath.Base(path+markSuffix))
	}
	f, err := os.Open(path)
	if err != nil {
		return 0, err
	}
	defer f.Close()
	digest := sha256.New()
	n, err := io.Copy(digest, io.NewSectionReader(f, 0, mark.end))
	if err != nil {
		return 0, err
	}
	if n != mark.end {
		return 0, fmt.Errorf("%w: WAL has %d bytes, watermark at %d", ErrWatermark, n, mark.end)
	}
	if !bytes.Equal(digest.Sum(nil), mark.digest) {
		return 0, fmt.Errorf("%w: WAL prefix differs from watermark below byte %d", ErrWatermark, mark.end)
	}
	return mark.end, nil
}
