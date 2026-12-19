package main

import (
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"syscall"
)

// genSidecar is skra-gen's own advisory record of the flags a WAL was created
// with (<wal>.gen.json). It lets --resume omit repeated flags. It is NOT part of
// the WAL or checkpoint format and is never trusted for safety: the executor
// identity in the WAL's configuration frame (model SHA-256, llama.cpp version,
// n_ctx, n_batch, ...) is still checked by Open and a mismatch fails closed.
type genSidecar struct {
	Version         int    `json:"version"`
	Model           string `json:"model"`
	Ctx             uint   `json:"ctx"`
	Batch           uint   `json:"batch"`
	Threads         int    `json:"threads"`
	Chunk           int    `json:"chunk"`
	CheckpointEvery uint64 `json:"checkpoint_every"`
	MarkEvery       int    `json:"mark_every"`
	ReplayMode      string `json:"replay_mode"`
	MaxTokens       int    `json:"max_tokens"`
}

const sidecarSuffix = ".gen.json"

// maxSidecar bounds the sidecar read: the real file is a few hundred bytes.
const maxSidecar = 64 << 10

// readSidecarFile reads at most maxSidecar+1 bytes of path without blocking on
// a FIFO and without allocating the size of an arbitrary file. A non-regular
// file is an error.
func readSidecarFile(path string) ([]byte, error) {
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
		return nil, errors.New("not a regular file")
	}
	return io.ReadAll(io.LimitReader(f, maxSidecar+1))
}

func readSidecar(wal string) (*genSidecar, error) {
	raw, err := readSidecarFile(wal + sidecarSuffix)
	if errors.Is(err, os.ErrNotExist) {
		return nil, nil
	}
	if err != nil {
		return nil, fmt.Errorf("unreadable %s%s: %v (delete it and pass all flags explicitly)", wal, sidecarSuffix, err)
	}
	if len(raw) > maxSidecar {
		return nil, fmt.Errorf("unreadable %s%s: larger than %d bytes (delete it and pass all flags explicitly)", wal, sidecarSuffix, maxSidecar)
	}
	var s genSidecar
	if err := json.Unmarshal(raw, &s); err != nil {
		return nil, fmt.Errorf("unreadable %s%s: %v (delete it and pass all flags explicitly)", wal, sidecarSuffix, err)
	}
	if s.Version != 1 {
		return nil, fmt.Errorf("unsupported %s%s version %d (delete it and pass all flags explicitly)", wal, sidecarSuffix, s.Version)
	}
	return &s, nil
}

// writeSidecar replaces <wal>.gen.json atomically (temp -> fsync -> rename -> dir fsync).
func writeSidecar(wal string, s genSidecar) error {
	s.Version = 1
	raw, err := json.MarshalIndent(s, "", "  ")
	if err != nil {
		return err
	}
	raw = append(raw, '\n')

	tmp := wal + sidecarSuffix + ".tmp"
	if err := writeFileSync(tmp, raw); err != nil {
		os.Remove(tmp) // best-effort cleanup; a stale .tmp is harmless
		return err
	}
	if err := os.Rename(tmp, wal+sidecarSuffix); err != nil {
		os.Remove(tmp)
		return err
	}
	return syncDir(filepath.Dir(wal))
}

// writeFileSync creates path exclusively (O_EXCL) with data and fsyncs it. A
// stale entry at path (a leftover temp file or a planted symlink) is unlinked
// first, and unlink does not follow a symlink; if another entry appears in
// between, the exclusive create fails instead of writing through it.
func writeFileSync(path string, data []byte) error {
	if err := os.Remove(path); err != nil && !errors.Is(err, os.ErrNotExist) {
		return err
	}
	f, err := os.OpenFile(path, os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0600)
	if err != nil {
		return err
	}
	if _, err := f.Write(data); err != nil {
		f.Close()
		return err
	}
	if err := f.Sync(); err != nil {
		f.Close()
		return err
	}
	return f.Close()
}

func syncDir(dir string) error {
	d, err := os.Open(dir)
	if err != nil {
		return err
	}
	defer d.Close()
	return d.Sync()
}
