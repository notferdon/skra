package skra

// Checkpoint writing, retention and crash-leftover GC for a Store. Restoring
// slots from checkpoints at Open is recoverSlots (store.go) and RecoverSlot
// (checkpoint.go).

import (
	"bytes"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"
)

// Checkpoint writes a checkpoint of id's active slot now: snapshot to a temp
// file, fsync, rename, fsync the directory, then append and fsync a CKPT record.
func (s *Store) Checkpoint(epoch uint64, id string) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if err := s.ready(); err != nil {
		return err
	}
	if s.recov == nil {
		return fmt.Errorf("%w: executor does not support checkpoints", ErrConfig)
	}
	if epoch == 0 || epoch != s.epoch {
		return ErrEpoch
	}
	r := s.requests[id]
	if r == nil || !r.Active {
		return ErrSequence
	}
	return s.checkpointLocked(id, r)
}

func (s *Store) maybeCheckpoint() {
	if s.opts.CheckpointEvery == 0 || s.recov == nil || s.failure != nil {
		return
	}
	ids := make([]string, 0, len(s.requests))
	for id, r := range s.requests {
		if r.Active {
			ids = append(ids, id)
		}
	}
	sort.Strings(ids)
	for _, id := range ids {
		r := s.requests[id]
		cursor, err := s.recov.SlotCursor(r.slot)
		if err != nil || cursor == 0 {
			continue
		}
		if cursor <= r.lastCkpt {
			continue // cursor did not advance (guards unsigned underflow)
		}
		if cursor-r.lastCkpt < s.opts.CheckpointEvery {
			continue
		}
		if err := s.checkpointLocked(id, r); err != nil {
			if s.failure != nil {
				return // the CKPT append failed and poisoned the handle
			}
			s.ckptSkips++
		}
	}
}

func (s *Store) checkpointLocked(id string, r *request) error {
	if s.version < walVersion {
		// apply would reject the CKPT frame; refuse before the snapshot and
		// its file are produced so no orphan file is left behind.
		return fmt.Errorf("%w: CKPT frames need WAL format version %d, this WAL is version %d", ErrConfig, walVersion, s.version)
	}
	cursor, err := s.recov.SlotCursor(r.slot)
	if err != nil {
		return err
	}
	if cursor == 0 {
		return fmt.Errorf("%w: nothing to checkpoint", ErrInvalid)
	}
	var buf bytes.Buffer
	meta, err := s.recov.SnapshotSlot(r.slot, &buf)
	if err != nil {
		return fmt.Errorf("executor: %w", err)
	}
	data := wrapCheckpointFile(s.identity, buf.Bytes())
	rec := ckptRecord{size: uint64(len(data)), sum: fileSum(data), meta: meta}
	rec.name = fmt.Sprintf("%s-g%d-o%d-%x.ckpt", id, r.Generation, r.NextOffset, rec.sum[:8])
	if err := s.writeCheckpointFile(rec.name, data); err != nil {
		return err
	}
	e := entry{kind: frameCkpt, epoch: s.epoch, key: Key{ID: id, Generation: r.Generation, Offset: r.NextOffset}, data: rec.encode()}
	if len(e.data) > maxBlob {
		return fmt.Errorf("%w: CKPT record too large", ErrInvalid)
	}
	if err := s.apply(&e, false); err != nil {
		return err
	}
	if err := s.append(frameCkpt, e.encode()); err != nil {
		return err
	}
	faultAt("ckpt-after-record")
	r.lastCkpt = cursor
	// Retention runs only after the newer CKPT record is durable (the append
	// above synced it), so a crash here leaves at most extra files, which the
	// next Open's GC or retention removes.
	r.ckptFiles = appendUniqueName(r.ckptFiles, rec.name)
	s.applyRetention(r, "")
	return nil
}

// appendUniqueName appends name, moving an existing equal name (a checkpoint
// with identical content and key) to the end instead of duplicating it.
func appendUniqueName(names []string, name string) []string {
	out := names[:0:0]
	for _, n := range names {
		if n != name {
			out = append(out, n)
		}
	}
	return append(out, name)
}

// applyRetention deletes checkpoint files of r beyond Options.CheckpointKeep,
// except the file named protect (the checkpoint recovery restored from), which
// is kept even if it is older than the newest CheckpointKeep files. The result
// therefore keeps the newest CheckpointKeep names plus protect if protect is
// not among them.
func (s *Store) applyRetention(r *request, protect string) {
	keep := s.opts.CheckpointKeep
	if len(r.ckptFiles) <= keep {
		return
	}
	cut := len(r.ckptFiles) - keep
	var kept []string
	removed := false
	for i, name := range r.ckptFiles {
		if i >= cut || name == protect {
			kept = append(kept, name)
			continue
		}
		if err := os.Remove(filepath.Join(s.ckptDir, name)); err == nil {
			s.gc.RemovedRetention++
			removed = true
		}
	}
	r.ckptFiles = kept
	if removed {
		_ = syncDirectory(s.ckptDir)
	}
}

// CheckpointGC counts checkpoint files removed by this handle.
type CheckpointGC struct {
	RemovedTemp      int  // stale "<name>.ckpt.tmp" files (crash after the temp write)
	RemovedOrphans   int  // final files no CKPT record names (crash after rename, before the record)
	RemovedRetention int  // referenced files beyond Options.CheckpointKeep
	Examined         int  // directory entries looked at by the Open-time sweep
	Truncated        bool // the sweep read gcMaxEntries entries; any further entries were not examined by this Open
}

// gcMaxEntries bounds the Open-time sweep of the checkpoint directory.
const gcMaxEntries = 4096

// maxCheckpointFile bounds the checkpoint file Open will read (1 GiB). The
// CKPT record states the expected size; a larger claim is treated as an
// unusable checkpoint (recovery falls back to an older one or to replay).
const maxCheckpointFile = 1 << 30

// CheckpointGCStats reports checkpoint files this handle removed.
func (s *Store) CheckpointGCStats() CheckpointGC {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.gc
}

// sweepCheckpointDir runs once during Open after recoverSlots under the
// exclusive WAL lock, examining at most gcMaxEntries entries in directory
// order; entries past the bound wait for a later Open.
//
// It removes regular files matching "<validCkptName>.ckpt.tmp" or
// "<validCkptName>.ckpt" absent from s.ckptRefs. Active generations' CKPT
// files stay referenced; finished generations drop their references during
// replay, so their files become eligible. Other entries are untouched.
func (s *Store) sweepCheckpointDir() {
	dir, err := os.Open(s.ckptDir)
	if err != nil {
		return
	}
	entries, _ := dir.ReadDir(gcMaxEntries)
	_ = dir.Close()
	s.gc.Examined = len(entries)
	// ReadDir(n) has no "more entries" signal, so a full batch reports Truncated.
	s.gc.Truncated = len(entries) == gcMaxEntries
	removed := false
	for _, e := range entries {
		if !e.Type().IsRegular() {
			continue // directories, symlinks, devices: never touched
		}
		name := e.Name()
		switch {
		case strings.HasSuffix(name, ".ckpt.tmp") && validCkptName(strings.TrimSuffix(name, ".tmp")):
			// TrimSuffix yields "foo.ckpt"; dot names fail validCkptName.
			if os.Remove(filepath.Join(s.ckptDir, name)) == nil {
				s.gc.RemovedTemp++
				removed = true
			}
		case strings.HasSuffix(name, ".ckpt") && validCkptName(name):
			if _, referenced := s.ckptRefs[name]; referenced {
				continue
			}
			if os.Remove(filepath.Join(s.ckptDir, name)) == nil {
				s.gc.RemovedOrphans++
				removed = true
			}
		}
	}
	if removed {
		_ = syncDirectory(s.ckptDir)
	}
}

// writeCheckpointFile makes data durable at ckptDir/name (temp file -> fsync
// -> atomic rename -> directory fsync) before the caller appends any CKPT WAL
// frame, so a durable WAL record never points to an undurable side file.
func (s *Store) writeCheckpointFile(name string, data []byte) error {
	if err := os.Mkdir(s.ckptDir, 0700); err == nil {
		if err := syncDirectory(filepath.Dir(s.ckptDir)); err != nil {
			return err
		}
	} else if !errors.Is(err, os.ErrExist) {
		return err
	}
	faultAt("ckpt-before-temp")
	final := filepath.Join(s.ckptDir, name)
	tmp := final + ".tmp"
	f, err := createTempExclusive(tmp)
	if err != nil {
		return err
	}
	_, err = f.Write(data)
	faultAt("ckpt-after-temp-write")
	if err == nil {
		err = f.Sync()
	}
	if err = errors.Join(err, f.Close()); err != nil {
		_ = os.Remove(tmp)
		return err
	}
	faultAt("ckpt-after-temp-fsync")
	if err := os.Rename(tmp, final); err != nil {
		_ = os.Remove(tmp)
		return err
	}
	faultAt("ckpt-after-rename")
	err = syncDirectory(s.ckptDir)
	faultAt("ckpt-after-dirsync")
	return err
}

// removeCheckpointFiles performs best-effort cleanup when a generation finishes;
// remove errors are ignored because checkpoints are rebuildable cache.
func (s *Store) removeCheckpointFiles(r *request) {
	for _, name := range r.ckptFiles {
		_ = os.Remove(filepath.Join(s.ckptDir, name))
	}
}
