package skra

import (
	"errors"
	"os"
	"syscall"
)

// lockFile is the single-writer fence: it takes an exclusive, non-blocking
// advisory flock on the WAL file's inode, retries on EINTR, and maps
// EWOULDBLOCK/EAGAIN (another owner holds it) to ErrBusy. The lock lives as
// long as the open file; it assumes the WAL path's inode is not replaced while
// the Store has it open.
func lockFile(file *os.File) error {
	for {
		err := syscall.Flock(int(file.Fd()), syscall.LOCK_EX|syscall.LOCK_NB)
		if errors.Is(err, syscall.EINTR) {
			continue
		}
		if errors.Is(err, syscall.EWOULDBLOCK) || errors.Is(err, syscall.EAGAIN) {
			return ErrBusy
		}
		return err
	}
}
