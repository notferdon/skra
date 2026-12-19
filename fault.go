package skra

// Test tooling: crash injection for a crash harness that is not part of this
// repository. Nil in production, where these hooks have no effect.

import "os"

// FaultHook is the crash-injection point around the WAL write and fsync in
// appendRaw. It is QA test tooling, not part of the supported API: it is
// read without synchronization on every appendRaw / faultAt call. Tests must
// install it before creating the Store they want to fault, and remove it after
// all such Stores are closed.
// Points, in order: "before-write", "mid-frame" (the hook may perform a
// partial WriteAt at off and exit), "after-write" (written, not yet fsynced),
// "after-fsync" (durable, not yet published to readers). The hook is called
// with s.mu held and must not call back into the Store.
var FaultHook func(point string, f *os.File, off int64, data []byte)

func (s *Store) fault(point string, data []byte) {
	if FaultHook != nil {
		FaultHook(point, s.file, s.end, data)
	}
}

// faultAt fires FaultHook for points that are not tied to a WAL write
// (checkpoint file steps, recovery steps).
func faultAt(point string) {
	if FaultHook != nil {
		FaultHook(point, nil, 0, nil)
	}
}
