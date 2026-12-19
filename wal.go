package skra

import (
	"bytes"
	"encoding/binary"
	"errors"
	"fmt"
	"hash/crc32"
	"io"
)

const (
	frameHeader  = 16
	maxBlob      = 64 << 10
	maxID        = 64
	maxFrameBody = maxBlob + 8 + 1 + maxID + 16
	// walVersion is written into every frame of a WAL created by this code.
	// Version 1 files (no RELEASE/ABORT, no watermark) still replay; their
	// frames keep version 1 so an older binary never sees mixed versions.
	walVersion       = 2
	walVersionLegacy = 1
)

var (
	walMagic = [4]byte{'S', 'K', 'R', 'A'}
	crcTable = crc32.MakeTable(crc32.Castagnoli)
	// ErrCorrupt reports framing, checksum, version, or entry-layout corruption
	// that fails recovery closed instead of truncating as a torn tail.
	ErrCorrupt = errors.New("skra: corrupt WAL")
)

type frameKind byte

const (
	frameConfig frameKind = iota + 1
	frameEpoch
	frameBegin
	frameReserve
	frameCommit
	frameFinish
	frameRelease // v2: forget a finished ID; raises the generation floor.
	frameAbort   // v2: drop a pending reservation and return its permit.
	frameCkpt    // v2: a durable executor checkpoint file for a slot (accelerator only).
)

func frameCRC(data []byte) uint32 {
	return crc32.Checksum(data, crcTable)
}

func encodeFrame(kind frameKind, body []byte) []byte {
	return encodeFrameVersion(walVersion, kind, body)
}

// encodeFrameVersion encodes one WAL frame: 16-byte header ("SKRA", version,
// kind, 2 zero bytes, body length B, header CRC32C over [0,12)), B-byte body,
// and trailing CRC32C over [0,16+B). The separate header CRC lets decoders
// reject corrupt lengths before allocating the body.
func encodeFrameVersion(version byte, kind frameKind, body []byte) []byte {
	frame := make([]byte, frameHeader+len(body)+4)
	copy(frame, walMagic[:])
	frame[4] = version
	frame[5] = byte(kind)
	binary.LittleEndian.PutUint32(frame[8:12], uint32(len(body)))
	binary.LittleEndian.PutUint32(frame[12:16], frameCRC(frame[:12]))
	copy(frame[frameHeader:], body)
	binary.LittleEndian.PutUint32(frame[len(frame)-4:], frameCRC(frame[:len(frame)-4]))
	return frame
}

// decodeFrame distinguishes clean EOF, an incomplete trailing frame, and
// corruption. It never returns a record from an incomplete frame. It is the
// version-agnostic wrapper used by tests that do not need the frame version.
func decodeFrame(r io.Reader) (frameKind, []byte, int, error) {
	_, kind, body, size, err := decodeFrameVersion(r)
	return kind, body, size, err
}

// decodeFrameVersion reads one WAL frame and separates clean EOF, plausible
// torn tail (io.ErrUnexpectedEOF), and corruption (ErrCorrupt).
//
// A frame is replayable only when all B+20 bytes and both CRCs verify. Any
// invalid available magic, version, kind (v1 allows only kinds 1..6), reserved
// byte, length bound, or partial CRC byte returns ErrCorrupt so Store.replay
// fails closed rather than silently truncating corruption as a torn tail.
func decodeFrameVersion(r io.Reader) (byte, frameKind, []byte, int, error) {
	var header [frameHeader]byte
	n, err := io.ReadFull(r, header[:])
	if n == 0 && err == io.EOF {
		return 0, 0, nil, 0, io.EOF
	}
	if err != nil && err != io.EOF && err != io.ErrUnexpectedEOF {
		return 0, 0, nil, 0, err
	}
	version := header[4]
	kind := frameKind(header[5])
	// Validate only bytes present: a short read is a torn tail, but any
	// present contradictory header byte is corruption.
	if !validMagicPrefix(header[:min(n, len(walMagic))]) {
		return 0, 0, nil, 0, fmt.Errorf("%w: frame magic", ErrCorrupt)
	}
	if err := validateHeaderFields(version, kind, [2]byte{header[6], header[7]}, n); err != nil {
		return 0, 0, nil, 0, err
	}
	size := binary.LittleEndian.Uint32(header[8:12])
	if n >= 12 {
		if size > maxFrameBody || size < minimumBody(kind) {
			return 0, 0, nil, 0, fmt.Errorf("%w: frame length %d", ErrCorrupt, size)
		}
		var expected [4]byte
		binary.LittleEndian.PutUint32(expected[:], frameCRC(header[:12]))
		if !bytes.Equal(header[12:n], expected[:n-12]) {
			return 0, 0, nil, 0, fmt.Errorf("%w: frame header checksum", ErrCorrupt)
		}
	}
	if n < len(header) {
		return 0, 0, nil, 0, io.ErrUnexpectedEOF
	}

	payload := make([]byte, int(size)+4)
	count, err := io.ReadFull(r, payload)
	if err != nil && err != io.EOF && err != io.ErrUnexpectedEOF {
		return 0, 0, nil, 0, err
	}
	if count < int(size) {
		return 0, 0, nil, 0, io.ErrUnexpectedEOF
	}
	body := payload[:size]
	checksum := crc32.Update(frameCRC(header[:]), crcTable, body)
	var expected [4]byte
	binary.LittleEndian.PutUint32(expected[:], checksum)
	if !bytes.Equal(payload[size:count], expected[:count-int(size)]) {
		return 0, 0, nil, 0, fmt.Errorf("%w: frame checksum", ErrCorrupt)
	}
	if count < len(payload) {
		return 0, 0, nil, 0, io.ErrUnexpectedEOF
	}
	return version, kind, body, len(header) + len(payload), nil
}

// decodeFrameBytes validates a complete frame already read into buf without
// allocating an intermediate payload buffer. The returned body aliases buf.
func decodeFrameBytes(buf []byte) (byte, frameKind, []byte, error) {
	if len(buf) < frameHeader+4 {
		return 0, 0, nil, io.ErrUnexpectedEOF
	}
	version := buf[4]
	kind := frameKind(buf[5])
	if !validMagicPrefix(buf[:4]) {
		return 0, 0, nil, fmt.Errorf("%w: frame magic", ErrCorrupt)
	}
	if err := validateHeaderFields(version, kind, [2]byte{buf[6], buf[7]}, 8); err != nil {
		return 0, 0, nil, err
	}
	size := binary.LittleEndian.Uint32(buf[8:12])
	if size > maxFrameBody || size < minimumBody(kind) {
		return 0, 0, nil, fmt.Errorf("%w: frame length %d", ErrCorrupt, size)
	}
	if binary.LittleEndian.Uint32(buf[12:16]) != frameCRC(buf[:12]) {
		return 0, 0, nil, fmt.Errorf("%w: frame header checksum", ErrCorrupt)
	}
	if len(buf) != frameHeader+int(size)+4 {
		return 0, 0, nil, fmt.Errorf("%w: frame size mismatch", ErrCorrupt)
	}
	if binary.LittleEndian.Uint32(buf[len(buf)-4:]) != frameCRC(buf[:len(buf)-4]) {
		return 0, 0, nil, fmt.Errorf("%w: frame checksum", ErrCorrupt)
	}
	return version, kind, buf[frameHeader : frameHeader+int(size)], nil
}

// validMagicPrefix reports whether b is a prefix of the WAL magic.
func validMagicPrefix(b []byte) bool {
	return len(b) <= len(walMagic) && bytes.Equal(b, walMagic[:len(b)])
}

// validateHeaderFields checks the available header bytes (avail) for a valid
// version, frame kind, and reserved flag bytes. Both decoders share it so the
// header rules cannot drift.
func validateHeaderFields(version byte, kind frameKind, flags [2]byte, avail int) error {
	switch {
	case avail >= 5 && version != walVersion && version != walVersionLegacy:
		return fmt.Errorf("%w: frame version %d", ErrCorrupt, version)
	case avail >= 6 && (kind < frameConfig || kind > frameCkpt ||
		(version == walVersionLegacy && kind > frameFinish)):
		return fmt.Errorf("%w: frame type %d", ErrCorrupt, kind)
	case (avail >= 7 && flags[0] != 0) || (avail >= 8 && flags[1] != 0):
		return fmt.Errorf("%w: frame flags", ErrCorrupt)
	}
	return nil
}

func minimumBody(kind frameKind) uint32 {
	switch kind {
	case frameConfig:
		return 5 // Two uint16 limits and a nonempty executor identity.
	case frameEpoch:
		return 8
	default:
		// entry: epoch u64 (8) + ID len u8 (1) + ID >=1 + generation u64 (8) + offset u64 (8)
		return 8 + 1 + 1 + 8 + 8
	}
}

type entry struct {
	kind  frameKind
	epoch uint64
	key   Key
	data  []byte
}

func (e entry) encode() []byte {
	body := binary.LittleEndian.AppendUint64(nil, e.epoch)
	if e.kind == frameEpoch {
		return body
	}
	body = append(body, byte(len(e.key.ID)))
	body = append(body, e.key.ID...)
	body = binary.LittleEndian.AppendUint64(body, e.key.Generation)
	body = binary.LittleEndian.AppendUint64(body, e.key.Offset)
	return append(body, e.data...)
}

// decodeEntry validates wire shape and field bounds only; state-machine rules
// are enforced by Store.apply. The returned e.data aliases body.
func decodeEntry(kind frameKind, body []byte) (entry, error) {
	if len(body) < int(minimumBody(kind)) {
		return entry{}, fmt.Errorf("%w: short entry", ErrCorrupt)
	}
	e := entry{kind: kind, epoch: binary.LittleEndian.Uint64(body)}
	if kind == frameEpoch {
		if len(body) != 8 {
			return entry{}, fmt.Errorf("%w: epoch body length", ErrCorrupt)
		}
		return e, nil
	}
	idEnd := 9 + int(body[8])
	if len(body) < idEnd+16 || idEnd > 9+maxID {
		return entry{}, fmt.Errorf("%w: ID length", ErrCorrupt)
	}
	e.key = Key{
		ID:         string(body[9:idEnd]),
		Generation: binary.LittleEndian.Uint64(body[idEnd:]),
		Offset:     binary.LittleEndian.Uint64(body[idEnd+8:]),
	}
	e.data = body[idEnd+16:]
	if !ValidID(e.key.ID) || e.key.Generation == 0 || len(e.data) > maxBlob ||
		(kind != frameReserve && kind != frameCommit && kind != frameCkpt && len(e.data) != 0) {
		return entry{}, fmt.Errorf("%w: invalid entry", ErrCorrupt)
	}
	return e, nil
}
