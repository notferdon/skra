package skra

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"sort"
)

// Window event wire format (canonical, produced by EncodeEvent):
//
//	[1 byte]   key length (1..maxID)
//	[n bytes]  key, ASCII ValidID
//	[8 bytes]  value, int64 little-endian (two's complement, so negative
//	           values round-trip through uint64 cast)
//
// State wire format is JSON-encoded windowState; the on-disk WAL stores
// both as opaque blobs, so this file owns both formats.
const (
	windowEventLimit = 1024
	windowKeyLimit   = 64
	eventValueLimit  = 1_000_000_000_000
)

// Window aggregates consecutive groups of events independently per request
// generation. A complete window emits sorted key counts and sums as JSON.
type Window struct {
	events uint32
	keys   uint16
}

type windowTotal struct {
	Key   string `json:"key"`
	Count uint32 `json:"count"`
	Sum   int64  `json:"sum"`
}

type windowState struct {
	Events uint32        `json:"events"`
	Totals []windowTotal `json:"totals"`
}

// NewWindow returns a Window over consecutive groups of events events and at
// most keys distinct keys. The zero Window is invalid.
func NewWindow(events uint32, keys uint16) (Window, error) {
	window := Window{events: events, keys: keys}
	if !window.valid() {
		return Window{}, fmt.Errorf("%w: window must allow 1..%d events and 1..%d keys", ErrInvalid, windowEventLimit, windowKeyLimit)
	}
	return window, nil
}

func (w Window) valid() bool {
	return w.events > 0 && w.events <= windowEventLimit && w.keys > 0 && w.keys <= windowKeyLimit
}

// Identity returns the canonical "count-window/v1/<events>/<keys>" executor
// identity, or "" for an invalid zero Window.
func (w Window) Identity() string {
	if !w.valid() {
		return ""
	}
	return fmt.Sprintf("count-window/v1/%d/%d", w.events, w.keys)
}

// EncodeEvent produces a canonical Window input from a key and signed value.
func EncodeEvent(key string, value int64) ([]byte, error) {
	if !ValidID(key) || value < -eventValueLimit || value > eventValueLimit {
		return nil, fmt.Errorf("%w: event key or value", ErrInvalid)
	}
	data := make([]byte, 1, 1+len(key)+8)
	data[0] = byte(len(key))
	data = append(data, key...)
	return binary.LittleEndian.AppendUint64(data, uint64(value)), nil
}

// Apply folds one encoded event into state and returns the next state plus a
// completed window's output, if any. It does not retain state or input.
func (w Window) Apply(state, input []byte) ([]byte, []byte, error) {
	if !w.valid() || len(input) < 10 || int(input[0])+9 != len(input) || len(input) > maxID+9 {
		return nil, nil, fmt.Errorf("%w: window configuration or event format", ErrInvalid)
	}
	key := string(input[1 : len(input)-8])
	value := int64(binary.LittleEndian.Uint64(input[len(input)-8:]))
	if !ValidID(key) || value < -eventValueLimit || value > eventValueLimit {
		return nil, nil, fmt.Errorf("%w: event key or value", ErrInvalid)
	}
	current, err := w.decodeState(state)
	if err != nil {
		return nil, nil, err
	}
	index := sort.Search(len(current.Totals), func(index int) bool {
		return current.Totals[index].Key >= key
	})
	if index == len(current.Totals) || current.Totals[index].Key != key {
		if len(current.Totals) == int(w.keys) {
			return nil, nil, fmt.Errorf("%w: window key limit %d", ErrCapacity, w.keys)
		}
		current.Totals = append(current.Totals, windowTotal{})
		copy(current.Totals[index+1:], current.Totals[index:])
		current.Totals[index] = windowTotal{Key: key}
	}
	current.Totals[index].Count++
	current.Totals[index].Sum += value
	current.Events++
	data, err := json.Marshal(current)
	if err != nil {
		return nil, nil, err
	}
	if current.Events == w.events {
		return nil, data, nil
	}
	return data, nil, nil
}

func (w Window) decodeState(state []byte) (windowState, error) {
	var current windowState
	if len(state) == 0 {
		return current, nil
	}
	if len(state) > maxBlob || json.Unmarshal(state, &current) != nil ||
		current.Events == 0 || current.Events >= w.events || len(current.Totals) > int(w.keys) {
		return windowState{}, fmt.Errorf("%w: window state", ErrInvalid)
	}
	var count uint32
	var previous string
	for _, total := range current.Totals {
		if !ValidID(total.Key) || total.Key <= previous || total.Count == 0 ||
			total.Count > current.Events-count {
			return windowState{}, fmt.Errorf("%w: window totals", ErrInvalid)
		}
		// Sum must lie within [-Count*eventValueLimit, +Count*eventValueLimit].
		// This rejects sums that would overflow when the state was assembled
		// from corrupted bytes.
		bound := int64(total.Count) * eventValueLimit
		if total.Sum < -bound || total.Sum > bound {
			return windowState{}, fmt.Errorf("%w: window totals", ErrInvalid)
		}
		previous = total.Key
		count += total.Count
	}
	if count != current.Events {
		return windowState{}, fmt.Errorf("%w: window event count", ErrInvalid)
	}
	return current, nil
}

var _ Executor = Window{}

// NewSession creates isolated per-handle slot state over Window.Apply. Window
// itself is an immutable value and is safe to reuse across opens.
func (w Window) NewSession(maxSlots uint16) (Session, error) {
	if !w.valid() {
		return nil, fmt.Errorf("%w: invalid window configuration", ErrConfig)
	}
	return &windowSession{
		w:     w,
		slots: make(map[SlotID]*windowSlotState, maxSlots),
	}, nil
}

type windowSlotState struct {
	state     []byte
	prevState []byte
	hasPrev   bool
}

type windowSession struct {
	w       Window
	slots   map[SlotID]*windowSlotState
	inTx    bool
	txSlots map[SlotID][]byte
}

var _ TransactionalSession = (*windowSession)(nil)

func (s *windowSession) BeginTx() {
	s.inTx = true
	s.txSlots = make(map[SlotID][]byte, len(s.slots))
	for id, st := range s.slots {
		s.txSlots[id] = st.state
	}
}

func (s *windowSession) CommitTx() {
	s.inTx = false
	s.txSlots = nil
	for _, st := range s.slots {
		st.prevState = nil
		st.hasPrev = false
	}
}

func (s *windowSession) RollbackTx() error {
	if !s.inTx {
		return nil
	}
	// Rebuild s.slots from txSlots: any slot opened during the transaction
	// (via OpenSlot) is dropped, and existing slots revert to their BeginTx
	// state. Allocating a fresh map is simpler than deleting-in-place and
	// avoids the "map iterated while modified" subtlety.
	restored := make(map[SlotID]*windowSlotState, len(s.txSlots))
	for id, state := range s.txSlots {
		restored[id] = &windowSlotState{state: state}
	}
	s.slots = restored
	s.inTx = false
	s.txSlots = nil
	return nil
}

// OpenSlot starts slot from empty state. It does not check whether slot is
// already bound and overwrites it (see the Session.OpenSlot precondition).
func (s *windowSession) OpenSlot(slot SlotID) error {
	s.slots[slot] = &windowSlotState{}
	return nil
}

func (s *windowSession) eval(state, input []byte) ([]byte, []byte, error) {
	if len(input) == 0 {
		input = nil
	}
	next, output, err := s.w.Apply(bytes.Clone(state), bytes.Clone(input))
	if err != nil {
		return nil, nil, err
	}
	if len(next) > maxBlob || len(output) > maxBlob {
		return nil, nil, fmt.Errorf("%w: executor state or result exceeds %d bytes", ErrInvalid, maxBlob)
	}
	return bytes.Clone(next), bytes.Clone(output), nil
}

func (s *windowSession) Validate(slot SlotID, input []byte) error {
	st, ok := s.slots[slot]
	if !ok {
		return fmt.Errorf("%w: slot %d", ErrNotOpen, slot)
	}
	_, _, err := s.eval(st.state, input)
	return err
}

func (s *windowSession) Execute(slot SlotID, input []byte) ([]byte, error) {
	st, ok := s.slots[slot]
	if !ok {
		return nil, fmt.Errorf("%w: slot %d", ErrNotOpen, slot)
	}
	next, output, err := s.eval(st.state, input)
	if err != nil {
		return nil, err
	}
	st.prevState = st.state
	st.hasPrev = true
	st.state = next
	return output, nil
}

func (s *windowSession) Replay(slot SlotID, input, committedOutput []byte) error {
	st, ok := s.slots[slot]
	if !ok {
		return fmt.Errorf("%w: slot %d", ErrNotOpen, slot)
	}
	next, output, err := s.eval(st.state, input)
	if err != nil {
		return err
	}
	if !bytes.Equal(committedOutput, output) {
		return errors.New("committed output differs from replay")
	}
	st.state = next
	st.prevState = nil
	st.hasPrev = false
	return nil
}

func (s *windowSession) RollbackSlot(slot SlotID) error {
	st, ok := s.slots[slot]
	if !ok || !st.hasPrev {
		return nil
	}
	st.state = st.prevState
	st.prevState = nil
	st.hasPrev = false
	return nil
}

func (s *windowSession) CloseSlot(slot SlotID) error {
	delete(s.slots, slot)
	return nil
}

func (s *windowSession) Shutdown() error {
	s.slots = nil
	return nil
}
