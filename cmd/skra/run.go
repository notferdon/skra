package main

import (
	"bufio"
	"bytes"
	"encoding/csv"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"strconv"
	"strings"

	"github.com/notferdon/skra"
)

const (
	maxInputLine       = 64 << 10
	defaultMaxRequests = 64
	defaultMaxPending  = 1
)

func runCommand(args []string, stdin io.Reader, stdout, stderr io.Writer) (err error) {
	flags := commandFlags("run")
	var path, windowSpec, id, inputPath string
	var maxRequests, maxPending uint
	var generation uint64
	var csvInput, resume, acceptMissingMark bool
	flags.StringVar(&path, "wal", "", "WAL path")
	flags.StringVar(&windowSpec, "window", "", "window events,keys")
	flags.StringVar(&id, "id", "", "request ID")
	flags.StringVar(&inputPath, "input", "-", "input file, or - for stdin")
	flags.UintVar(&maxRequests, "max-requests", defaultMaxRequests, "maximum distinct request IDs")
	flags.UintVar(&maxPending, "max-pending", defaultMaxPending, "maximum pending reservations")
	flags.Uint64Var(&generation, "generation", 0, "generation, or 0 to select automatically")
	flags.BoolVar(&csvInput, "csv", false, "read CSV")
	flags.BoolVar(&resume, "resume", false, "resume the most recent generation")
	flags.BoolVar(&acceptMissingMark, "accept-missing-mark", false,
		"open a non-empty WAL whose <wal>.mark is missing (legacy v1, lost or deleted mark) and re-mark it as it is now")
	if err := parseFlags(flags, args); err != nil {
		return err
	}
	if err := requireFlag("wal", path); err != nil {
		return err
	}
	if err := requireFlag("id", id); err != nil {
		return err
	}
	if !skra.ValidID(id) {
		return usageError("--id must contain 1–64 ASCII letters, digits, dots, underscores or hyphens")
	}
	window, err := parseWindow(windowSpec)
	if err != nil {
		return usageError("invalid --window: %v", err)
	}
	if maxPending == 0 || maxRequests > 64 || maxPending > maxRequests {
		return usageError("capacity must satisfy 1 <= max-pending <= max-requests <= 64")
	}

	input := stdin
	if inputPath != "-" {
		file, openErr := os.Open(inputPath)
		if openErr != nil {
			return &exitError{code: exitInput, err: fmt.Errorf("open input: %w", openErr)}
		}
		// Defers run LIFO: store.Close is registered later and runs before
		// this input file Close, so a store error is reported ahead of an
		// input-handle error.
		defer func() {
			if closeErr := file.Close(); closeErr != nil {
				err = errors.Join(err, &exitError{code: exitInput, err: closeErr})
			}
		}()
		input = file
	}
	config := skra.Config{MaxRequests: uint16(maxRequests), MaxPending: uint16(maxPending)}
	store, err := skra.OpenWithOptions(path, config, window, skra.Options{
		AcceptMissingMark: acceptMissingMark,
		OnMissingMark: func(m skra.MissingMark) {
			fmt.Fprintf(stderr, "warning: %s.mark was missing (format v%d, %d bytes); continuing by explicit --accept-missing-mark: a fresh mark now vouches for the log as it is, with no proof that nothing was lost before now\n",
				m.Path, m.Version, m.Bytes)
		},
	})
	if errors.Is(err, skra.ErrMissingMark) {
		return fmt.Errorf("%w. Compare with an independent record (consumer offset, backup), then rerun with --accept-missing-mark to re-mark it as it is now", err)
	}
	if err != nil {
		return err
	}
	closed := false
	defer func() {
		if !closed {
			err = errors.Join(err, store.Close())
		}
	}()

	before, err := skra.VerifyWAL(path)
	if err != nil {
		return err
	}
	progress, err := selectGeneration(store, id, generation, resume)
	if err != nil {
		return err
	}
	accepted, err := feedEvents(store, id, progress, input, csvInput)
	if err != nil {
		return err
	}
	after, err := skra.VerifyWAL(path)
	if err != nil {
		return err
	}
	if after.CommittedRecords < before.CommittedRecords {
		return errors.New("publication count decreased during run")
	}
	epoch := store.Epoch()
	// Close before reporting success so a failed Close is never printed next
	// to a success summary (the final mark refresh happens in Close).
	closed = true
	if err := store.Close(); err != nil {
		return err
	}
	_, err = fmt.Fprintf(stdout, "events_accepted=%d outputs_committed=%d epoch=%d\n",
		accepted, after.CommittedRecords-before.CommittedRecords, epoch)
	return err
}

func selectGeneration(store *skra.Store, id string, generation uint64, resume bool) (skra.Progress, error) {
	progress, err := store.Progress(id)
	if err != nil && !errors.Is(err, skra.ErrSequence) {
		return skra.Progress{}, err
	}
	if resume {
		// --resume only continues (or re-checks) the latest generation that
		// already exists in the WAL. It never begins a generation: a higher
		// --generation has nothing durable to resume and must be started by
		// a plain run, so a typo cannot silently open a new generation.
		if err != nil {
			return skra.Progress{}, fmt.Errorf("no generation of %q exists to resume; start it with a plain run (without --resume): %w", id, skra.ErrSequence)
		}
		if generation != 0 && generation != progress.Generation {
			state := "finished"
			if progress.Active {
				state = "active"
			}
			hint := ""
			if !progress.Active && generation == progress.Generation+1 {
				hint = fmt.Sprintf("; start generation %d with a plain run (without --resume)", generation)
			}
			return skra.Progress{}, fmt.Errorf("no matching generation to resume for %q: requested %d, latest is %d (%s)%s: %w",
				id, generation, progress.Generation, state, hint, skra.ErrSequence)
		}
		return progress, nil
	}
	if err != nil {
		// Untracked ID (never begun, or released by a library caller): the
		// store requires the first generation above its release floor.
		progress = skra.Progress{Generation: store.GenerationFloor()}
	}
	if progress.Active {
		return skra.Progress{}, fmt.Errorf("generation %d for %q is active (use --resume): %w", progress.Generation, id, skra.ErrSequence)
	}
	if progress.Generation == math.MaxUint64 {
		return skra.Progress{}, fmt.Errorf("generation exhausted for %q: %w", id, skra.ErrSequence)
	}
	next := progress.Generation + 1
	if generation == 0 {
		generation = next
	}
	if generation != next {
		return skra.Progress{}, fmt.Errorf("generation %d required for %q: %w", next, id, skra.ErrSequence)
	}
	if err := store.Begin(store.Epoch(), id, generation); err != nil {
		return skra.Progress{}, err
	}
	return skra.Progress{Generation: generation, Active: true}, nil
}

func feedEvents(store *skra.Store, id string, progress skra.Progress, input io.Reader, csvInput bool) (uint64, error) {
	scanner := bufio.NewScanner(input)
	scanner.Buffer(make([]byte, 4096), maxInputLine)
	var line, offset uint64
	for scanner.Scan() {
		line++
		raw := scanner.Bytes()
		if csvInput && line == 1 && bytes.Equal(raw, []byte("key,value")) {
			continue
		}
		event, err := encodeLine(raw, csvInput)
		if err != nil {
			return 0, inputError(line, err)
		}
		if offset >= progress.NextOffset {
			if !progress.Active {
				return 0, inputError(line, errors.New("input exceeds the finished generation"))
			}
			if err := applyEvent(store, id, progress, offset, line, event); err != nil {
				return 0, err
			}
		}
		offset++
	}
	nextLine := line + 1
	if err := scanner.Err(); err != nil {
		return 0, inputError(nextLine, err)
	}
	if offset < progress.NextOffset || (progress.Pending && offset == progress.NextOffset) {
		return 0, inputError(nextLine, errors.New("input ended before all durable events were supplied"))
	}
	if progress.Active {
		key := skra.Key{ID: id, Generation: progress.Generation, Offset: offset}
		if err := store.Finish(store.Epoch(), key); err != nil {
			return 0, err
		}
	}
	return offset - progress.NextOffset, nil
}

// applyEvent reserves and steps one new event. A mismatch with a durable
// reservation is an input error (exit 3); anything else is a store error
// with the input line for context.
func applyEvent(store *skra.Store, id string, progress skra.Progress, offset, line uint64, event []byte) error {
	key := skra.Key{ID: id, Generation: progress.Generation, Offset: offset}
	if err := store.Reserve(store.Epoch(), key, event); err != nil {
		if progress.Pending && offset == progress.NextOffset && errors.Is(err, skra.ErrSequence) {
			return inputError(line, errors.New("event differs from the durable reservation"))
		}
		return fmt.Errorf("line %d: reserve: %w", line, err)
	}
	if err := store.Step(store.Epoch(), key); err != nil {
		return fmt.Errorf("line %d: step: %w", line, err)
	}
	return nil
}

func inputError(line uint64, err error) error {
	return &exitError{code: exitInput, err: fmt.Errorf("line %d: %w", line, err)}
}

func parseWindow(spec string) (skra.Window, error) {
	first, second, ok := strings.Cut(spec, ",")
	if !ok {
		return skra.Window{}, errors.New("expected EVENTS,KEYS")
	}
	events, err := strconv.ParseUint(first, 10, 32)
	if err != nil {
		return skra.Window{}, err
	}
	keys, err := strconv.ParseUint(second, 10, 16)
	if err != nil {
		return skra.Window{}, err
	}
	return skra.NewWindow(uint32(events), uint16(keys))
}

func encodeLine(line []byte, csvInput bool) ([]byte, error) {
	if csvInput {
		reader := csv.NewReader(bytes.NewReader(line))
		reader.FieldsPerRecord = 2
		fields, err := reader.Read()
		if err != nil {
			return nil, err
		}
		value, err := strconv.ParseInt(fields[1], 10, 64)
		if err != nil {
			return nil, err
		}
		return skra.EncodeEvent(fields[0], value)
	}

	decoder := json.NewDecoder(bytes.NewReader(line))
	token, err := decoder.Token()
	if err != nil {
		return nil, err
	}
	if token != json.Delim('{') {
		return nil, errors.New("expected a JSON object")
	}
	var key *string
	var value *int64
	seen := make(map[string]bool, 2)
	for decoder.More() {
		field, err := decoder.Token()
		if err != nil {
			return nil, err
		}
		name, ok := field.(string)
		if !ok {
			return nil, fmt.Errorf("field name is %v, want string", field)
		}
		if seen[name] {
			// Keep the legacy prefix so existing CLI error contracts stay
			// compatible while making the duplicate case explicit.
			return nil, fmt.Errorf("invalid or duplicate field %q: duplicate field name", name)
		}
		seen[name] = true
		switch name {
		case "key":
			err = decoder.Decode(&key)
		case "value":
			err = decoder.Decode(&value)
		default:
			return nil, fmt.Errorf("unknown field %q", name)
		}
		if err != nil {
			return nil, err
		}
	}
	token, err = decoder.Token()
	if err != nil {
		return nil, err
	}
	if token != json.Delim('}') || key == nil || value == nil {
		return nil, errors.New("expected a string key and an integer value")
	}
	if _, err := decoder.Token(); err != io.EOF {
		return nil, errors.New("unexpected data after event")
	}
	return skra.EncodeEvent(*key, *value)
}
