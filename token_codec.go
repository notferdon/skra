package skra

// Wire codec for token-chunk payloads: the bytes TokenChunkExecutor puts
// in RESERVE inputs and COMMIT outputs.

import (
	"crypto/sha256"
	"encoding/binary"
	"fmt"
)

// Token-chunk payload record tags carried inside existing frameReserve and
// frameCommit data bodies. The payload layout is the same in frame versions
// 1 and 2; only the frame header and the allowed kinds differ:
//
//	Input (frameReserve):
//	  tokenOpFeed (0x01): [0x01][count u32 LE][tokens count*i32 LE]
//	  tokenOpStep (0x02): [0x02][maxTokens u32 LE]
//
//	Output (frameCommit):
//	  For tokenOpFeed: empty (0 bytes) — advances offset without publishing (PROGRESS).
//	  For tokenOpStep: TokensRecord:
//	    [0x02][flags u8][startPos i32 LE][count u32 LE][tokens count*i32 LE][prefixHash 32B]
const (
	tokenOpFeed byte = 0x01
	tokenOpStep byte = 0x02

	tokensRecKind    byte = 0x02
	tokensFlagEOG    byte = 0x01
	tokensRecFixed        = 1 + 1 + 4 + 4 + 32 // kind + flags + startPos + count + prefixHash
	maxFeedPayload        = (maxBlob - 5) / 4
	maxTokensPerStep      = (maxBlob - tokensRecFixed) / 4
)

// TokensRecord is the committed TOKENS payload written into frameCommit data
// and returned to offset readers via Store.Read.
type TokensRecord struct {
	StartPos   Pos
	EOG        bool
	Tokens     []Token
	PrefixHash [32]byte
}

// EncodeTokenFeed encodes a prompt/prefill token chunk for Store.Reserve.
func EncodeTokenFeed(tokens []Token) ([]byte, error) {
	if len(tokens) == 0 || len(tokens) > maxFeedPayload {
		return nil, fmt.Errorf("%w: token feed count %d", ErrInvalid, len(tokens))
	}
	buf := make([]byte, 5+len(tokens)*4)
	buf[0] = tokenOpFeed
	binary.LittleEndian.PutUint32(buf[1:5], uint32(len(tokens)))
	off := 5
	for _, tok := range tokens {
		if tok < 0 {
			return nil, fmt.Errorf("%w: negative token %d", ErrInvalid, tok)
		}
		binary.LittleEndian.PutUint32(buf[off:off+4], uint32(tok))
		off += 4
	}
	return buf, nil
}

// DecodeTokenFeed decodes a tokenOpFeed payload from frameReserve data.
func DecodeTokenFeed(data []byte) ([]Token, error) {
	if len(data) < 9 || data[0] != tokenOpFeed {
		return nil, fmt.Errorf("%w: token feed header", ErrInvalid)
	}
	count := binary.LittleEndian.Uint32(data[1:5])
	if count == 0 || int(count) > maxFeedPayload || len(data) != 5+int(count)*4 {
		return nil, fmt.Errorf("%w: token feed length", ErrInvalid)
	}
	tokens := make([]Token, count)
	off := 5
	for i := range tokens {
		tok := Token(binary.LittleEndian.Uint32(data[off : off+4]))
		if tok < 0 {
			return nil, fmt.Errorf("%w: negative token %d", ErrInvalid, tok)
		}
		tokens[i] = tok
		off += 4
	}
	return tokens, nil
}

// EncodeTokenStep encodes a decode-chunk request (up to maxTokens provisional
// tokens, stopping early on EOG) for Store.Reserve.
func EncodeTokenStep(maxTokens uint32) ([]byte, error) {
	if maxTokens == 0 || int(maxTokens) > maxTokensPerStep {
		return nil, fmt.Errorf("%w: step maxTokens %d", ErrInvalid, maxTokens)
	}
	buf := make([]byte, 5)
	buf[0] = tokenOpStep
	binary.LittleEndian.PutUint32(buf[1:5], maxTokens)
	return buf, nil
}

// DecodeTokenStep decodes a tokenOpStep payload from frameReserve data.
func DecodeTokenStep(data []byte) (uint32, error) {
	if len(data) != 5 || data[0] != tokenOpStep {
		return 0, fmt.Errorf("%w: token step format", ErrInvalid)
	}
	maxTokens := binary.LittleEndian.Uint32(data[1:5])
	if maxTokens == 0 || int(maxTokens) > maxTokensPerStep {
		return 0, fmt.Errorf("%w: step maxTokens %d", ErrInvalid, maxTokens)
	}
	return maxTokens, nil
}

// EncodeTokensRecord encodes a committed TOKENS record for frameCommit data.
func EncodeTokensRecord(rec TokensRecord) ([]byte, error) {
	if rec.StartPos < 0 || len(rec.Tokens) == 0 || len(rec.Tokens) > maxTokensPerStep {
		return nil, fmt.Errorf("%w: tokens record bounds", ErrInvalid)
	}
	buf := make([]byte, tokensRecFixed+len(rec.Tokens)*4)
	buf[0] = tokensRecKind
	if rec.EOG {
		buf[1] = tokensFlagEOG
	}
	binary.LittleEndian.PutUint32(buf[2:6], uint32(rec.StartPos))
	binary.LittleEndian.PutUint32(buf[6:10], uint32(len(rec.Tokens)))
	off := 10
	for _, tok := range rec.Tokens {
		if tok < 0 {
			return nil, fmt.Errorf("%w: negative output token %d", ErrInvalid, tok)
		}
		binary.LittleEndian.PutUint32(buf[off:off+4], uint32(tok))
		off += 4
	}
	copy(buf[off:off+32], rec.PrefixHash[:])
	return buf, nil
}

// DecodeTokensRecord decodes a committed TOKENS record returned by Store.Read.
func DecodeTokensRecord(data []byte) (TokensRecord, error) {
	if len(data) < tokensRecFixed+4 || data[0] != tokensRecKind {
		return TokensRecord{}, fmt.Errorf("%w: tokens record header", ErrInvalid)
	}
	if data[1]&^tokensFlagEOG != 0 {
		return TokensRecord{}, fmt.Errorf("%w: tokens record flags", ErrInvalid)
	}
	startPos := Pos(binary.LittleEndian.Uint32(data[2:6]))
	count := binary.LittleEndian.Uint32(data[6:10])
	if startPos < 0 || count == 0 || int(count) > maxTokensPerStep || len(data) != tokensRecFixed+int(count)*4 {
		return TokensRecord{}, fmt.Errorf("%w: tokens record length", ErrInvalid)
	}
	tokens := make([]Token, count)
	off := 10
	for i := range tokens {
		tok := Token(binary.LittleEndian.Uint32(data[off : off+4]))
		if tok < 0 {
			return TokensRecord{}, fmt.Errorf("%w: negative output token %d", ErrInvalid, tok)
		}
		tokens[i] = tok
		off += 4
	}
	var rec TokensRecord
	rec.StartPos = startPos
	rec.EOG = data[1]&tokensFlagEOG != 0
	rec.Tokens = tokens
	copy(rec.PrefixHash[:], data[off:off+32])
	return rec, nil
}

// PrefixHash computes the canonical SHA-256 over every token in tokens,
// hashing each as a little-endian u32 (the same wire form as the token
// table). The result is the PrefixHash field of a TOKENS record and the
// binding of a checkpoint to the log prefix it was taken at.
func PrefixHash(tokens []Token) [32]byte {
	h := sha256.New()
	var buf [4]byte
	for _, tok := range tokens {
		binary.LittleEndian.PutUint32(buf[:], uint32(tok))
		h.Write(buf[:])
	}
	var out [32]byte
	copy(out[:], h.Sum(nil))
	return out
}
