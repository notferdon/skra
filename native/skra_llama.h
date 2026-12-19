#ifndef SKRA_LLAMA_H
#define SKRA_LLAMA_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Thin C shim over public llama.h for Skra's native TokenExecutor.
//
// Threading and lifetime:
//   - Callers MUST serialize all calls on a skra_ctx except skra_ctx_set_abort,
//     which writes an atomic flag concurrently to interrupt an in-flight batch.
//   - skra_ctx_set_abort MUST NOT be called concurrently with skra_ctx_close:
//     close frees the handle, so an abort racing it is a use-after-free.
//     (The Go wrapper in executor_llama.go enforces this with an internal
//     RWMutex: no external caller should call skra_ctx_close while another
//     goroutine may abort.)
//   - Callers MUST free handles with skra_ctx_close / skra_vocab_close.
//   - On failure, skra_seq_state_load clears the target sequence so stale KV
//     cells cannot leak into a fallback replay. A blob is accepted only if
//     llama.cpp consumes exactly len bytes; trailing bytes are a failure.

enum skra_status {
    SKRA_OK              =  0,
    SKRA_ERR_INVALID     = -1,
    SKRA_ERR_NO_KV_SLOT  = -2,
    SKRA_ERR_ABORTED     = -3,
    SKRA_ERR_FATAL       = -4,
    SKRA_ERR_PARTIAL_RM  = -5,
    SKRA_ERR_UNSUPPORTED = -6,
    SKRA_ERR_STATE       = -7,
    SKRA_ERR_ALLOC       = -8,
};

typedef struct skra_ctx skra_ctx;
typedef struct skra_vocab skra_vocab;

typedef struct skra_ctx_opts {
    uint32_t n_ctx;
    uint32_t n_batch;
    uint32_t n_ubatch;
    uint32_t n_seq_max;
    int32_t  n_threads;
    int32_t  n_threads_batch;
    int32_t  kv_unified;       // 0 = per-sequence split, non-zero = unified KV pool
    int32_t  probe_partial_rm; // non-zero = empirically probe partial llama_memory_seq_rm at open
    int32_t  quiet_progress;   // non-zero = suppress model-load progress dots on stderr
} skra_ctx_opts;

typedef struct skra_caps {
    uint32_t n_ctx;
    uint32_t n_ctx_seq;
    uint32_t n_batch;
    uint32_t n_ubatch;
    uint32_t n_seq_max;
    int32_t  n_vocab;
    int32_t  supports_partial_rollback;
    int32_t  can_shift;
} skra_caps;

typedef struct skra_feed_token {
    int32_t seq_id;
    int32_t pos;
    int32_t token;
} skra_feed_token;

typedef struct skra_step_in {
    int32_t seq_id;
    int32_t pos;
    int32_t token;
} skra_step_in;

typedef struct skra_step_out {
    int32_t token;
    int32_t is_eog;
} skra_step_out;

void         skra_llama_backend_init(int quiet);
const char * skra_llama_version(void);

int  skra_ctx_open(const char * model_path, const skra_ctx_opts * opts, skra_ctx ** out, skra_caps * caps_out);
void skra_ctx_close(skra_ctx * c);
void skra_ctx_set_abort(skra_ctx * c, int flag);

int skra_seq_clear(skra_ctx * c, int32_t seq_id);
int skra_seq_pos(skra_ctx * c, int32_t seq_id, int32_t * pos_min_out, int32_t * pos_max_out);
int skra_seq_rollback(skra_ctx * c, int32_t seq_id, int32_t cursor);

int skra_feed_batch(skra_ctx * c, const skra_feed_token * items, int32_t n_items);
int skra_step_batch(skra_ctx * c, const skra_step_in * inputs, int32_t n_inputs, skra_step_out * outputs);

int skra_seq_state_size(skra_ctx * c, int32_t seq_id, size_t * size_out);
int skra_seq_state_save(skra_ctx * c, int32_t seq_id, uint8_t * dst, size_t cap, size_t * written_out);
int skra_seq_state_load(skra_ctx * c, int32_t seq_id, const uint8_t * src, size_t len, int32_t expected_cursor);

int32_t skra_tokenize(
    skra_ctx * c,
    const char * text,
    int32_t text_len,
    int32_t * tokens_out,
    int32_t max_tokens,
    int add_special,
    int parse_special);

int32_t skra_detokenize(
    skra_ctx * c,
    const int32_t * tokens,
    int32_t n_tokens,
    char * buf_out,
    int32_t buf_len);

int     skra_vocab_open(const char * model_path, int quiet_progress, skra_vocab ** out);
void    skra_vocab_close(skra_vocab * v);
int32_t skra_vocab_detokenize(
    skra_vocab * v,
    const int32_t * tokens,
    int32_t n_tokens,
    char * buf_out,
    int32_t buf_len);

#ifdef __cplusplus
}
#endif

#endif // SKRA_LLAMA_H
