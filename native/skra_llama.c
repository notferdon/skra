#include "skra_llama.h"
#include "llama.h"

// The Go side hands token arrays to llama.cpp as int32_t buffers (Token is
// int32); this must hold at compile time for every llama.h this shim builds with.
_Static_assert(sizeof(llama_token) == sizeof(int32_t), "llama_token must be 4 bytes: Go passes []Token as int32_t*");

#include <math.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>

struct skra_ctx {
    struct llama_model     * model;
    struct llama_context   * ctx;
    const struct llama_vocab * vocab;
    struct llama_batch_ext * batch;
    int32_t                  n_vocab;
    uint32_t                 n_batch;
    uint32_t                 n_seq_max;
    atomic_int               abort_flag;
};

static void skra_log_errors_only(enum ggml_log_level level, const char * text, void * user_data) {
    (void)user_data;
    if (level >= GGML_LOG_LEVEL_ERROR && text != NULL) {
        fputs(text, stderr);
    }
}

static bool skra_quiet_progress(float progress, void * user_data) {
    (void)progress;
    (void)user_data;
    return true;
}

static bool skra_abort_callback(void * data) {
    struct skra_ctx * c = (struct skra_ctx *)data;
    return atomic_load_explicit(&c->abort_flag, memory_order_relaxed) != 0;
}

static int skra_map_process_rc(int32_t rc) {
    if (rc == 0) {
        return SKRA_OK;
    }
    if (rc == 1) {
        return SKRA_ERR_NO_KV_SLOT;
    }
    if (rc == 2) {
        return SKRA_ERR_ABORTED;
    }
    if (rc == -1) {
        return SKRA_ERR_INVALID;
    }
    return SKRA_ERR_FATAL;
}

void skra_llama_backend_init(int quiet) {
    if (quiet) {
        llama_log_set(skra_log_errors_only, NULL);
    }
    llama_backend_init();
}

const char * skra_llama_version(void) {
    const char * v = llama_version();
    return v != NULL ? v : "unknown";
}

// Empirically probe partial KV removal by decoding 2 tokens on seq 0, removing
// [1, -1), checking pos_max == 0, then clearing seq 0. Some llama.cpp memory
// backends reject non-zero start positions; callers fall back to full clear.
//
// Cost: one 2-token decode at open time. SkipPartialProbe in LlamaConfig
// disables the probe; it is only needed for models where partial removal
// support is uncertain (the shim's own backends all support it today).
static bool skra_probe_partial_rm(struct skra_ctx * c) {
    llama_memory_t mem = llama_get_memory(c->ctx);
    if (mem == NULL || c->n_vocab <= 0 || c->n_batch < 2) {
        return false;
    }
    // Some models have no BOS token; fall back to token 0 for the probe.
    // The probe only needs any valid token ID in [0, n_vocab) to exercise
    // KV cell allocation and partial removal; it does not use the token's
    // meaning.
    llama_token tok = llama_vocab_bos(c->vocab);
    if (tok < 0 || tok >= c->n_vocab) {
        tok = 0;
    }

    llama_memory_seq_rm(mem, 0, -1, -1);
    llama_batch_ext_clear(c->batch);

    for (llama_pos p = 0; p < 2; ++p) {
        int32_t idx = llama_batch_ext_add_token(c->batch, 0, tok);
        if (idx < 0) {
            llama_memory_seq_rm(mem, 0, -1, -1);
            return false;
        }
        if (!llama_batch_ext_set_pos(c->batch, idx, &p) ||
            !llama_batch_ext_set_output_logits(c->batch, idx, false)) {
            llama_memory_seq_rm(mem, 0, -1, -1);
            return false;
        }
    }

    int32_t rc = llama_process(c->ctx, LLAMA_PROCESS_TYPE_DECODE, c->batch);
    if (rc != 0) {
        llama_memory_seq_rm(mem, 0, -1, -1);
        return false;
    }

    bool rm_ok = llama_memory_seq_rm(mem, 0, 1, -1);
    llama_pos pmax = llama_memory_seq_pos_max(mem, 0);
    llama_memory_seq_rm(mem, 0, -1, -1);
    return rm_ok && pmax == 0;
}

int skra_ctx_open(const char * model_path, const skra_ctx_opts * opts, skra_ctx ** out, skra_caps * caps_out) {
    if (model_path == NULL || opts == NULL || out == NULL || caps_out == NULL) {
        return SKRA_ERR_INVALID;
    }
    if (opts->n_ctx == 0 || opts->n_seq_max == 0 || opts->n_threads <= 0) {
        return SKRA_ERR_INVALID;
    }
    *out = NULL;

    struct skra_ctx * c = (struct skra_ctx *)calloc(1, sizeof(struct skra_ctx));
    if (c == NULL) {
        return SKRA_ERR_ALLOC;
    }
    atomic_init(&c->abort_flag, 0);

    struct llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 0;
    // vocab_only = false (full weights; contrast skra_vocab_open below).
    mparams.vocab_only   = false;
    if (opts->quiet_progress) {
        mparams.progress_callback = skra_quiet_progress;
    }

    c->model = llama_model_load_from_file(model_path, mparams);
    if (c->model == NULL) {
        free(c);
        return SKRA_ERR_FATAL;
    }

    // Fail closed unless the model satisfies Skra v1 full-attention decoder scope.
    if (!llama_model_has_decoder(c->model) ||
        llama_model_has_encoder(c->model) ||
        llama_model_is_recurrent(c->model) ||
        llama_model_is_hybrid(c->model) ||
        llama_model_is_diffusion(c->model) ||
        llama_model_n_layer_swa(c->model) != 0) {
        llama_model_free(c->model);
        free(c);
        return SKRA_ERR_UNSUPPORTED;
    }

    c->vocab = llama_model_get_vocab(c->model);
    if (c->vocab == NULL) {
        llama_model_free(c->model);
        free(c);
        return SKRA_ERR_FATAL;
    }
    c->n_vocab = llama_vocab_n_tokens(c->vocab);
    if (c->n_vocab <= 0) {
        llama_model_free(c->model);
        free(c);
        return SKRA_ERR_FATAL;
    }

    struct llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx           = opts->n_ctx;
    cparams.n_batch         = opts->n_batch > 0 ? opts->n_batch : opts->n_ctx;
    cparams.n_ubatch        = opts->n_ubatch > 0 ? opts->n_ubatch : cparams.n_batch;
    if (cparams.n_ubatch > cparams.n_batch) {
        cparams.n_ubatch = cparams.n_batch;
    }
    cparams.n_seq_max       = opts->n_seq_max;
    cparams.n_threads       = opts->n_threads;
    cparams.n_threads_batch = opts->n_threads_batch > 0 ? opts->n_threads_batch : opts->n_threads;
    cparams.embeddings      = false;
    cparams.offload_kqv     = false;
    cparams.no_perf         = true;
    cparams.kv_unified      = (opts->kv_unified != 0);
    cparams.abort_callback      = skra_abort_callback;
    cparams.abort_callback_data = c;

    c->ctx = llama_init_from_model(c->model, cparams);
    if (c->ctx == NULL) {
        llama_model_free(c->model);
        free(c);
        return SKRA_ERR_FATAL;
    }

    c->batch = llama_batch_ext_init(c->ctx);
    if (c->batch == NULL) {
        llama_free(c->ctx);
        llama_model_free(c->model);
        free(c);
        return SKRA_ERR_ALLOC;
    }

    c->n_batch   = llama_n_batch(c->ctx);
    c->n_seq_max = llama_n_seq_max(c->ctx);

    llama_memory_t mem = llama_get_memory(c->ctx);
    if (mem == NULL) {
        skra_ctx_close(c);
        return SKRA_ERR_UNSUPPORTED;
    }

    caps_out->n_ctx                     = llama_n_ctx(c->ctx);
    caps_out->n_ctx_seq                 = llama_n_ctx_seq(c->ctx);
    caps_out->n_batch                   = c->n_batch;
    caps_out->n_ubatch                  = llama_n_ubatch(c->ctx);
    caps_out->n_seq_max                 = c->n_seq_max;
    caps_out->n_vocab                   = c->n_vocab;
    caps_out->can_shift                 = llama_memory_can_shift(mem) ? 1 : 0;
    caps_out->supports_partial_rollback = opts->probe_partial_rm ? (skra_probe_partial_rm(c) ? 1 : 0) : 0;

    *out = c;
    return SKRA_OK;
}

void skra_ctx_close(skra_ctx * c) {
    if (c == NULL) {
        return;
    }
    if (c->batch != NULL) {
        llama_batch_ext_free(c->batch);
    }
    if (c->ctx != NULL) {
        llama_free(c->ctx);
    }
    if (c->model != NULL) {
        llama_model_free(c->model);
    }
    free(c);
}

void skra_ctx_set_abort(skra_ctx * c, int flag) {
    if (c == NULL) {
        return;
    }
    atomic_store_explicit(&c->abort_flag, flag ? 1 : 0, memory_order_relaxed);
}

int skra_seq_clear(skra_ctx * c, int32_t seq_id) {
    if (c == NULL || seq_id < 0 || (uint32_t)seq_id >= c->n_seq_max) {
        return SKRA_ERR_INVALID;
    }
    llama_memory_t mem = llama_get_memory(c->ctx);
    if (mem == NULL) {
        return SKRA_ERR_FATAL;
    }
    llama_memory_seq_rm(mem, (llama_seq_id)seq_id, -1, -1);
    return SKRA_OK;
}

int skra_seq_pos(skra_ctx * c, int32_t seq_id, int32_t * pos_min_out, int32_t * pos_max_out) {
    if (c == NULL || seq_id < 0 || (uint32_t)seq_id >= c->n_seq_max ||
        pos_min_out == NULL || pos_max_out == NULL) {
        return SKRA_ERR_INVALID;
    }
    llama_memory_t mem = llama_get_memory(c->ctx);
    if (mem == NULL) {
        return SKRA_ERR_FATAL;
    }
    *pos_min_out = (int32_t)llama_memory_seq_pos_min(mem, (llama_seq_id)seq_id);
    *pos_max_out = (int32_t)llama_memory_seq_pos_max(mem, (llama_seq_id)seq_id);
    return SKRA_OK;
}

int skra_seq_rollback(skra_ctx * c, int32_t seq_id, int32_t cursor) {
    if (c == NULL || seq_id < 0 || (uint32_t)seq_id >= c->n_seq_max || cursor < 0) {
        return SKRA_ERR_INVALID;
    }
    llama_memory_t mem = llama_get_memory(c->ctx);
    if (mem == NULL) {
        return SKRA_ERR_FATAL;
    }
    if (cursor == 0) {
        // Full clear uses [-1, -1) and verifies pos_max == -1 (empty sequence).
        llama_memory_seq_rm(mem, (llama_seq_id)seq_id, -1, -1);
        if (llama_memory_seq_pos_max(mem, (llama_seq_id)seq_id) != -1) {
            return SKRA_ERR_FATAL;
        }
        return SKRA_OK;
    }
    bool ok = llama_memory_seq_rm(mem, (llama_seq_id)seq_id, (llama_pos)cursor, -1);
    if (!ok) {
        return SKRA_ERR_PARTIAL_RM;
    }
    llama_pos pmax = llama_memory_seq_pos_max(mem, (llama_seq_id)seq_id);
    if (pmax >= (llama_pos)cursor) {
        return SKRA_ERR_FATAL;
    }
    return SKRA_OK;
}

int skra_feed_batch(skra_ctx * c, const skra_feed_token * items, int32_t n_items) {
    if (c == NULL || items == NULL || n_items <= 0 || (uint32_t)n_items > c->n_batch) {
        return SKRA_ERR_INVALID;
    }
    llama_batch_ext_clear(c->batch);
    // A failure mid-loop leaves c->batch with some items added but never
    // processed: no KV or logits state is affected. The next batch call
    // clears c->batch at entry, so the dirty state is harmless.
    for (int32_t i = 0; i < n_items; ++i) {
        if (items[i].seq_id < 0 || (uint32_t)items[i].seq_id >= c->n_seq_max ||
            items[i].pos < 0 || items[i].token < 0 || items[i].token >= c->n_vocab) {
            return SKRA_ERR_INVALID;
        }
        int32_t idx = llama_batch_ext_add_token(c->batch, (llama_seq_id)items[i].seq_id, (llama_token)items[i].token);
        if (idx < 0) {
            return SKRA_ERR_INVALID;
        }
        llama_pos p = (llama_pos)items[i].pos;
        if (!llama_batch_ext_set_pos(c->batch, idx, &p) ||
            !llama_batch_ext_set_output_logits(c->batch, idx, false)) {
            return SKRA_ERR_INVALID;
        }
    }

    int32_t rc = llama_process(c->ctx, LLAMA_PROCESS_TYPE_DECODE, c->batch);
    // abort_flag is cleared after every process call, even on SKRA_ERR_ABORTED.
    // The abort is single-shot: to abort the next batch, call skra_ctx_set_abort again.
    atomic_store_explicit(&c->abort_flag, 0, memory_order_relaxed);
    return skra_map_process_rc(rc);
}

int skra_step_batch(skra_ctx * c, const skra_step_in * inputs, int32_t n_inputs, skra_step_out * outputs) {
    if (c == NULL || inputs == NULL || outputs == NULL || n_inputs <= 0 || (uint32_t)n_inputs > c->n_batch) {
        return SKRA_ERR_INVALID;
    }
    int32_t * batch_idx = (int32_t *)malloc((size_t)n_inputs * sizeof(int32_t));
    if (batch_idx == NULL) {
        return SKRA_ERR_ALLOC;
    }

    llama_batch_ext_clear(c->batch);
    for (int32_t i = 0; i < n_inputs; ++i) {
        if (inputs[i].seq_id < 0 || (uint32_t)inputs[i].seq_id >= c->n_seq_max ||
            inputs[i].pos < 0 || inputs[i].token < 0 || inputs[i].token >= c->n_vocab) {
            free(batch_idx);
            return SKRA_ERR_INVALID;
        }
        int32_t idx = llama_batch_ext_add_token(c->batch, (llama_seq_id)inputs[i].seq_id, (llama_token)inputs[i].token);
        if (idx < 0) {
            free(batch_idx);
            return SKRA_ERR_INVALID;
        }
        llama_pos p = (llama_pos)inputs[i].pos;
        if (!llama_batch_ext_set_pos(c->batch, idx, &p) ||
            !llama_batch_ext_set_output_logits(c->batch, idx, true)) {
            free(batch_idx);
            return SKRA_ERR_INVALID;
        }
        batch_idx[i] = idx;
    }

    int32_t rc = llama_process(c->ctx, LLAMA_PROCESS_TYPE_DECODE, c->batch);
    // abort_flag is cleared after every process call, even on SKRA_ERR_ABORTED.
    // The abort is single-shot: to abort the next batch, call skra_ctx_set_abort again.
    atomic_store_explicit(&c->abort_flag, 0, memory_order_relaxed);
    if (rc != 0) {
        free(batch_idx);
        return skra_map_process_rc(rc);
    }

    // Deterministic greedy argmax (temperature 0): strict '>' tie-break picks lowest token ID.
    for (int32_t i = 0; i < n_inputs; ++i) {
        const float * logits = llama_get_logits_ith(c->ctx, batch_idx[i]);
        if (logits == NULL) {
            free(batch_idx);
            return SKRA_ERR_FATAL;
        }
        int32_t best_id = 0;
        float best_val = logits[0];
        if (isnan(best_val)) {
            best_val = -INFINITY;
        }
        for (int32_t t = 1; t < c->n_vocab; ++t) {
            float v = logits[t];
            if (!isnan(v) && v > best_val) {
                best_val = v;
                best_id = t;
            }
        }
        if (best_val == -INFINITY) {
            // All logits were NaN or -inf: fail closed instead of emitting token 0.
            free(batch_idx);
            return SKRA_ERR_FATAL;
        }
        outputs[i].token  = best_id;
        outputs[i].is_eog = llama_vocab_is_eog(c->vocab, (llama_token)best_id) ? 1 : 0;
    }

    free(batch_idx);
    return SKRA_OK;
}

// skra_seq_state_size returns the byte size of a seq's native state into
// *size_out. A 0-byte result is treated as an error by callers (Snapshot
// rejects it as SKRA_ERR_STATE): llama_state_seq_get_size_ext returns 0
// both for "sequence is empty" and for "cannot query this backend", and
// the shim does not distinguish them. Never checkpoint an empty sequence.
int skra_seq_state_size(skra_ctx * c, int32_t seq_id, size_t * size_out) {
    if (c == NULL || size_out == NULL || seq_id < 0 || (uint32_t)seq_id >= c->n_seq_max) {
        return SKRA_ERR_INVALID;
    }
    *size_out = llama_state_seq_get_size_ext(c->ctx, (llama_seq_id)seq_id, LLAMA_STATE_SEQ_FLAGS_NONE);
    return SKRA_OK;
}

int skra_seq_state_save(skra_ctx * c, int32_t seq_id, uint8_t * dst, size_t cap, size_t * written_out) {
    if (c == NULL || dst == NULL || written_out == NULL || cap == 0 ||
        seq_id < 0 || (uint32_t)seq_id >= c->n_seq_max) {
        return SKRA_ERR_INVALID;
    }
    size_t n = llama_state_seq_get_data_ext(c->ctx, dst, cap, (llama_seq_id)seq_id, LLAMA_STATE_SEQ_FLAGS_NONE);
    if (n == 0 || n > cap) {
        return SKRA_ERR_STATE;
    }
    *written_out = n;
    return SKRA_OK;
}

int skra_seq_state_load(skra_ctx * c, int32_t seq_id, const uint8_t * src, size_t len, int32_t expected_cursor) {
    if (c == NULL || src == NULL || len == 0 || expected_cursor < 0 ||
        seq_id < 0 || (uint32_t)seq_id >= c->n_seq_max) {
        return SKRA_ERR_INVALID;
    }
    llama_memory_t mem = llama_get_memory(c->ctx);
    if (mem == NULL) {
        return SKRA_ERR_FATAL;
    }

    // Clear target sequence before restoring so stale cells cannot mix with
    // checkpoint state. On any failure below, re-clear (matching the header's
    // guarantee that a failed load leaves the target empty).
    llama_memory_seq_rm(mem, (llama_seq_id)seq_id, -1, -1);
    size_t n = llama_state_seq_set_data_ext(c->ctx, src, len, (llama_seq_id)seq_id, LLAMA_STATE_SEQ_FLAGS_NONE);
    // The whole blob must be consumed: 0 means the load failed, and anything
    // short of len means trailing bytes that the format does not describe.
    if (n != len) {
        llama_memory_seq_rm(mem, (llama_seq_id)seq_id, -1, -1);
        return SKRA_ERR_STATE;
    }

    llama_pos pmin = llama_memory_seq_pos_min(mem, (llama_seq_id)seq_id);
    llama_pos pmax = llama_memory_seq_pos_max(mem, (llama_seq_id)seq_id);
    if (expected_cursor == 0) {
        if (pmax != -1) {
            llama_memory_seq_rm(mem, (llama_seq_id)seq_id, -1, -1);
            return SKRA_ERR_STATE;
        }
    } else {
        if (pmin != 0 || pmax != (llama_pos)(expected_cursor - 1)) {
            llama_memory_seq_rm(mem, (llama_seq_id)seq_id, -1, -1);
            return SKRA_ERR_STATE;
        }
    }
    return SKRA_OK;
}

int32_t skra_tokenize(
    skra_ctx * c,
    const char * text,
    int32_t text_len,
    int32_t * tokens_out,
    int32_t max_tokens,
    int add_special,
    int parse_special) {
    if (c == NULL || text == NULL || text_len < 0) {
        return 0;
    }
    return llama_tokenize(
        c->vocab,
        text,
        text_len,
        (llama_token *)tokens_out,
        max_tokens,
        add_special != 0,
        parse_special != 0);
}

int32_t skra_detokenize(
    skra_ctx * c,
    const int32_t * tokens,
    int32_t n_tokens,
    char * buf_out,
    int32_t buf_len) {
    if (c == NULL || tokens == NULL || n_tokens < 0) {
        return 0;
    }
    return llama_detokenize(
        c->vocab,
        (const llama_token *)tokens,
        n_tokens,
        buf_out,
        buf_len,
        false,
        false);
}

struct skra_vocab {
    struct llama_model       * model;
    const struct llama_vocab * vocab;
};

int skra_vocab_open(const char * model_path, int quiet_progress, skra_vocab ** out) {
    if (model_path == NULL || out == NULL) {
        return SKRA_ERR_INVALID;
    }
    *out = NULL;
    struct skra_vocab * v = (struct skra_vocab *)calloc(1, sizeof(struct skra_vocab));
    if (v == NULL) {
        return SKRA_ERR_ALLOC;
    }
    struct llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 0;
    mparams.vocab_only   = true;
    if (quiet_progress) {
        mparams.progress_callback = skra_quiet_progress;
    }
    v->model = llama_model_load_from_file(model_path, mparams);
    if (v->model == NULL) {
        free(v);
        return SKRA_ERR_FATAL;
    }
    v->vocab = llama_model_get_vocab(v->model);
    if (v->vocab == NULL) {
        llama_model_free(v->model);
        free(v);
        return SKRA_ERR_FATAL;
    }
    *out = v;
    return SKRA_OK;
}

void skra_vocab_close(skra_vocab * v) {
    if (v == NULL) {
        return;
    }
    if (v->model != NULL) {
        llama_model_free(v->model);
    }
    free(v);
}

int32_t skra_vocab_detokenize(
    skra_vocab * v,
    const int32_t * tokens,
    int32_t n_tokens,
    char * buf_out,
    int32_t buf_len) {
    if (v == NULL || tokens == NULL || n_tokens < 0) {
        return 0;
    }
    return llama_detokenize(
        v->vocab,
        (const llama_token *)tokens,
        n_tokens,
        buf_out,
        buf_len,
        false,
        false);
}
