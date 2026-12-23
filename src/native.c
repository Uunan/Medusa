#include <math.h>
#include "llama.h"
#include <stdlib.h>
#include <string.h>

#define MAX_SLOTS 16
#define MAX_INJECT 2

typedef struct {
    struct llama_model *model;
    struct llama_context *ctx;
    const struct llama_vocab *v;
    int width;
    int n_slots;
    int seen;
    int early_stop;
    char names[MAX_SLOTS][24];
    float states[MAX_SLOTS][4096];
    int n_inj;
    int inj_slot[MAX_INJECT];
    int inj_mode[MAX_INJECT];
    float inj_alpha[MAX_INJECT];
    float inj_cap[MAX_INJECT];
    float inj_vec[MAX_INJECT][4096];
    float inj_ref[MAX_INJECT][4096];
    float inj_rel[MAX_INJECT];
} Runner;

static void apply_pull(const float *h, const float *target, int w, float alpha, float cap, float *out, float *out_rel) {
    double h2 = 0.0, d2 = 0.0;
    for (int j = 0; j < w; j++) {
        double hj = h[j];
        double dj = (double)target[j] - hj;
        h2 += hj * hj;
        d2 += dj * dj;
    }
    double hn = sqrt(h2 > 1e-24 ? h2 : 1e-24);
    double dn = sqrt(d2 > 1e-24 ? d2 : 1e-24);
    double scale = (double)alpha;
    if (scale * dn > (double)cap * hn) {
        scale = ((double)cap * hn) / dn;
    }
    double raw2 = 0.0;
    for (int j = 0; j < w; j++) {
        double rj = (double)h[j] + scale * ((double)target[j] - (double)h[j]);
        out[j] = (float)rj;
        raw2 += rj * rj;
    }
    double rn = sqrt(raw2 > 1e-24 ? raw2 : 1e-24);
    double renorm = hn / rn;
    double delta2 = 0.0;
    for (int j = 0; j < w; j++) {
        out[j] = (float)((double)out[j] * renorm);
        double diff = (double)out[j] - (double)h[j];
        delta2 += diff * diff;
    }
    if (out_rel) {
        *out_rel = (float)(sqrt(delta2) / hn);
    }
}

static void apply_pull_mismatch(const float *h, const float *wrong, const float *truth, int w, float alpha, float cap, float *out, float *out_rel) {
    float true_out[4096];
    apply_pull(h, truth, w, alpha, cap, true_out, NULL);
    double h2 = 0.0, dot_th = 0.0;
    for (int j = 0; j < w; j++) {
        double hj = h[j];
        h2 += hj * hj;
        dot_th += (double)true_out[j] * hj;
    }
    double hn = sqrt(h2 > 1e-24 ? h2 : 1e-24);
    double cos_t = dot_th / (h2 > 1e-24 ? h2 : 1e-24);
    if (cos_t > 1.0) cos_t = 1.0;
    if (cos_t < -1.0) cos_t = -1.0;
    double sin_t = sqrt(1.0 - cos_t * cos_t);

    double dot_wh = 0.0;
    for (int j = 0; j < w; j++) {
        dot_wh += ((double)wrong[j] - (double)h[j]) * (double)h[j];
    }
    double proj = dot_wh / (h2 > 1e-24 ? h2 : 1e-24);
    double tang2 = 0.0;
    double tang[4096];
    for (int j = 0; j < w; j++) {
        tang[j] = ((double)wrong[j] - (double)h[j]) - proj * (double)h[j];
        tang2 += tang[j] * tang[j];
    }
    double tn = sqrt(tang2 > 1e-24 ? tang2 : 1e-24);
    double delta2 = 0.0;
    for (int j = 0; j < w; j++) {
        double val = (double)h[j] * cos_t + (hn * sin_t) * (tang[j] / tn);
        out[j] = (float)val;
        double diff = (double)out[j] - (double)h[j];
        delta2 += diff * diff;
    }
    if (out_rel) {
        *out_rel = (float)(sqrt(delta2) / hn);
    }
}

// The scheduler pauses after selected residual/norm nodes. Touch one row only.
static bool capture(struct ggml_tensor *t, bool ask, void *data) {
    Runner *r = data;
    if (!r->n_slots) return false;
    int slot = -1;
    for (int i = 0; i < r->n_slots; i++) {
        if (!strcmp(t->name, r->names[i])) {
            slot = i;
            break;
        }
    }
    if (slot < 0) return false;
    if (ask) return true;
    if (t->type != GGML_TYPE_F32 || t->ne[0] != r->width ||
        t->ne[1] < 1 || t->nb[0] != sizeof(float)) abort();
    size_t offset = (t->ne[1] - 1) * t->nb[1];
    size_t bytes = r->width * sizeof(float);
    ggml_backend_tensor_get(t, r->states[slot], offset, bytes);
    r->seen |= (1 << slot);
    for (int k = 0; k < r->n_inj; k++) {
        if (r->inj_slot[k] != slot || r->inj_mode[k] == 0) continue;
        float tmp[4096];
        int w = r->width;
        if (r->inj_mode[k] == 1) {
            double h2 = 0.0, d2 = 0.0;
            for (int j = 0; j < w; j++) {
                tmp[j] = r->states[slot][j] + r->inj_vec[k][j];
                h2 += (double)r->states[slot][j] * r->states[slot][j];
                d2 += (double)r->inj_vec[k][j] * r->inj_vec[k][j];
            }
            r->inj_rel[k] = (float)(sqrt(d2) / sqrt(h2 > 1e-24 ? h2 : 1e-24));
        } else if (r->inj_mode[k] == 2) {
            apply_pull(r->states[slot], r->inj_vec[k], w, r->inj_alpha[k], r->inj_cap[k], tmp, &r->inj_rel[k]);
        } else if (r->inj_mode[k] == 3) {
            apply_pull_mismatch(r->states[slot], r->inj_vec[k], r->inj_ref[k], w, r->inj_alpha[k], r->inj_cap[k], tmp, &r->inj_rel[k]);
        } else if (r->inj_mode[k] == 4) {
            double h2 = 0.0, r2 = 0.0, w2 = 0.0;
            for (int j = 0; j < w; j++) {
                h2 += (double)r->states[slot][j] * r->states[slot][j];
                r2 += (double)r->inj_ref[k][j] * r->inj_ref[k][j];
                w2 += (double)r->inj_vec[k][j] * r->inj_vec[k][j];
            }
            double scale = w2 > 1e-24 ? sqrt(r2 / w2) : 0.0;
            for (int j = 0; j < w; j++) {
                tmp[j] = r->states[slot][j] + (float)(scale * r->inj_vec[k][j]);
            }
            r->inj_rel[k] = (float)(sqrt(r2) / sqrt(h2 > 1e-24 ? h2 : 1e-24));
        }
        ggml_backend_tensor_set(t, tmp, offset, bytes);
    }
    if (r->early_stop == slot) {
        return false;
    }
    return true;
}

void watch_clear(Runner *r) {
    r->n_slots = 0;
    r->seen = 0;
    r->early_stop = -1;
    r->n_inj = 0;
    for (int k = 0; k < MAX_INJECT; k++) {
        r->inj_slot[k] = -1;
        r->inj_mode[k] = 0;
        r->inj_rel[k] = 0.0f;
    }
}

int watch_add(Runner *r, const char *name) {
    if (r->n_slots >= MAX_SLOTS) abort();
    int slot = r->n_slots++;
    strncpy(r->names[slot], name, sizeof(r->names[slot]) - 1);
    r->names[slot][sizeof(r->names[slot]) - 1] = '\0';
    return slot;
}

void watch_early_stop(Runner *r, int slot) {
    r->early_stop = slot;
}

int watch_inject(Runner *r, int slot, int mode, const float *vec, const float *ref, int dim, float alpha, float cap) {
    if (dim != r->width || dim > 4096 || r->n_inj >= MAX_INJECT) abort();
    int k = r->n_inj++;
    r->inj_slot[k] = slot;
    r->inj_mode[k] = mode;
    r->inj_alpha[k] = alpha;
    r->inj_cap[k] = cap;
    r->inj_rel[k] = 0.0f;
    if (vec) memcpy(r->inj_vec[k], vec, sizeof(float) * dim);
    if (ref) memcpy(r->inj_ref[k], ref, sizeof(float) * dim);
    return k;
}

const float *state_slot(Runner *r, int slot) {
    if (slot < 0 || slot >= MAX_SLOTS) return NULL;
    return (r->seen & (1 << slot)) ? r->states[slot] : NULL;
}

float applied_rel(Runner *r, int idx) {
    if (idx < 0 || idx >= MAX_INJECT) return 0.0f;
    return r->inj_rel[idx];
}

// Legacy compatibility interface for Specialist, Light, Adaptive, Reverse, Verify, Collect.
void watch(Runner *r, int mask, int inject, const float *d, int dim) {
    if (dim != r->width || dim > 4096) abort();
    watch_clear(r);
    if (!mask) return;
    int s0 = -1, s1 = -1;
    if (mask & 1) s0 = watch_add(r, "l_out-10");
    if (mask & 2) s1 = watch_add(r, "l_out-16");
    if (inject == 1 && s0 >= 0) {
        watch_inject(r, s0, 1, d, NULL, dim, 1.0f, 1.0f);
    } else if (inject == 2 && s1 >= 0) {
        watch_inject(r, s1, 1, d, NULL, dim, 1.0f, 1.0f);
    }
}

const float *state(Runner *r, int i) {
    const char *target = i == 0 ? "l_out-10" : i == 1 ? "l_out-16" : NULL;
    if (!target) return NULL;
    for (int s = 0; s < r->n_slots; s++) {
        if (!strcmp(r->names[s], target)) {
            return (r->seen & (1 << s)) ? r->states[s] : NULL;
        }
    }
    return NULL;
}

Runner *load_model(const char *path) {
    llama_backend_init();
    Runner *r = calloc(1, sizeof(Runner));
    r->early_stop = -1;
    struct llama_model_params m = llama_model_default_params();
    m.n_gpu_layers = 0;
    static ggml_backend_dev_t devices[1] = {NULL};
    m.devices = devices;
    r->model = llama_model_load_from_file(path, m);
    if (!r->model) abort();
    r->v = llama_model_get_vocab(r->model);
    struct llama_context_params p = llama_context_default_params();
    p.n_ctx = 4096;
    p.n_batch = 4096;
    p.n_ubatch = 512;
    p.n_threads = 4;
    p.n_threads_batch = 4;
    r->width = llama_model_n_embd(r->model);
    p.cb_eval = capture;
    p.cb_eval_user_data = r;
    r->ctx = llama_init_from_model(r->model, p);
    if (!r->ctx) abort();
    return r;
}

void release(Runner *r) {
    llama_free(r->ctx);
    llama_model_free(r->model);
    free(r);
}

int start(Runner *r, const char *s, int *t) {
    llama_memory_clear(llama_get_memory(r->ctx), true);
    return llama_tokenize(r->v, s, strlen(s), t, 4096, false, true);
}

int decode_only(Runner *r, int *t, int n) {
    if (llama_decode(r->ctx, llama_batch_get_one(t, n))) return -2;
    return 0;
}

int step(Runner *r, int *t, int n) {
    if (llama_decode(r->ctx, llama_batch_get_one(t, n))) return -2;
    float *l = llama_get_logits_ith(r->ctx, -1);
    int best = 0;
    for (int i = 1; i < llama_vocab_n_tokens(r->v); i++) {
        if (l[i] > l[best]) best = i;
    }
    return llama_vocab_is_eog(r->v, best) ? -1 : best;
}

int piece(Runner *r, int t, char *b) {
    return llama_token_to_piece(r->v, t, b, 1024, 0, true);
}

int logits_copy(Runner *r, float *out, int cap) {
    int n = llama_vocab_n_tokens(r->v);
    if (n <= 0 || n > cap) return -1;
    memcpy(out, llama_get_logits_ith(r->ctx, -1), n * sizeof(float));
    return n;
}

// Encode exactly the bytes emitted by the peer, without clearing the KV cache.
int encode_piece(Runner *r, const char *s, int n, int *out, int cap) {
    return llama_tokenize(r->v, s, n, out, cap, false, false);
}

bool terminal(Runner *r, int id) {
    return llama_vocab_is_eog(r->v, id);
}

// Drop only the final template position so a weak decision can be replayed.
bool rewind_gemma(Runner *r, int pos) {
    return llama_memory_seq_rm(llama_get_memory(r->ctx), 0, pos, -1);
}

float top_gap(Runner *r) {
    float *l = llama_get_logits_ith(r->ctx, -1);
    float a = -INFINITY, b = -INFINITY;
    for (int i = 0; i < llama_vocab_n_tokens(r->v); i++) {
        if (l[i] > a) {
            b = a;
            a = l[i];
        } else if (l[i] > b) {
            b = l[i];
        }
    }
    return a - b;
}

// Compute full-vocabulary softmax entropy, top1-top2 logit gap, and top-k token probabilities.
int top_probs(Runner *r, int k, int *out_ids, float *out_probs, float *out_entropy, float *out_gap) {
    int n = llama_vocab_n_tokens(r->v);
    float *l = llama_get_logits_ith(r->ctx, -1);
    if (!l || n <= 0 || k <= 0) return -1;
    if (k > 128) k = 128;
    float a = -INFINITY, b = -INFINITY;
    int ids[128];
    float vals[128];
    int m = 0;
    for (int i = 0; i < n; i++) {
        float v = l[i];
        if (v > a) {
            b = a;
            a = v;
        } else if (v > b) {
            b = v;
        }
        if (m < k || v > vals[m - 1]) {
            int pos = m < k ? m++ : k - 1;
            while (pos > 0 && v > vals[pos - 1]) {
                vals[pos] = vals[pos - 1];
                ids[pos] = ids[pos - 1];
                pos--;
            }
            vals[pos] = v;
            ids[pos] = i;
        }
    }
    double sum = 0.0;
    double sum_e = 0.0;
    for (int i = 0; i < n; i++) {
        double d = (double)l[i] - (double)a;
        if (d > -40.0) {
            double e = exp(d);
            sum += e;
            sum_e += e * d;
        }
    }
    double log_z = log(sum);
    double ent = log_z - (sum_e / sum);
    if (ent < 0.0) ent = 0.0;
    for (int i = 0; i < m; i++) {
        out_ids[i] = ids[i];
        out_probs[i] = (float)exp((double)vals[i] - (double)a - log_z);
    }
    if (out_entropy) *out_entropy = (float)ent;
    if (out_gap) *out_gap = a - b;
    return m;
}
