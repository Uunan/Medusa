#include <math.h>
#include "llama.h"
#include <stdlib.h>
#include <string.h>
typedef struct {
 struct llama_model *model;
 struct llama_context *ctx;
 const struct llama_vocab *v;
    int width, mask, seen;
    float states[2][4096];
    float delta[4096];
    int inject;
} Runner;

// The scheduler pauses after the selected residual add. Touch one row only.
static bool capture(struct ggml_tensor *t, bool ask, void *data) {
    Runner *r = data;
    if (!r->mask) return false;
    int i = !strcmp(t->name, "l_out-10") ? 0 :
            !strcmp(t->name, "l_out-16") ? 1 : -1;
    if (i < 0 || !(r->mask & (1 << i))) return false;
    if (ask) return true;
    if (t->type != GGML_TYPE_F32 || t->ne[0] != r->width ||
        t->ne[1] < 1 || t->nb[0] != sizeof(float)) abort();
    size_t offset = (t->ne[1] - 1) * t->nb[1];
    size_t bytes = r->width * sizeof(float);
    ggml_backend_tensor_get(t, r->states[i], offset, bytes);
    r->seen |= 1 << i;
    if (r->inject == i + 1) {
        float tmp[4096];
        for (int j=0; j<r->width; j++) tmp[j]=r->states[i][j]+r->delta[j];
        ggml_backend_tensor_set(t,tmp,offset,bytes);
    }
    return true;
}
void watch(Runner *r,int mask,int inject,const float *d,int dim) {
    if (dim != r->width || dim>4096) abort();
    r->seen=0;
    r->mask=mask;
    r->inject=inject;
    if (inject) memcpy(r->delta,d,sizeof(float)*dim);
}
const float *state(Runner *r,int i) {
    return (r->seen & (1<<i)) ? r->states[i] : NULL;
}
Runner *load_model(const char *path){
 llama_backend_init();
 Runner *r=calloc(1,sizeof(Runner));
 struct llama_model_params m=llama_model_default_params();
 m.n_gpu_layers=0; static ggml_backend_dev_t devices[1]={NULL}; m.devices=devices;
 r->model=llama_model_load_from_file(path,m);
 if(!r->model)abort();
 r->v=llama_model_get_vocab(r->model);
 struct llama_context_params p=llama_context_default_params();
 p.n_ctx=4096;p.n_batch=4096;p.n_ubatch=512;p.n_threads=4;p.n_threads_batch=4;
 r->width=llama_model_n_embd(r->model);p.cb_eval=capture;p.cb_eval_user_data=r;
 r->ctx=llama_init_from_model(r->model,p);
 if(!r->ctx)abort();
 return r;
}
void release(Runner *r){llama_free(r->ctx);llama_model_free(r->model);free(r);}
int start(Runner*r,const char*s,int*t){
 llama_memory_clear(llama_get_memory(r->ctx),true);
 return llama_tokenize(r->v,s,strlen(s),t,4096,false,true);
}
int step(Runner*r,int*t,int n){
 if(llama_decode(r->ctx,llama_batch_get_one(t,n))) return -2;
 float*l=llama_get_logits_ith(r->ctx,-1);
 int best=0;
 for(int i=1;i<llama_vocab_n_tokens(r->v);i++)if(l[i]>l[best])best=i;
 return llama_vocab_is_eog(r->v,best)?-1:best;
}
int piece(Runner*r,int t,char*b){return llama_token_to_piece(r->v,t,b,1024,0,true);}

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
bool terminal(Runner *r,int id) { return llama_vocab_is_eog(r->v,id); }

// Drop only the final Gemma template position so a weak decision can be replayed.
bool rewind_gemma(Runner *r, int pos) {
    return llama_memory_seq_rm(llama_get_memory(r->ctx), 0, pos, -1);
}
float top_gap(Runner *r) {
    float *l = llama_get_logits_ith(r->ctx, -1);
    float a = -INFINITY, b = -INFINITY;
    for (int i=0; i<llama_vocab_n_tokens(r->v); i++) {
        if (l[i]>a) { b=a; a=l[i]; }
        else if (l[i]>b) b=l[i];
    }
    return a-b;
}
