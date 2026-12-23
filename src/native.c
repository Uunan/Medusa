#include "llama.h"
#include <stdlib.h>
#include <string.h>
typedef struct {
 struct llama_model *model;
 struct llama_context *ctx;
 const struct llama_vocab *v;
} Runner;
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
