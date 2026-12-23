#include "llama.h"
int main(int argc,char **argv){
 if(argc!=3)return 1;
 llama_backend_init();
 struct llama_model_quantize_params p=llama_model_quantize_default_params();
 p.ftype=LLAMA_FTYPE_MOSTLY_Q4_K_M;
 p.nthread=4;
 return llama_model_quantize(argv[1],argv[2],&p);
}
