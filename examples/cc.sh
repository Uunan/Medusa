#!/bin/sh
L=.local/llama
clang -O2 -I$L/include -I$L/ggml/include "$@" -L$L/build/bin -lllama -lggml -lggml-base -Wl,-rpath,$PWD/$L/build/bin
