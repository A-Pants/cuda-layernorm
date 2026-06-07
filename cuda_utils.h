#pragma once

#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

// ---------------------

inline void cuda_check_impl(cudaError_t err, const char* file, int line){
    if(err != cudaSuccess){
        fprintf(stderr, "CUDA error at %s:%d: %s\n",
            file, line, cudaGetErrorString(err));
        exit(1);     
    }
    
}

#define CUDA_CHECK(call) cuda_check_impl((call), __FILE__, __LINE__)