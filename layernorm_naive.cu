#include "cuda_utils.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>

// ---------------------

__global__ void layernorm(const float* x, const float* gamma, const float* beta, float* y, int M, int D, float eps){
    __shared__ float sdata[256];
    __shared__ float mean;
    __shared__ float rstd;

    int tid = threadIdx.x;
    int row = blockIdx.x;

    const float* row_ptr = x + row * D;
    float* y_ptr = y + row * D;

    // ----------------
    //  Mean reduction
    // ----------------

    // Grid-stride sum
    float local_sum = 0.0f;
    for(int i = tid; i < D; i += blockDim.x){
        local_sum += row_ptr[i];
    }

    // Store to shared memory
    sdata[tid] = local_sum;
    __syncthreads();

    // Tree reduction
    for(int stride = blockDim.x / 2; stride > 0; stride /= 2){
        if(tid < stride){
            sdata[tid] += sdata[tid + stride];
        }
        __syncthreads();
    }

    // Mean computation
    if(tid == 0){
        mean = sdata[0] / (float)D;
    }
    __syncthreads();

    // --------------------
    //  Variance Reduction
    // --------------------

    // Grid stride squared sum
    float local_sq_sum = 0.0f;
    for(int i = tid; i < D; i += blockDim.x){
        float diff = row_ptr[i] - mean;
        local_sq_sum += diff * diff;
    }

    // Store to shared memory
    sdata[tid] = local_sq_sum;
    __syncthreads();

    // Tree reduction
    for(int stride = blockDim.x / 2; stride > 0; stride /= 2){
        if(tid < stride){
            sdata[tid] += sdata[tid + stride];
        }
        __syncthreads();
    }

    // Variance computation
    if(tid == 0){
        float variance = sdata[0] / (float)D;
        rstd = rsqrtf(variance + eps);
    }
    __syncthreads();

    // ---------------------------
    //  Normalize + affine output
    // ---------------------------

    for(int i = tid; i < D; i += blockDim.x){
        y_ptr[i] = (row_ptr[i] - mean) * rstd * gamma[i] + beta[i];
    }
}

void layernorm_cpu(const float* x, const float* gamma, const float* beta, float* y, int M, int D, float eps){
    for(int row = 0; row < M; row++){
        const float* row_in = x + row * D;
        float* row_out = y + row * D;

        // Mean
        float sum = 0.0f;
        for(int i = 0; i < D; i++){
            sum += row_in[i];
        }
        float mean = sum / (float)D;

        // Variance
        float sq_sum = 0.0f;
        for(int i = 0; i < D; i++){
            float diff = row_in[i] - mean;
            sq_sum += diff * diff;
        }
        float variance = sq_sum / (float)D;
        float rstd = 1.0f / sqrtf(variance + eps);

        // Normalize + affine
        for(int i = 0; i < D; i++){
            row_out[i] = (row_in[i] - mean) * rstd * gamma[i] + beta[i];
        }
    }
}

int main(){
    int M = 8;
    int D = 1000;
    float eps = 1e-5f;

    size_t x_bytes = M * D * sizeof(float);
    size_t param_bytes = D * sizeof(float);

    float* h_x = (float*)malloc(x_bytes);
    float* h_gamma = (float*)malloc(param_bytes);
    float* h_beta = (float*)malloc(param_bytes);
    float* h_y = (float*)malloc(x_bytes);
    float* h_y_ref = (float*)malloc(x_bytes);

    // -------------------

    // Fill input with random vals [-1, 1]
	for(int i = 0; i < M * D; i++){
		h_x[i] = rand() / (float)RAND_MAX * 2.0f - 1.0f;
	}

    // Fill gamma = 1 and beta = 0 (identity affine for verification)
    for(int i = 0; i < D; i++){
        h_gamma[i] = 1.0f;
        h_beta[i] = 0.0f;
    }

    // Allocate device memory
    float* d_x;
    float* d_gamma;
    float* d_beta;
    float* d_y;

    CUDA_CHECK(cudaMalloc(&d_x, x_bytes));
    CUDA_CHECK(cudaMalloc(&d_gamma, param_bytes));
    CUDA_CHECK(cudaMalloc(&d_beta, param_bytes));
    CUDA_CHECK(cudaMalloc(&d_y, x_bytes));

    // Copy inputs to device
    CUDA_CHECK(cudaMemcpy(d_x, h_x, x_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_gamma, h_gamma, param_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_beta, h_beta, param_bytes, cudaMemcpyHostToDevice));

    // Launch the kernel
    int threads_per_block = 256;
    layernorm<<<M, threads_per_block>>>(d_x, d_gamma, d_beta, d_y, M, D, eps);

    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_y, d_y, x_bytes, cudaMemcpyDeviceToHost));
    
    // ------------------

    // Run CPU reference
    layernorm_cpu(h_x, h_gamma, h_beta, h_y_ref, M, D, eps);

    // Compare h_y (GPU output) and h_y_ref (CPU output)
    float max_diff = 0.0f;
    for(int i = 0; i < M * D; i++){
        float diff = fabsf(h_y[i] - h_y_ref[i]);
        if(diff > max_diff){
            max_diff = diff;
        }
    }

    if(max_diff < 1e-4f){
        printf("PASS: max difference = %e\n", max_diff);
    } else {
        printf("Fail: max difference = %e (threshold 1e-4)\n", max_diff);
    }

    // ------------------

    return 0;
}