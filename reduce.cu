#include <cstdio>
#include <cstdlib>

#define CUDA_CHECK(call)\
	do{\
		cudaError_t err = (call);\
		if(err != cudaSuccess){\
			fprintf(stderr, "CUDA error at %s:%d: %s\n",\
				__FILE__, __LINE__, cudaGetErrorString(err));\
			exit(1);\
		}\
	} while (0)

// Array params in c/c++ decay to pointers, so the kernel sees a float* and an int for length
__global__ void reduce(const float* a, int N, float* partial_sums){
	__shared__ float sdata[256];
	int idx = blockIdx.x * blockDim.x + threadIdx.x;
	int tid = threadIdx.x;

	sdata[tid] = (idx < N) ? a[idx] : 0.0f;
	__syncthreads();

	for(int stride = blockDim.x / 2; stride > 0; stride /= 2){
		if(tid < stride){
			sdata[tid] += sdata[tid + stride];
		}
		__syncthreads();
	}

	if(tid == 0){
		partial_sums[blockIdx.x] = sdata[0];
	}
}

int main(){
	int N = 1000000000;

	// Threads per block
	int tpb = 256;
	int blocks = (N + tpb - 1) / tpb;

	size_t input_bytes = N * sizeof(float);
	size_t partial_bytes = blocks * sizeof(float);

	float* h_input = (float*)malloc(input_bytes);
	float* h_partial_sums = (float*)malloc(partial_bytes);

	// Fills the input array
	for(int i = 0; i < N; i++){
		h_input[i] = 1.0f;
	}

	float* d_input;
	float* d_partial_sums;

	CUDA_CHECK(cudaMalloc(&d_input, input_bytes));
	CUDA_CHECK(cudaMalloc(&d_partial_sums, partial_bytes));

	CUDA_CHECK(cudaMemcpy(d_input, h_input, input_bytes, cudaMemcpyHostToDevice));

	reduce<<<blocks, tpb>>>(d_input, N, d_partial_sums);

	CUDA_CHECK(cudaGetLastError());

	CUDA_CHECK(cudaDeviceSynchronize());

	CUDA_CHECK(cudaMemcpy(h_partial_sums, d_partial_sums, partial_bytes, cudaMemcpyDeviceToHost));

	float total = 0.0f;
	for(int i = 0; i < blocks; i++){
		total += h_partial_sums[i];
	}

	float expected = (float)N;
	if(total == expected){
		printf("Sum correct %f\n", total);
	} else {
		printf("Sum mismatch: got %f, expected %f\n", total, expected);
	}

	free(h_input);
	free(h_partial_sums);
	cudaFree(d_input);
	cudaFree(d_partial_sums);

	return 0;
}
