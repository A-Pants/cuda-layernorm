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


__global__ void vector_add(const float* a, const float* b, float* c, int N){
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if(idx >= N) return;

    c[idx] = a[idx] + b[idx];
}



int main(){
	int N = 1000000;

	// Using size_t because its the standart type for sizes in c/c++
	size_t bytes = N* sizeof(float);

	// float* casts on malloc results since malloc returs type void*
	// c lets you skip the cast but .cu files are compiles as c++
	float* h_a = (float*)malloc(bytes);
	float* h_b = (float*)malloc(bytes);
	float* h_c = (float*)malloc(bytes);

	for(int i = 0; i < N; i++){
		h_a[i] = (float)i;
		h_b[i] = (float)(i * 2);
	}

	// cudaMalloc doesnt return a pointer, it takes the address of an already declared pointer
	// ... and writes to it
	float* d_a;
	float* d_b;
	float* d_c;

	// you use &___ because you want to point cudaMalloc to the variable
	CUDA_CHECK(cudaMalloc(&d_a, bytes));
	CUDA_CHECK(cudaMalloc(&d_b, bytes));
	CUDA_CHECK(cudaMalloc(&d_c, bytes));

	CUDA_CHECK(cudaMemcpy(d_a, h_a, bytes, cudaMemcpyHostToDevice));
	CUDA_CHECK(cudaMemcpy(d_b, h_b, bytes, cudaMemcpyHostToDevice));

	// 4 blocks at 256 threads per block
	// We pass the device pointers because the GPU cant dereference CPU addresses
	//vector_add<<<4, 256>>>(d_a, d_b, d_c, N);
	//cudaDeviceSynchronize();

	// This is the better way to do the kernel though
	int threads_per_block = 256;
	int blocks = (N + threads_per_block - 1) / threads_per_block;

	vector_add<<<blocks, threads_per_block>>>(d_a, d_b, d_c, N);

	// Error checking on kernel launch
	CUDA_CHECK(cudaGetLastError());

	// Technically this is redundant but it costs practically nothing for this program
	CUDA_CHECK(cudaDeviceSynchronize());

	CUDA_CHECK(cudaMemcpy(h_c, d_c, bytes, cudaMemcpyDeviceToHost));

	// Verify output
	int errors = 0;
	for(int i =0; i < N; i++){
		float expected = 3.0f * i;
		if(h_c[i] != expected){
			if(errors < 5){
				printf("Mismatch at %d: got %f, expected %f\n", i, h_c[i], expected);
			}
			errors++;
		}
	}

	if(errors == 0){
		printf("All %d elements correct!\n", N);
	} else{
		printf("%d errors out of %d\n", errors, N);
	}

	// Cleanup memory
	free(h_a);
	free(h_b);
	free(h_c);
	cudaFree(d_a);
	cudaFree(d_b);
	cudaFree(d_c);

	// c++ doesnt need a return since return 0 is implied in the main function
	return 0;
}


