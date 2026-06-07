#include <cstdio>

__global__ void hello_kernel() {
	printf("Hello from thread %d in block %d\n", threadIdx.x, blockIdx.x);
}

int main() {
	hello_kernel<<<4, 128>>>();
	cudaDeviceSynchronize();
	return 0;
}
