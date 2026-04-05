#include <stdio.h>
#include <time.h>

__global__ void helloGPU() {
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    printf("Hello World on GPU! [Block %d | Thread %d | Global ID %d]\n",
           blockIdx.x, threadIdx.x, id);
}

void helloCPU() {
    for (int i = 0; i < 1024; i++)
        printf("Hello World on CPU! [Iteration %d]\n", i);
}

int main() {
    printf("===== CPU VERSION =====\n");
    clock_t cpu_start = clock();
    helloCPU();
    double cpu_time = (double)(clock()-cpu_start)/CLOCKS_PER_SEC*1000.0;

    printf("\n===== GPU VERSION =====\n");
    clock_t gpu_start = clock();
    helloGPU<<<4, 256>>>();
    cudaDeviceSynchronize();
    double gpu_time = (double)(clock()-gpu_start)/CLOCKS_PER_SEC*1000.0;

    printf("\n=== PERFORMANCE ===\n");
    printf("CPU Time: %.3f ms\n", cpu_time);
    printf("GPU Time: %.3f ms\n", gpu_time);
    return 0;
}