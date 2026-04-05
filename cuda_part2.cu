#include <stdio.h>
#include <time.h>

#define N 32

__global__ void matAddGPU(int *A, int *B, int *C, int n) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < n && col < n) {
        int idx = row * n + col;
        C[idx] = A[idx] + B[idx];
    }
}

void matAddCPU(int A[N][N], int B[N][N], int C[N][N]) {
    for (int i = 0; i < N; i++)
        for (int j = 0; j < N; j++)
            C[i][j] = A[i][j] + B[i][j];
}

int main() {
    int size = N * N * sizeof(int);
    int h_A[N*N], h_B[N*N], h_C[N*N];
    int cpu_A[N][N], cpu_B[N][N], cpu_C[N][N];

    for (int i = 0; i < N; i++)
        for (int j = 0; j < N; j++) {
            h_A[i*N+j] = i;  h_B[i*N+j] = j;
            cpu_A[i][j] = i; cpu_B[i][j] = j;
        }

    clock_t cpu_start = clock();
    matAddCPU(cpu_A, cpu_B, cpu_C);
    double cpu_time = (double)(clock()-cpu_start)/CLOCKS_PER_SEC*1000000.0;

    int *d_A, *d_B, *d_C;
    cudaMalloc((void**)&d_A, size);
    cudaMalloc((void**)&d_B, size);
    cudaMalloc((void**)&d_C, size);
    cudaMemcpy(d_A, h_A, size, cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, h_B, size, cudaMemcpyHostToDevice);

    clock_t gpu_start = clock();
    dim3 threadsPerBlock(16, 16);
    dim3 numBlocks(2, 2);
    matAddGPU<<<numBlocks, threadsPerBlock>>>(d_A, d_B, d_C, N);
    cudaDeviceSynchronize();
    double gpu_time = (double)(clock()-gpu_start)/CLOCKS_PER_SEC*1000000.0;

    cudaMemcpy(h_C, d_C, size, cudaMemcpyDeviceToHost);

    printf("Matrix C (first 4 rows):\n");
    for (int i = 0; i < 4; i++) {
        for (int j = 0; j < N; j++) printf("%3d ", h_C[i*N+j]);
        printf("\n");
    }

    int errors = 0;
    for (int i = 0; i < N; i++)
        for (int j = 0; j < N; j++)
            if (h_C[i*N+j] != (i+j)) errors++;
    printf("\nVerification - Errors: %d (0 = correct!)\n", errors);
    printf("\n=== PERFORMANCE ===\n");
    printf("CPU Time: %.2f microseconds\n", cpu_time);
    printf("GPU Time: %.2f microseconds\n", gpu_time);

    cudaFree(d_A); cudaFree(d_B); cudaFree(d_C);
    return 0;
}