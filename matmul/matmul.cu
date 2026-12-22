#include <chrono>
#include <cstdio>
#include <cstdlib>

#include "cuda_check.cuh"

#define TILE_SIZE 16

struct Matrix {
    int height;
    int width;
    float *elements;
};

__global__ void mmGPU(Matrix &A, Matrix &B, Matrix &C){
    // Simple matmul kernel
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    float r = 0;

    if (row < A.height && col < B.width){
        for (int k = 0; k < A.width; k++){
            r += A.elements[row * A.width + k] * B.elements[k * B.width + col];
        }
        C.elements[row * C.width + col] = r;
    }
}

__global__ void mmSharedMemGPU(Matrix A, Matrix B, Matrix C){
    // Matmul kernel using tiles and shared memory
    __shared__ float shared_A[TILE_SIZE][TILE_SIZE];
    __shared__ float shared_B[TILE_SIZE][TILE_SIZE];

    int globalRow = blockIdx.y * blockDim.y + threadIdx.y;
    int globalCol = blockIdx.x * blockDim.x + threadIdx.x;

    float r = 0.0f;

    int row = threadIdx.y;
    int col = threadIdx.x;

    for(int m = 0; m < (A.width + TILE_SIZE - 1) / TILE_SIZE; m++){
        if(row < A.height && (m * TILE_SIZE + col) < A.width){
            shared_A[row][col] = A.elements[globalRow * A.width + m * TILE_SIZE + col];
        }else{
            shared_A[row][col] = 0.0f;
        }

        if(col < B.width && (m * TILE_SIZE + row) < B.height){
            shared_B[row][col] = B.elements[(m * TILE_SIZE + row) * B.width + globalCol];
        }else{
            shared_B[row][col] = 0.0f;
        }

        __syncthreads();

        for(int k = 0; k < TILE_SIZE; k++){
            r += shared_A[row][k] * shared_B[k][col];
        }

        __syncthreads();
    }

    if(globalRow < C.height && globalCol < C.width){
        C.elements[globalRow * C.width + globalCol] = r;
    }
}

void mmCPU(Matrix &A, Matrix &B, Matrix &C){
    // Matmul on the CPU
    for(int row = 0; row < A.height; row++){
        for(int col = 0; col < B.width; col++){
            float r = 0;
            for(int k = 0; k < A.width; k++){
                r += A.elements[row * A.width + k] * B.elements[k * B.width + col];
            }
            C.elements[row * C.width + col] = r;
        }
    }
}

void printMatrix(Matrix &M){
    printf("======================\n");
    for(int row = 0; row < M.height; row++){
        for(int col = 0; col < M.width; col++){
            printf("%f ", M.elements[row * M.width + col]);
        }
        printf("\n");
    }
    printf("\n");
}

int main(int argc, char **argv){
    printf("Welcome to the matmul kernel\n");

    int M = 2046;
    int K = 2046;
    int N = 2046;
    double flops = 2.0 * K * M * N;
    printf("FLOPS: %f\n", flops);

    size_t sA = (size_t)M * K * sizeof(float);
    size_t sB = (size_t)K * N * sizeof(float);
    size_t sC = (size_t)M * N * sizeof(float);

    Matrix A = {K, M, (float *)malloc(sA)};
    Matrix B = {N, K, (float *)malloc(sB)};
    Matrix C = {N, M, (float *)malloc(sC)};

    for (size_t i = 0; i < (size_t)M * K; i++) A.elements[i] = rand() / (float)RAND_MAX * 2 - 1;
    for (size_t i = 0; i < (size_t)K * N; i++) B.elements[i] = rand() / (float)RAND_MAX * 2 - 1;

    auto start = std::chrono::high_resolution_clock::now();

    // mmCPU(A, B, C);

    auto end = std::chrono::high_resolution_clock::now();

    std::chrono::duration<float> s = end - start;
    // printf("Time: %f \n", s.count());

    // printMatrix(A);
    // printMatrix(B);
    // printMatrix(C);

    dim3 threadsPerBlock(16, 16);
    dim3 blocksPerGrid((B.width + threadsPerBlock.x - 1) / threadsPerBlock.x, (A.height + threadsPerBlock.y - 1) / threadsPerBlock.y);

    // Device matrices
    Matrix d_A = {A.height, A.width};
    Matrix d_B = {B.height, B.width};
    Matrix d_C = {C.height, C.width};

    size_t size_A = A.width * A.height * sizeof(float);
    size_t size_B = B.width * B.height * sizeof(float);
    size_t size_C = C.width * C.height * sizeof(float);

    CHECK(cudaMalloc(&d_A.elements, size_A));
    CHECK(cudaMalloc(&d_B.elements, size_B));
    CHECK(cudaMalloc(&d_C.elements, size_C));

    CHECK(cudaMemcpy(d_A.elements, A.elements, size_A, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_B.elements, B.elements, size_B, cudaMemcpyHostToDevice));

    start = std::chrono::high_resolution_clock::now();

    mmGPU<<<blocksPerGrid, threadsPerBlock>>>(d_A, d_B, d_C);
    CHECK(cudaDeviceSynchronize());

    end = std::chrono::high_resolution_clock::now();
    s = end - start;

    printf("Time: %f \n", s.count());
    printf("%f GFLOPS\n", flops / (s.count() * 1e6));

    CHECK(cudaMemcpy(C.elements, d_C.elements, size_C, cudaMemcpyDeviceToHost));

    // printMatrix(C);

    CHECK(cudaFree(d_A.elements));
    CHECK(cudaFree(d_B.elements));
    CHECK(cudaFree(d_C.elements));

    return 0;
}
