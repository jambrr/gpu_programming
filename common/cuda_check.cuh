#pragma once

#include <cstdio>
#include <cstdlib>

// Wrap any CUDA runtime call: CHECK(cudaMalloc(...));
#define CHECK(call) do { \
    cudaError_t err = (call); \
    if (err != cudaSuccess){ \
        fprintf(stderr, "CUDA error %s: %d: %s\n in: %s\n", __FILE__, __LINE__, cudaGetErrorString(err), #call); \
        exit(1); \
    }  \
} while (0)
