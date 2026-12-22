#define STB_IMAGE_IMPLEMENTATION
#define STB_IMAGE_WRITE_IMPLEMENTATION

#include "stb_image.h"
#include "stb_image_write.h"

#include <cstdio>
#include <cstdlib>
#include "cuda_check.cuh"

__global__ void rgb_to_gray(const unsigned char *rgb, unsigned char *gray, int width, int height){
    int x = threadIdx.x + (blockDim.x * blockIdx.x);
    int y = threadIdx.y + (blockDim.y * blockIdx.y);
    if (x >= width || y >= height) return;

    int i = x + y * width;
    float r = rgb[3 * i];
    float g = rgb[3 * i + 1];
    float b = rgb[3 * i + 2];

    gray[i] = (unsigned char)(0.299f * r + 0.587f * g + 0.114f * b + 0.5f);
}

int main(int argc, char **argv){
    if (argc < 3){
        fprintf(stderr, "usage: %s input.(jpg|png|bmp) output.png\n", argv[0]);
        return 1;
    }

    int width, height, channels_in_file;
    unsigned char *h_rgb = stbi_load(argv[1], &width, &height, &channels_in_file, 3);
    if (!h_rgb){
        fprintf(stderr, "could not load image %s: %s\n", argv[1], stbi_failure_reason());
        return 1;
    }

    size_t n = (size_t)width * height;
    printf("loaded %s: %d x %d\n", argv[1], width, height);

    unsigned char *d_rgb, *d_gray;
    CHECK(cudaMalloc(&d_rgb, 3 * n));
    CHECK(cudaMalloc(&d_gray, n));
    CHECK(cudaMemcpy(d_rgb, h_rgb, 3 * n, cudaMemcpyHostToDevice));

    dim3 block(32, 8);
    dim3 grid((width + block.x - 1) / block.x,
              (height + block.y - 1) / block.y);

    rgb_to_gray<<<grid, block>>>(d_rgb, d_gray, width, height);
    CHECK(cudaGetLastError());
    CHECK(cudaDeviceSynchronize());

    unsigned char *h_gray = (unsigned char*) malloc(n);
    CHECK(cudaMemcpy(h_gray, d_gray, n, cudaMemcpyDeviceToHost));

    if (!stbi_write_png(argv[2], width, height, 1, h_gray, width)){
        fprintf(stderr, "could not write %s\n", argv[2]);
        return 1;
    }
    printf("wrote %s\n", argv[2]);

    stbi_image_free(h_rgb);
    free(h_gray);
    CHECK(cudaFree(d_rgb));
    CHECK(cudaFree(d_gray));

    return 0;
}