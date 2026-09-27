/*
Name: Petrus E. Manurung
MIT License
*/

#include <random>
#include <iostream>

#include <cuda_runtime.h>

__global__ void copy_matrix_kernel(const float *__restrict__ A, float *__restrict__ B, int total) 
{
    std::size_t t_glob_id = (blockDim.x * blockIdx.x + threadIdx.x) * 4;
    if(t_glob_id + 3 < total) [[likely]]
    {
        *(float4*)&B[t_glob_id] = *(float4*)&A[t_glob_id];
    }
    else
    {
        int left = total - t_glob_id;
        for(int i = 0; i < left; ++i)
        {
            B[t_glob_id + i] = A[t_glob_id + i];
        }
    }
}

// A, B are device pointers (i.e. pointers to memory on the GPU)
extern "C" void solve(const float* A, float* B, int N) {
    int total = N * N;
    int threadsPerBlock = 1024;
    int blocksPerGrid = (total + threadsPerBlock*4 - 1) / (threadsPerBlock * 4);
    copy_matrix_kernel<<<blocksPerGrid, threadsPerBlock>>>(A, B, total);
    cudaDeviceSynchronize();
}

void randomizer(float *ptr, int len)
{
    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    for(int i = 0; i < len; ++i)
    {
        ptr[i] = dist(gen);
    }
}

#define LEN 4096
int main()
{
    std::vector<float> host_arr(LEN * LEN);
    randomizer(host_arr.data(), LEN * LEN);

    float *gpu_arr;
    float *gpu_output;
    cudaMalloc(&gpu_arr, sizeof(float) * LEN * LEN);
    cudaMemcpy(gpu_arr, host_arr.data(), sizeof(float) * LEN * LEN, cudaMemcpyHostToDevice);

    cudaMalloc(&gpu_output, sizeof(float) * LEN * LEN);

    solve(gpu_arr, gpu_output, LEN);

    std::vector<float> host_gpu_res(LEN * LEN);
    cudaMemcpy(host_gpu_res.data(), gpu_output, sizeof(float) * LEN * LEN, cudaMemcpyDeviceToHost);

    for(int i = 0; i < LEN * LEN; ++i)
    {
        if(host_arr[i] != host_gpu_res[i])
        {
            std::cout << "Error at idx: " << i << "\n"
            << "host: " << host_arr[i] << " gpu: " << host_gpu_res[i] << ".";
            std::exit(1);
        }
    }
    std::cout << "matrix_copy verified.\n";

    cudaFree(gpu_output);
    cudaFree(gpu_arr);
    return 0;
}