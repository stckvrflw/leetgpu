/*
Name: Petrus E. Manurung
MIT License
*/

#include <iostream>
#include <random>
#include <algorithm>

#include <cuda_runtime.h>
#include <cooperative_groups.h>

namespace cg = cooperative_groups;

__global__ void reverse_array(float *__restrict__ input, int N) 
{
    auto grid = cg::this_grid();
    auto thread_global_id = grid.thread_rank();
    
    std::size_t m = N / 2;

    while(thread_global_id < m)
    {
        float left = input[thread_global_id];
        float right = input[N - thread_global_id - 1];
        
        input[thread_global_id] = right;
        input[N - thread_global_id - 1] = left;

        thread_global_id += grid.size();
    }
}

// input is device pointer
extern "C" void solve(float* input, int N) {
    int threadsPerBlock = 256;

    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);

    int n_sm = prop.multiProcessorCount;
    int n_max_blocks_per_sm;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n_max_blocks_per_sm, reverse_array, threadsPerBlock, 0);
    int blocksPerGrid = n_max_blocks_per_sm * n_sm;

    void *args[2] = {&input, &N};
    cudaLaunchCooperativeKernel(reverse_array, blocksPerGrid, threadsPerBlock, args, 0, 0);
    auto success = cudaGetLastError();
    if(success != cudaSuccess)
    {
        std::cout << "launch error.\n";
        std::exit(1);
    }
    cudaDeviceSynchronize();
    success = cudaGetLastError();
    if(success != cudaSuccess)
    {
        std::cout << "kernel error.\n";
        std::exit(1);
    }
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

#define LEN 25000000
int main()
{
    std::vector<float> host_arr(LEN);
    randomizer(host_arr.data(), LEN);


    float *gpu_arr;
    cudaMalloc(&gpu_arr, sizeof(float) * LEN);
    cudaMemcpy(gpu_arr, host_arr.data(), sizeof(float) * LEN, cudaMemcpyHostToDevice);
    solve(gpu_arr, LEN);

    std::vector<float> host_gpu_res(LEN);
    cudaMemcpy(host_gpu_res.data(), gpu_arr, sizeof(float) * LEN, cudaMemcpyDeviceToHost);

    std::reverse(host_arr.begin(), host_arr.end());

    for(int i = 0; i < LEN; ++i)
    {
        if(host_arr[i] != host_gpu_res[i])
        {
            std::cout << "Error at idx: " << i << "\n"
            << "host: " << host_arr[i] << " gpu: " << host_gpu_res[i] << ".";
            std::exit(1);
        }
    }
    std::cout << "reverse verified.\n";

    cudaFree(gpu_arr);
    return 0;
}