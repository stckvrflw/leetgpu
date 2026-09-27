/*
Name: Petrus E. Manurung
MIT License
*/

#include <random>
#include <iostream>
#include <cmath>
#include <algorithm>

#include <cuda_runtime.h>

__global__ void silu_kernel(const float* input, float* output, int N) 
{
    std::size_t t_glob_id = blockDim.x * blockIdx.x + threadIdx.x;

    if(t_glob_id >= N) return;

    float f = input[t_glob_id];
    float tmp = 1 + expf(-f);
    tmp = 1 / tmp;

    output[t_glob_id] = f * tmp; 
}

// input, output are device pointers
extern "C" void solve(const float* input, float* output, int N) {
    int threadsPerBlock = 256;
    int blocksPerGrid = (N + threadsPerBlock - 1) / threadsPerBlock;

    silu_kernel<<<blocksPerGrid, threadsPerBlock>>>(input, output, N);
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

#define LEN 4
int main()
{
    std::vector<float> host_arr(LEN);
    randomizer(host_arr.data(), LEN);

    float *gpu_arr;
    float *gpu_output;
    cudaMalloc(&gpu_arr, sizeof(float) * LEN);
    cudaMemcpy(gpu_arr, host_arr.data(), sizeof(float) * LEN, cudaMemcpyHostToDevice);

    cudaMalloc(&gpu_output, sizeof(float) * LEN);

    solve(gpu_arr, gpu_output, LEN);

    std::vector<float> host_gpu_res(LEN);
    cudaMemcpy(host_gpu_res.data(), gpu_output, sizeof(float) * LEN, cudaMemcpyDeviceToHost);

    auto host_siglu = [](float &f)
    {
        float tmp = 1 + std::expf(-f);
        tmp = 1 / tmp;

        f = f * tmp; 
    };

    std::for_each(host_arr.begin(), host_arr.end(), host_siglu);

    for(int i = 0; i < LEN; ++i)
    {
        if(std::abs(host_arr[i] - host_gpu_res[i]) > 1e-5f)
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