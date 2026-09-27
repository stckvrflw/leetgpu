/*
Name: Petrus E. Manurung
MIT License
*/

#include <limits>
#include <random>
#include <iostream>
#include <cmath>

#include <cuda_runtime.h>

__global__ void clip_kernel
(
    float const *__restrict__ input, 
    float *__restrict__ output, 
    float const lo, 
    float const hi, 
    int const N
) 
{
    std::size_t t_glob_id = blockDim.x * blockIdx.x + threadIdx.x;
    if(t_glob_id >= N) return;

    float f = input[t_glob_id];
    f = fmaxf(f, lo);
    f = fminf(f, hi);

    output[t_glob_id] = f;
}

// input, output are device pointers
extern "C" void solve(const float* input, float* output, float lo, float hi, int N) 
{
    int threadsPerBlock = 256;
    int blocksPerGrid = (N + threadsPerBlock - 1) / threadsPerBlock;

    clip_kernel<<<blocksPerGrid, threadsPerBlock>>>(input, output, lo, hi, N);
    cudaDeviceSynchronize();
}

void randomizer(float *ptr, int len)
{
    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_real_distribution<float> dist(std::numeric_limits<float>::min(), std::numeric_limits<float>::max());

    for(int i = 0; i < len; ++i)
    {
        ptr[i] = dist(gen);
    }
}

#define LEN 10000000
#define LO -1.0f
#define HI 1.0f

int main()
{
    std::vector<float> host_arr(LEN);
    randomizer(host_arr.data(), LEN);

    float *gpu_arr;
    float *gpu_output;
    cudaMalloc(&gpu_arr, sizeof(float) * LEN);
    cudaMemcpy(gpu_arr, host_arr.data(), sizeof(float) * LEN, cudaMemcpyHostToDevice);

    cudaMalloc(&gpu_output, sizeof(float) * LEN);

    solve(gpu_arr, gpu_output, LO, HI, LEN);

    std::vector<float> host_gpu_res(LEN);
    cudaMemcpy(host_gpu_res.data(), gpu_output, sizeof(float) * LEN, cudaMemcpyDeviceToHost);

    for(int i = 0; i < LEN; ++i)
    {
        float f = host_arr[i];
        f = std::fmaxf(f, LO);
        f = std::fminf(f, HI);

        host_arr[i] = f;
    }

    for(int i = 0; i < LEN; ++i)
    {
        if(std::abs(host_arr[i] - host_gpu_res[i]) > 1e-5f)
        {
            std::cout << "Error at idx: " << i << "\n"
            << "host: " << host_arr[i] << " gpu: " << host_gpu_res[i] << ".";
            std::exit(1);
        }
    }
    std::cout << "value_clipping verified.\n";

    cudaFree(gpu_output);
    cudaFree(gpu_arr);
    return 0;
}