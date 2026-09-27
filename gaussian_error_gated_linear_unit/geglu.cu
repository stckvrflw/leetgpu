/*
Name: Petrus E. Manurung
MIT License
*/

#include <random>
#include <iostream>
#include <cmath>

#include <cuda_runtime.h>

__global__ void geglu_kernel
(
    float const *__restrict__ input, 
    float *__restrict__ output, 
    int const halfN, 
    float const rec_sqrt_of_2
) 
{
    std::size_t const t_glob_id = (blockDim.x * blockIdx.x + threadIdx.x) * 4;
    if(t_glob_id >= halfN) return;

    if(t_glob_id + 3 < halfN) [[likely]]
    {
        float4 t_local_1 = *(float4*)&input[t_glob_id];
        float4 t_local_2;
        if(halfN % 4 == 0)
        {
            t_local_2 = *(float4*)&input[t_glob_id + halfN];
        }
        else
        {
            #pragma unroll
            for(int i = 0; i < 4; ++i)
            {
                ((float*)&t_local_2)[i] = input[t_glob_id + halfN + i];
            }
        }
        #pragma unroll
        for(int i = 0; i < 4; ++i)
        {
            float x2 = ((float*)&t_local_2)[i];
            float tmp = x2;
            x2 = 1.0f + erff(x2 * rec_sqrt_of_2);
            x2 = 0.5f * tmp * x2;

            ((float*)&t_local_2)[i] = x2;
        }
        #pragma unroll
        for(int i = 0; i < 4; ++i)
        {
            float x1 = ((float*)&t_local_1)[i];
            float x2 = ((float*)&t_local_2)[i];
            ((float*)&t_local_1)[i] = x1 * x2;
        }
        *(float4*)&output[t_glob_id] = t_local_1;
    }
    else
    {
        int left = halfN - t_glob_id;
        #pragma unroll
        for(int i = 0; i < 4; ++i)
        {
            if(i < left)
            {
                float x1 = input[t_glob_id + i];
                float x2 = input[t_glob_id + halfN + i];
                float tmp = x2;
                x2 = 1.0f + erff(x2 * rec_sqrt_of_2);
                x2 = 0.5f * tmp * x2;
                output[t_glob_id + i] = x1 * x2;
            }
        }
    }
}

// input, output are device pointers
extern "C" void solve(const float* input, float* output, int N) {
    int halfN = N / 2;
    int threadsPerBlock = 256;
    int blocksPerGrid = (halfN + threadsPerBlock * 4 - 1) / (threadsPerBlock * 4);

    geglu_kernel<<<blocksPerGrid, threadsPerBlock>>>(input, output, halfN, 1.0f / std::sqrt(2.0f));
    cudaDeviceSynchronize();

    auto success = cudaGetLastError();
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
    std::uniform_real_distribution<float> dist(-100.0f, 100.0f);

    for(int i = 0; i < len; ++i)
    {
        ptr[i] = dist(gen);
    }
}

#define LEN 20000000

static_assert(LEN % 2 == 0, "LEN must be an even number");

int main()
{
    std::vector<float> host_arr(LEN);
    randomizer(host_arr.data(), LEN);

    float *gpu_arr;
    float *gpu_output;
    cudaMalloc(&gpu_arr, sizeof(float) * LEN);
    cudaMemcpy(gpu_arr, host_arr.data(), sizeof(float) * LEN, cudaMemcpyHostToDevice);

    cudaMalloc(&gpu_output, sizeof(float) * LEN / 2);

    solve(gpu_arr, gpu_output, LEN);

    std::vector<float> host_gpu_res(LEN / 2);
    cudaMemcpy(host_gpu_res.data(), gpu_output, sizeof(float) * LEN / 2, cudaMemcpyDeviceToHost);

    int halfN = LEN / 2;

    std::vector<float> host_res(LEN / 2);
    float rec_sqrt_of_2 = 1.0f / std::sqrtf(2.0f);
    for(int i = 0; i < halfN; ++i)
    {
        float f0 = host_arr[i];
        float f1 = host_arr[i + halfN];

        float tmp = f1;
        f1 = 1.0f + std::erff(f1 * rec_sqrt_of_2);
        f1 = 0.5f * tmp * f1;
        host_res[i] = f0 * f1;
    }

    for(int i = 0; i < halfN; ++i)
    {
        if(std::abs(host_res[i] - host_gpu_res[i]) > 1e-4f)
        {
            std::cout << "Error at idx: " << i << "\n"
            << "host: " << host_res[i] << " gpu: " << host_gpu_res[i] << ".";
            std::exit(1);
        }
    }
    std::cout << "geglu verified.\n";

    cudaFree(gpu_output);
    cudaFree(gpu_arr);
    return 0;
}