/*
Name: Petrus E. Manurung
MIT License
*/

#include <iostream>
#include <random>
#include <algorithm>

#include <cuda_runtime.h>

#define ALPHA 0.01f

__host__ __device__ __attribute__((always_inline)) float leaky_relu(float val)
{
    float tmp = val * ALPHA;
    return val < 0.0f ? tmp : val;
}

__global__ void relu_kernel(float const *__restrict__ input, float *__restrict__ output, int N) 
{
    unsigned t_global_id = (blockDim.x * blockIdx.x + threadIdx.x) * 4;

    if(t_global_id >= N) return;

    if(t_global_id + 4 <= N) [[likely]]
    {
        float4 t_local = *reinterpret_cast<float4 const*>(&input[t_global_id]);
        #pragma unroll
        for(int i = 0; i < 4; ++i)
        {
            ((float*)&t_local)[i] = leaky_relu(((float*)&t_local)[i]);
        }
        *reinterpret_cast<float4*>(&output[t_global_id]) = t_local;
    }
    else
    {
        int left = N - t_global_id;
        for(int i = 0; i < left; ++i)
        {
            output[t_global_id + i] = leaky_relu(input[t_global_id + i]);
        }   
    }
}

// input, output are device pointers (i.e. pointers to memory on the GPU)
extern "C" void solve(const float* input, float* output, int N) {
    int threadsPerBlock = 256;
    int blocksPerGrid = (N + threadsPerBlock * 4 - 1) / (threadsPerBlock * 4);

    relu_kernel<<<blocksPerGrid, threadsPerBlock>>>(input, output, N);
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

#define LEN 5
int main()
{
    std::vector<float> host_arr(LEN);
    randomizer(host_arr.data(), LEN);


    float *gpu_arr, *gpu_output;
    cudaMalloc(&gpu_arr, sizeof(float) * LEN);
    cudaMemcpy(gpu_arr, host_arr.data(), sizeof(float) * LEN, cudaMemcpyHostToDevice);

    cudaMalloc(&gpu_output, sizeof(float) * LEN);

    solve(gpu_arr, gpu_output, LEN);

    std::vector<float> host_gpu_res(LEN);
    cudaMemcpy(host_gpu_res.data(), gpu_output, sizeof(float) * LEN, cudaMemcpyDeviceToHost);

    std::for_each(host_arr.begin(), host_arr.end(), [](float &f){f = leaky_relu(f);});

    for(int i = 0; i < LEN; ++i)
    {
        if(host_arr[i] != host_gpu_res[i])
        {
            std::cout << "Error at idx: " << i << "\n"
            << "host: " << host_arr[i] << " gpu: " << host_gpu_res[i] << ".";
            std::exit(1);
        }
    }
    std::cout << "leaky relu verified.\n";

    cudaFree(gpu_output);
    cudaFree(gpu_arr);
    return 0;
}