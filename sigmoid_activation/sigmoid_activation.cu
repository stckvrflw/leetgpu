/*
Name: Petrus E. Manurung
MIT License
*/

#include <random>
#include <iostream>
#include <algorithm>

#include <cuda_runtime.h>
#include <math.h>

__host__ __device__ __attribute__((always_inline)) float sigmoid(float f)
{
    f = 1.0f + expf(-f);
    f = 1 / f;
    return f;
}

__global__ void sigmoid_kernel(float const *__restrict__ X, float *__restrict__ Y, int N) 
{
    std::size_t t_glob_id = (blockDim.x * blockIdx.x + threadIdx.x) * 4;
    if(t_glob_id >= N) return;

    if(t_glob_id + 3 < N)
    {
        float f[4];
        *reinterpret_cast<float4*>(f) = *reinterpret_cast<float4 const*>(&X[t_glob_id]);
        
        #pragma unroll
        for(int i = 0; i < 4; ++i)
        {
            f[i] = sigmoid(f[i]);
        }

        *reinterpret_cast<float4*>(&Y[t_glob_id]) = *reinterpret_cast<float4*>(f);
    }
    else
    {
        int left = N - t_glob_id;

        #pragma unroll
        for(int i = 0; i < 3; ++i)
        {
            if(i < left)
            {
                Y[t_glob_id + i] = sigmoid(X[t_glob_id + i]);
            }
        }
    }
}

// X, Y are device pointers (i.e. pointers to memory on the GPU)
extern "C" void solve(const float* X, float* Y, int N) {
    int threadsPerBlock = 512;
    int blocksPerGrid = (N + threadsPerBlock * 4 - 1) / (threadsPerBlock * 4);

    sigmoid_kernel<<<blocksPerGrid, threadsPerBlock>>>(X, Y, N);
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

#define LEN 3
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

    std::for_each(host_arr.begin(), host_arr.end(), [](float &f){f = sigmoid(f);});

    for(int i = 0; i < LEN; ++i)
    {
        if(std::abs(host_arr[i] - host_gpu_res[i]) > 1e-5)
        {
            std::cout << "Error at idx: " << i << "\n"
            << "host: " << host_arr[i] << " gpu: " << host_gpu_res[i] << ".";
            std::exit(1);
        }
    }
    std::cout << "sigmoid verified.\n";

    cudaFree(gpu_output);
    cudaFree(gpu_arr);
    return 0;
}