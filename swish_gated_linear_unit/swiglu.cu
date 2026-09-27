/*
Name: Petrus E. Manurung
MIT License
*/

#include <random>
#include <iostream>
#include <cmath>

#include <cuda_runtime.h>

__global__ void swiglu_kernel(float const *__restrict__ input, float *__restrict__ output, int halfN) 
{
    std::size_t t_glob_id = blockDim.x * blockIdx.x + threadIdx.x;

    if(t_glob_id >= halfN) return;

    float f0 = input[t_glob_id];
    float f1 = input[t_glob_id + halfN];

    float tmp = 1 + expf(-f0);
    tmp = 1 / tmp;
    tmp = f0 * tmp; 

    output[t_glob_id] = tmp * f1;
}

// input, output are device pointers
extern "C" void solve(const float* input, float* output, int N) 
{
    int halfN = N / 2;
    int threadsPerBlock = 256;
    int blocksPerGrid = (halfN + threadsPerBlock - 1) / threadsPerBlock;

    swiglu_kernel<<<blocksPerGrid, threadsPerBlock>>>(input, output, halfN);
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

    for(int i = 0; i < halfN; ++i)
    {
        float f0 = host_arr[i];
        float f1 = host_arr[i + halfN];

        float tmp = 1 + std::expf(-f0);
        tmp = 1 / tmp;
        tmp = f0 * tmp;

        host_arr[i] = tmp * f1;
    }

    for(int i = 0; i < halfN; ++i)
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