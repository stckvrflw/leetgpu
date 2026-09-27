/*
Name: Petrus E. Manurung
MIT License
*/

#include <random>
#include <iostream>
#include <chrono>

#include <cuda_runtime.h>

__global__ void interleave_kernel
(
    float const *__restrict__ A, 
    float const *__restrict__ B, 
    float *__restrict__ output, 
    int const N
) 
{
    std::size_t const t_id = blockDim.x * blockIdx.x + threadIdx.x;
    std::size_t const t_glob_id_in = t_id * 4;

    if(t_glob_id_in >= N) return;

    float4 t_local_A;
    float4 t_local_B;
    int left;
    if(t_glob_id_in + 3 < N) [[likely]]
    {
        t_local_A = *(float4*)&A[t_glob_id_in];
        t_local_B = *(float4*)&B[t_glob_id_in];
        left = 0;
    }
    else
    {
        left = N - t_glob_id_in;

        #pragma unroll
        for(int i = 0; i < 4; ++i)
        {
            if(i < left)
            {
                ((float*)&t_local_A)[i] = A[t_glob_id_in + i];
                ((float*)&t_local_B)[i] = B[t_glob_id_in + i];
            }
        }
    }

    std::size_t const t_glob_id_out = t_id * 8;
    
    if(left == 0) [[likely]]
    {
        float4 w0;
        w0.x = t_local_A.x;
        w0.y = t_local_B.x;
        w0.z = t_local_A.y;
        w0.w = t_local_B.y;
        *(float4*)&output[t_glob_id_out] = w0;

        float4 w1;
        w1.x = t_local_A.z;
        w1.y = t_local_B.z;
        w1.z = t_local_A.w;
        w1.w = t_local_B.w;
        *(float4*)&output[t_glob_id_out + 4] = w1;
    }
    else
    {
        #pragma unroll
        for(int i = 0; i < 4; ++i)
        {
            if(i < left)
            {
                output[t_glob_id_out + i*2] = ((float*)&t_local_A)[i];
                output[t_glob_id_out + i*2 + 1] = ((float*)&t_local_B)[i];
            }
        }
    }
}

// A, B, output are device pointers (i.e. pointers to memory on the GPU)
extern "C" void solve(const float* A, const float* B, float* output, int N) {
    int threadsPerBlock = 256;
    int blocksPerGrid = (N + threadsPerBlock * 4 - 1) / (threadsPerBlock * 4);

    auto start = std::chrono::high_resolution_clock::now();
    interleave_kernel<<<blocksPerGrid, threadsPerBlock>>>(A, B, output, N);
    cudaDeviceSynchronize();
    auto end = std::chrono::high_resolution_clock::now();

    auto duration = std::chrono::duration<float, std::milli>(end-start);
    std::cout << "interleave kernel duration: " << duration.count() << "ms\n";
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

#define LEN 1028
int main()
{
    std::vector<float> host_A(LEN);
    std::vector<float> host_B(LEN);
    randomizer(host_A.data(), LEN);
    randomizer(host_B.data(), LEN);

    float *gpu_A;
    float *gpu_B;
    float *gpu_output;
    cudaMalloc(&gpu_A, sizeof(float) * LEN);
    cudaMalloc(&gpu_B, sizeof(float) * LEN);
    cudaMemcpy(gpu_A, host_A.data(), sizeof(float) * LEN, cudaMemcpyHostToDevice);
    cudaMemcpy(gpu_B, host_B.data(), sizeof(float) * LEN, cudaMemcpyHostToDevice);

    cudaMalloc(&gpu_output, sizeof(float) * LEN * 2);

    solve(gpu_A, gpu_B, gpu_output, LEN);

    std::vector<float> host_gpu_res(LEN * 2);
    cudaMemcpy(host_gpu_res.data(), gpu_output, sizeof(float) * LEN * 2, cudaMemcpyDeviceToHost);

    std::vector<float> host_res(LEN * 2);
    for(std::size_t i = 0; i < LEN; ++i)
    {
        host_res[i*2] = host_A[i];
        host_res[i*2+1] = host_B[i];
    }

    for(int i = 0; i < LEN * 2; ++i)
    {
        if(host_res[i] != host_gpu_res[i])
        {
            std::cout << "Error at idx: " << i << "\n"
            << "host: " << host_res[i] << " gpu: " << host_gpu_res[i] << ".";
            std::exit(1);
        }
    }
    std::cout << "interleave array verified.\n";

    cudaFree(gpu_output);
    cudaFree(gpu_B);
    cudaFree(gpu_A);
    return 0;
}