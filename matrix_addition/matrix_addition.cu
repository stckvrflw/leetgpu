/*
Name: Petrus E. Manurung
MIT License
*/

#include <iostream>
#include <random>
#include <memory>

#include <cuda_runtime.h>
#include <cooperative_groups.h>

namespace cg = cooperative_groups;

__global__ void matrix_add(float const *__restrict__ A, float const *__restrict__ B, float *__restrict__ C, int N, int pitch) 
{
    std::size_t y = blockDim.y * blockIdx.y + threadIdx.y;
    std::size_t x = (blockDim.x * blockIdx.x + threadIdx.x) * 4;
    if(y >= N || x >= N) return;

    std::size_t global_id = y * pitch + x;
    
    float4 t_local_A = *reinterpret_cast<float4 const*>(&A[global_id]);
    float4 t_local_B = *reinterpret_cast<float4 const*>(&B[global_id]);
    float4 t_local_C;

    #pragma unroll
    for(int i = 0; i < 4; ++i)
    {
        ((float*)(&t_local_C))[i] = ((float*)(&t_local_A))[i] + ((float*)(&t_local_B))[i];
    }

    *reinterpret_cast<float4*>(&C[global_id]) = t_local_C;
}

// A, B, C are device pointers (i.e. pointers to memory on the GPU)
extern "C" void solve(const float* A, const float* B, float* C, int N) {
    dim3 threadsPerBlock {16, 16};
    dim3 blocksPerGrid {((unsigned)N + 16*4 - 1) / (16*4), ((unsigned)N + 16 - 1) / 16};
    std::cout << blocksPerGrid.x << " " << blocksPerGrid.y << "\n";
    
    float *pA, *pB, *pC;
    std::size_t pitchA, pitchB, pitchC;
    
    cudaMallocPitch(&pA, &pitchA, N *sizeof(float), N);
    cudaMallocPitch(&pB, &pitchB, N *sizeof(float), N);
    cudaMallocPitch(&pC, &pitchC, N *sizeof(float), N);
std::cout << "pitchC: " << pitchC / sizeof(float) << "\n";
    cudaMemcpy2D(pA, pitchA, A, sizeof(float) * N, sizeof(float) * N, N, cudaMemcpyDeviceToDevice);
    cudaMemcpy2D(pB, pitchB, B, sizeof(float) * N, sizeof(float) * N, N, cudaMemcpyDeviceToDevice);

    matrix_add<<<blocksPerGrid, threadsPerBlock>>>(pA, pB, pC, N, pitchC / sizeof(float));
    cudaDeviceSynchronize();

    auto success = cudaGetLastError();
    if(success != cudaSuccess)
    {
        std::cout << "kernel error.\n";
        std::exit(1);
    }

    cudaMemcpy2D(C, sizeof(float) * N, pC, pitchC, sizeof(float) * N, N, cudaMemcpyDeviceToHost);
    cudaFree(pC);
    cudaFree(pB);
    cudaFree(pA);
}

void randomize(float *ptr, int len)
{
    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    for(int i = 0; i < len; ++i)
    {
        ptr[i] = dist(gen);
    }
}

void cpu_add(float const *__restrict__ host_A, float const *__restrict__ host_B, float *__restrict__ host_C, int N)
{
    for(int i = 0; i < N; ++i)
    {
        for(int j = 0; j < N; ++j)
        {
            host_C[i*N+j] = host_A[i*N+j] + host_B[i*N+j];
        }
    }
}

#define N 555
int main()
{
    std::unique_ptr<float[]> host_A(new float[N*N]);
    std::unique_ptr<float[]> host_B(new float[N*N]);
    std::unique_ptr<float[]> host_C(new float[N*N]);
    randomize(host_A.get(), N*N);
    randomize(host_B.get(), N*N);

    float *dev_A;
    cudaMalloc(&dev_A, sizeof(float) * N * N);
    float *dev_B;
    cudaMalloc(&dev_B, sizeof(float) * N * N);
    float *dev_C;
    cudaMalloc(&dev_C, sizeof(float) * N * N);

    cudaMemcpy(dev_A, host_A.get(), sizeof(float) * N * N, cudaMemcpyHostToDevice);
    cudaMemcpy(dev_B, host_B.get(), sizeof(float) * N * N, cudaMemcpyHostToDevice);

    solve(dev_A, dev_B, dev_C, N);

    std::unique_ptr<float[]> host_gpu_C(new float[N*N]);
    cudaMemcpy(host_gpu_C.get(), dev_C, sizeof(float) * N * N, cudaMemcpyDeviceToHost);
    
    cpu_add(host_A.get(), host_B.get(), host_C.get(), N);

    for(int i = 0; i < N; ++i)
    {
        for(int j = 0; j < N; ++j)
        {
            if(host_gpu_C.get()[i*N+j] != host_C.get()[i*N+j])
            {
                std::cout << "Error at y: " << i << " j: " << j << "\n"
                << "host: " << host_C.get()[i*N+j] << " gpu: " << host_gpu_C.get()[i*N+j] << "\n";
                std::exit(1);
            }
        }
    }
    std::cout << "result verified\n";

    cudaFree(dev_C);
    cudaFree(dev_B);
    cudaFree(dev_A);
}