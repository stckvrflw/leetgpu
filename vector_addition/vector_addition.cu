/*
Name: Petrus E. Manurung
MIT License
*/

#include <cuda_runtime.h>

__global__ void vector_add(const float*__restrict__ A, const float*__restrict__ B, float*__restrict__ C, int N) 
{
    // __shared__ blocks_temp_sum[8];
    // if(threadIdx.x < 8)
    // blocks_temp_sum[threadIdx.x] = 0.0f;


    int const block_offset = (blockIdx.x << 10);
    int const thread_offset = block_offset + (threadIdx.x << 2);
    if(thread_offset >= N) return;

    int leftover = N - thread_offset;
    
    float t_floats_A[4] = {0};
    float t_floats_B[4] = {0};

    if(leftover >= 4) [[likely]]
    {
        *reinterpret_cast<float4*>(&t_floats_A[0]) = *reinterpret_cast<float4 const*>(&A[thread_offset]);
        *reinterpret_cast<float4*>(&t_floats_B[0]) = *reinterpret_cast<float4 const*>(&B[thread_offset]);
    }
    else [[unlikely]]
    {
        switch(leftover)
        {
            case 3:
            *reinterpret_cast<float3*>(&t_floats_A[0]) = *reinterpret_cast<float3 const*>(&A[thread_offset]);
            *reinterpret_cast<float3*>(&t_floats_B[0]) = *reinterpret_cast<float3 const*>(&B[thread_offset]);
            break;
            case 2:
            *reinterpret_cast<float2*>(&t_floats_A[0]) = *reinterpret_cast<float2 const*>(&A[thread_offset]);
            *reinterpret_cast<float2*>(&t_floats_B[0]) = *reinterpret_cast<float2 const*>(&B[thread_offset]);
            break;
            case 1:
            t_floats_A[0] = A[thread_offset];
            t_floats_B[0] = B[thread_offset];
            break;
            default:
            __builtin_unreachable();
        }
    }
    // __syncthreads();

    float t_sum[4] = {0};
    #pragma unroll
    for(int i = 0; i < 4; ++i)
    {
        t_sum[i] += (t_floats_A[i] + t_floats_B[i]);
    }

    if(leftover >= 4) [[likely]]
    {
        *reinterpret_cast<float4*>(&C[thread_offset]) = *reinterpret_cast<float4*>(&t_sum[0]);
    }
    else [[unlikely]]
    {
        switch(leftover)
        {
            case 3:
            *reinterpret_cast<float3*>(&C[thread_offset]) = *reinterpret_cast<float3*>(&t_sum[0]);
            break;
            case 2:
            *reinterpret_cast<float2*>(&C[thread_offset]) = *reinterpret_cast<float2*>(&t_sum[0]);
            break;
            case 1:
            C[thread_offset] = t_sum[0];
            break;
            default:
            __builtin_unreachable();
        }
    }
}

// A, B, C are device pointers (i.e. pointers to memory on the GPU)
extern "C" void solve(const float* A, const float* B, float* C, int N) {
    int threadsPerBlock = 256;
    int blocksPerGrid = (N + threadsPerBlock - 1) / threadsPerBlock;

    vector_add<<<blocksPerGrid, threadsPerBlock>>>(A, B, C, N);
    cudaDeviceSynchronize();
}

