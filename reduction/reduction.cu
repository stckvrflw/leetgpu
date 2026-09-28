/*
Name: Petrus E. Manurung
MIT License
*/

#include <random>
#include <iostream>

#include <cuda_runtime.h>
#include <cooperative_groups.h>

namespace cg = cooperative_groups;

__global__ void reduce(float const *__restrict__ in, float *__restrict__ out, int N)
{
    __shared__ float block_sum;

    if(threadIdx.x == 0) block_sum = 0.0f;
    __syncthreads();

    std::size_t t_glob_id = (blockDim.x * blockIdx.x + threadIdx.x) * 8;

    float t_sum = 0.0f;
    auto do_vec4_chunk = [&t_sum](float4 const *__restrict__ in) __attribute__((always_inline))
    {
        float4 f = *in;
        t_sum += f.x;
        t_sum += f.y;
        t_sum += f.z;
        t_sum += f.w;
    };
    auto do_leftover_chunk = [&t_sum](int left, float const *__restrict__ in) __attribute__((always_inline))
    {
        #pragma unroll
        for(int i = 0; i < 3; ++i)
        {
            if(i < left)
            {
                t_sum += in[i];
            }
        }
    };
    if(t_glob_id + 7 < N) [[likely]]
    {   
        #pragma unroll
        for(int i = 0; i < 2; ++i)
        {
            do_vec4_chunk((float4 const*)&in[t_glob_id + i * 4]);
        }
    }
    else if(t_glob_id < N)
    {
        int left = N - t_glob_id;
        if(left >= 4)
        {
            do_vec4_chunk((float4 const*)&in[t_glob_id]);
            left -= 4;
            do_leftover_chunk(left, &in[t_glob_id + 4]);
        }
        else
        {
            do_leftover_chunk(left, &in[t_glob_id]);
        }
    }
    __syncwarp();

    auto block = cg::this_thread_block();
    auto warp = cg::tiled_partition<32>(block);

    t_sum += warp.shfl_down(t_sum, 16);
    t_sum += warp.shfl_down(t_sum, 8);
    t_sum += warp.shfl_down(t_sum, 4);
    t_sum += warp.shfl_down(t_sum, 2);
    t_sum += warp.shfl_down(t_sum, 1);

    if(warp.thread_rank() == 0)
    {
#ifdef __CUDACC_DEVICE_ATOMIC_BUILTINS__
        __nv_atomic_add(&block_sum, t_sum, __NV_ATOMIC_RELAXED, __NV_THREAD_SCOPE_BLOCK);
#else
        atomicAdd_block(&block_sum, t_sum);
#endif
    }

    block.sync();

    if(block.thread_rank() == 0)
    {
#ifdef __CUDACC_DEVICE_ATOMIC_BUILTINS__
        __nv_atomic_add(out, block_sum, __NV_ATOMIC_RELAXED, __NV_THREAD_SCOPE_DEVICE);
#else
        atomicAdd(out, block_sum);
#endif
    }
}

// input, output are device pointers
extern "C" void solve(const float* input, float* output, int N) 
{
    dim3 blockDim {256};
    int thread_chunk = 8;
    dim3 gridDim {(N + blockDim.x * thread_chunk - 1) / (blockDim.x * thread_chunk)};

    reduce<<<gridDim, blockDim>>>(input, output, N);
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
    std::uniform_real_distribution<float> dist(-1000.0f, 1000.0f);

    for(int i = 0; i < len; ++i)
    {
        ptr[i] = dist(gen);
    }
}

#define LEN 4
int main()
{
    std::vector<float> host_arr{-2.5, 1.5, -1.0, 2.0};
    // randomizer(host_arr.data(), LEN);


    float *gpu_arr, *gpu_res;
    cudaMalloc(&gpu_arr, sizeof(float) * LEN);
    cudaMemcpy(gpu_arr, host_arr.data(), sizeof(float) * LEN, cudaMemcpyHostToDevice);
    cudaMalloc(&gpu_res, sizeof(float));
    solve(gpu_arr, gpu_res, LEN);

    float host_gpu_res;
    cudaMemcpy(&host_gpu_res, gpu_res, sizeof(float), cudaMemcpyDeviceToHost);

    float cpu_sum = std::accumulate(host_arr.begin(), host_arr.end(), 0.0f);

    // if(std::abs(cpu_sum - host_gpu_res) > 1e-1f)
    {
        std::cout << "Error:\n"
        << "host: " << cpu_sum << " gpu: " << host_gpu_res << ".";
        std::exit(1);
    }
    std::cout << "reduce verified.\n";

    cudaFree(gpu_arr);
    return 0;
}