/*
Name: Petrus E. Manurung
gh: stckvrflw
MIT License
*/

#include <random>
#include <iostream>


#include <cuda_runtime.h>
#include <cooperative_groups.h>
#include <cooperative_groups/scan.h>

namespace cg = cooperative_groups;

__launch_bounds__(256)
__global__ static void inclusive_scan_kernel
(
    float const *__restrict__ input, 
    float *__restrict__ output, 
    float *__restrict__ block_segment_sum, 
    bool *__restrict__ block_segment_sum_flags,
    std::size_t N
)
{
    __shared__ float block_shmem[8];

    auto block = cg::this_thread_block();
    auto warp = cg::tiled_partition<32>(block);

    std::size_t t_glob_idx = (blockDim.x * blockIdx.x + threadIdx.x) * 4;

    float4 t_chunk {0.0f, 0.0f, 0.0f, 0.0f};
    if(t_glob_idx + 3 < N)
    {
        t_chunk = *(float4 const*)&input[t_glob_idx];
    }
    else
    {
        int left = N - t_glob_idx;
        #pragma unroll
        for(int i = 0; i < 3; ++i)
        {
            if(i < left)
            {
                ((float*)&t_chunk)[i] = input[t_glob_idx + i];
            }
        }
    }

    #pragma unroll
    for(int i = 1; i < 4; ++i)
    {
        ((float*)&t_chunk)[i] += ((float*)&t_chunk)[i-1];
    }

    float prev = t_chunk.w;
    prev = cg::exclusive_scan(warp, prev, cg::plus<float>());
    if(warp.thread_rank() > 0)
    {
        #pragma unroll
        for(int i = 0; i < 4; ++i)
        {
            ((float*)&t_chunk)[i] += prev;
        }
    }
    // __syncwarp();

    if(warp.thread_rank() == 31)
    {
        block_shmem[warp.meta_group_rank()] = t_chunk.w;
    }
    __syncthreads();

    if(warp.meta_group_rank() == 0)
    {
        if(warp.thread_rank() < 8)
        {
            auto curr_group = cg::coalesced_threads();
            float tmp = block_shmem[warp.thread_rank()];
            tmp = cg::exclusive_scan(curr_group, tmp, cg::plus<float>());
            block_shmem[warp.thread_rank()] = tmp;
        }
    }
    __syncthreads();

    if(warp.meta_group_rank() > 0)
    {
        prev = block_shmem[warp.meta_group_rank()];
        #pragma unroll
        for(int i = 0; i < 4; ++i)
        {
            ((float*)&t_chunk)[i] += prev;
        }
    }

    if(blockIdx.x == 0) [[unlikely]]
    {
        if(block.thread_rank() == blockDim.x-1)
        {
            block_segment_sum[blockIdx.x + 1] = t_chunk.w;
            // cuda::atomic_ref<bool, cuda::thread_scope_device> flag(block_segment_sum_flags[blockIdx.x + 1]);
            // flag.store(true, cuda::memory_order_release);
            __nv_atomic_store_n(&block_segment_sum_flags[blockIdx.x+1], true, __NV_ATOMIC_RELEASE, __NV_THREAD_SCOPE_DEVICE);
        }

        goto DONE;
    }

    if(block.thread_rank() == 0)
    {
        // cuda::atomic_ref<bool, cuda::thread_scope_device> flag(block_segment_sum_flags[blockIdx.x]);
        // while(!flag.load(cuda::memory_order_acquire));
        while(!__nv_atomic_load_n(&block_segment_sum_flags[blockIdx.x], __NV_ATOMIC_ACQUIRE, __NV_THREAD_SCOPE_DEVICE));

        block_shmem[0] = block_segment_sum[blockIdx.x];
    }
    __syncthreads();

    prev = block_shmem[0];
    #pragma unroll
    for(int i = 0; i < 4; ++i)
    {
        ((float*)&t_chunk)[i] += prev;
    }

DONE:
    if(t_glob_idx + 3 < N)
    {
        *(float4*)&output[t_glob_idx] = t_chunk;
    }
    else
    {
        int left = N - t_glob_idx;
        #pragma unroll
        for(int i = 0; i < 3; ++i)
        {
            if(i < left)
            {
                output[t_glob_idx + i] = ((float*)&t_chunk)[i];
            }
        }
    }

    if(blockIdx.x != 0 && block.thread_rank() == blockDim.x-1) [[likely]]
    {
        block_segment_sum[blockIdx.x + 1] = t_chunk.w;
        // cuda::atomic_ref<bool, cuda::thread_scope_device> flag(block_segment_sum_flags[blockIdx.x + 1]);
        // flag.store(true, cuda::memory_order_release);
        bool const st = true;
        __nv_atomic_store_n(&block_segment_sum_flags[blockIdx.x+1], true, __NV_ATOMIC_RELEASE, __NV_THREAD_SCOPE_DEVICE);
    }
}

#define SEGMENT_SIZ 1024
// input, output are device pointers
extern "C" void solve(float const* input, float* output, int N) 
{
    // cudaMemcpy(output, input, sizeof(float) * N, cudaMemcpyDeviceToDevice);
    dim3 blockSiz{256};
    int t_chunk = 4;
    dim3 gridSiz{(N + blockSiz.x * t_chunk - 1) / (blockSiz.x * t_chunk) };
    std::cout << "grid: " << gridSiz.x << " block: " << blockSiz.x << "\n";

    float *block_segment_sum;
    int bsm_siz = (N + SEGMENT_SIZ - 1) / (SEGMENT_SIZ);
    cudaMalloc(&block_segment_sum, sizeof(float) * bsm_siz);

    bool *block_segment_sum_flags;
    cudaMalloc(&block_segment_sum_flags, sizeof(bool) * bsm_siz);
    // even if there is no first write of 0, 0 is guaranteed as first load by PTX ISA
    // cudaMemset(block_segment_sum_flags, 0, sizeof(bool) * bsm_siz);

    inclusive_scan_kernel<<<gridSiz, blockSiz>>>(input, output, block_segment_sum, block_segment_sum_flags, N);
    cudaDeviceSynchronize();
    auto success = cudaGetLastError();
    if(success != cudaSuccess)
    {
        std::cout << "kernel error.\n";
        std::exit(1);
    }

    cudaFree(block_segment_sum_flags);
    cudaFree(block_segment_sum);
}

void randomizer(float *ptr, std::size_t len)
{
    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    for(std::size_t i = 0; i < len; ++i)
    {
        ptr[i] = dist(gen);
    }
}

#define LEN 69420
int main()
{
    std::vector<float> host_arr(LEN);
    randomizer(host_arr.data(), LEN);

    float *gpu_arr, *gpu_res;
    cudaMalloc(&gpu_arr, sizeof(float) * LEN);
    cudaMalloc(&gpu_res, sizeof(float) * LEN);
    cudaMemcpy(gpu_arr, host_arr.data(), sizeof(float) * LEN, cudaMemcpyHostToDevice);

    solve(gpu_arr, gpu_res, LEN);

    std::vector<float> host_gpu_res(LEN);
    cudaMemcpy(host_gpu_res.data(), gpu_res, sizeof(float) * LEN, cudaMemcpyDeviceToHost);

    std::vector<float> host_res(LEN);
    std::inclusive_scan(host_arr.begin(), host_arr.end(), host_res.begin());

    for(std::size_t i = 0; i < LEN; ++i)
    {
        if(std::abs(host_res[i] - host_gpu_res[i]) > 1.0f)
        {
            std::cout << "Error at idx: " << i << "\n"
            << "host: " << host_res[i] << " device: " << host_gpu_res[i] << "\n";
            std::exit(1);
        }
    }
    std::cout << "prefix sum verified.\n";

    cudaFree(gpu_arr);
    cudaFree(gpu_res);
    return 0;
}