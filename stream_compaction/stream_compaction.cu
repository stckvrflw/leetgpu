/*
Name: Petrus E. Manurung
gh: stckvrflw
MIT License
*/

#include <chrono>
#include <random>
#include <iostream>


#include <cuda_runtime.h>
#include <cooperative_groups.h>
#include <cooperative_groups/scan.h>
#include <cooperative_groups/reduce.h>
#include <cuda/atomic>

namespace cg = cooperative_groups;

namespace
{

enum class STATE: int
{
    INVALID,
    PREFIX,
    AGGREGATE
};

struct block_data
{
    int pref_sum;
    STATE status;
};

}

__launch_bounds__(1024)
__global__ static void stream_compact
(
    float const *__restrict__ A,
    float *__restrict__ out,
    block_data *__restrict__ grid_segment_sum,
    int *__restrict__ grid_ticket,
    std::size_t N
)
{
    extern __shared__ __align__(alignof(int)) unsigned char dyn_shmem[];

    float *elem_buf = (float*)&dyn_shmem[0];
    int *block_shmem = (int*)&dyn_shmem[1024 * 16 * sizeof(float)];
    int *block_id = block_shmem + 32;
    int *lookback_sum = block_id + 1;

    auto block = cg::this_thread_block();
    auto warp = cg::tiled_partition<32>(block);

    if(block.thread_rank() == 0)
    {
        *lookback_sum = 0;
        *block_id = atomicAdd(grid_ticket, 1);
    }
    block.sync();

    std::size_t const t_glob_idx = (blockDim.x * *block_id + threadIdx.x) * 16;

    float4 t_chunk[4];
    int t_offset = 0;

    #pragma unroll
    for(int i = 0; i < 4; ++i)
    {
        t_chunk[i] = {0.0f,0.0f,0.0f,0.0f};
    }

    if(t_glob_idx + 15 < N)
    {
        #pragma unroll
        for(int i = 0; i < 4; ++i)
        {
            t_chunk[i] = *(float4 const*)&A[t_glob_idx + i*4];
            #pragma unroll
            for(int j = 0; j < 4; ++j)
            {
                t_offset += ((float*)t_chunk)[i*4+j] > 0.0f ? 1 : 0;
            }
        }
    }
    else
    {
        int left = N - t_glob_idx;
        #pragma unroll
        for(int i = 0; i < 15; ++i)
        {
            if(i < left)
            {
                ((float*)t_chunk)[i] = A[t_glob_idx + i];
                t_offset += ((float*)t_chunk)[i] > 0.0f ? 1 : 0; 
            }
        }
    }

    int prev = t_offset;
    prev = cg::inclusive_scan(warp, prev, cg::plus<int>());
    if(warp.thread_rank() == warp.size() - 1)
    {
        block_shmem[warp.meta_group_rank()] = prev;
    }
    t_offset = warp.shfl_up(prev, 1);

    if(warp.thread_rank() == 0)
    {
        t_offset = 0;
    }
    block.sync();

    if(warp.meta_group_rank() == 0)
    {
        int tmp = block_shmem[warp.thread_rank()];
        tmp = cg::inclusive_scan(warp, tmp, cg::plus<int>());
        block_shmem[warp.thread_rank()] = tmp;
    }
    block.sync();

    if(*block_id > 0 && block.thread_rank() == block.size() - 1)
    {
        block_data this_block_data{.pref_sum=block_shmem[warp.meta_group_rank()],.status=STATE::AGGREGATE};
        // __nv_atomic_store(&grid_segment_sum[block_id], &this_block_data, __NV_ATOMIC_RELEASE, __NV_THREAD_SCOPE_DEVICE);
        cuda::atomic_ref<block_data, cuda::thread_scope_device> guarded_gsm(grid_segment_sum[*block_id]);
        guarded_gsm.store(this_block_data, cuda::memory_order_release);
    }

    if(warp.meta_group_rank() > 0)
    {
        t_offset += block_shmem[warp.meta_group_rank()-1];
    }
    
    // block.sync();

    if(*block_id > 0 && warp.meta_group_rank() == warp.meta_group_size()-1)
    {
        int walk_back_idx = *block_id - warp.thread_rank()-1;
        block_data prev_block_data {.pref_sum=0,.status=STATE::INVALID};
        int current_running_aggregate = 0;

        while(true)
        {
            if(walk_back_idx >= 0)
            {
                do
                {
                    // __nv_atomic_load(&grid_segment_sum[block_id - walk_back_idx], &prev_block_data, __NV_ATOMIC_ACQUIRE, __NV_THREAD_SCOPE_DEVICE);
                    cuda::atomic_ref<block_data, cuda::thread_scope_device> guarded_gsm(grid_segment_sum[walk_back_idx]);
                    static_assert(guarded_gsm.is_always_lock_free);
                    prev_block_data = guarded_gsm.load(cuda::memory_order_acquire);
                }while(prev_block_data.status == STATE::INVALID);
            }
            // warp.sync();

            unsigned found_PREFIX_mask = warp.ballot(prev_block_data.status == STATE::PREFIX);
            if(found_PREFIX_mask == 0)
            {
                current_running_aggregate += prev_block_data.pref_sum;
            }
            else
            {
                current_running_aggregate = cg::reduce(warp, current_running_aggregate, cg::plus<int>());
                int prefix_founder = __ffs(found_PREFIX_mask) - 1;
                int tmp = warp.thread_rank() < prefix_founder ? prev_block_data.pref_sum : 0;
                current_running_aggregate += cg::reduce(warp, tmp, cg::plus<int>());
                current_running_aggregate += warp.shfl(prev_block_data.pref_sum, prefix_founder);

                if(warp.thread_rank() == warp.size()-1)
                {
                    *lookback_sum = current_running_aggregate;
                }
                break;
            }

            walk_back_idx -= 32;
            prev_block_data.pref_sum = 0;
            prev_block_data.status = STATE::INVALID;
        }
    }

    if(block.thread_rank() == block.size()-1)
    {
        block_data this_block_data{.pref_sum=block_shmem[warp.meta_group_size()-1] + *lookback_sum,.status=STATE::PREFIX};
        // __nv_atomic_store(&grid_segment_sum[block_id], &this_block_data, __NV_ATOMIC_RELEASE, __NV_THREAD_SCOPE_DEVICE);
        cuda::atomic_ref<block_data, cuda::thread_scope_device> guarded_gsm(grid_segment_sum[*block_id]);
        guarded_gsm.store(this_block_data, cuda::memory_order_release);
    }

    int t_start = t_offset;
    #pragma unroll
    for(int i = 0; i < 16; ++i)
    {
        float f = ((float*)t_chunk)[i];
        if(f > 0.0f)
        {
            elem_buf[t_start++] = f;
        }
    }
    block.sync();
    
    for(int i = threadIdx.x; i < block_shmem[warp.meta_group_size()-1]; i += blockDim.x)
    {
        out[*lookback_sum + i] = elem_buf[i];
    }
}

// A, out are device pointers
extern "C" void solve(const float* A, int N, float* out) 
{
    dim3 blockSiz{1024};
    int t_chunk = 16;
    dim3 gridSiz{(N + blockSiz.x * t_chunk - 1) / (blockSiz.x * t_chunk) };

    block_data *grid_segment_sum;
    int gsm_siz = (N + blockSiz.x * t_chunk - 1) / (blockSiz.x * t_chunk);
    cudaMalloc(&grid_segment_sum, sizeof(block_data) * (gsm_siz));
    cudaMemset(grid_segment_sum, 0, sizeof(block_data) * (gsm_siz));

    int *grid_ticket;
    cudaMalloc(&grid_ticket, sizeof(int));
    cudaMemset(grid_ticket, 0, sizeof(int));

    int const shmemsiz = (blockSiz.x * t_chunk + blockSiz.x / 32 + 1 + 1) * sizeof(int);
    cudaFuncSetAttribute(stream_compact, cudaFuncAttributeMaxDynamicSharedMemorySize, shmemsiz);
    if(cudaGetLastError() != cudaSuccess)
    {
        std::cout << "dynamic shmemsiz error: " << shmemsiz << " bytes.\n";
        std::exit(1);
    }

    auto start = std::chrono::high_resolution_clock::now();
    stream_compact<<<gridSiz, blockSiz, shmemsiz>>>(A, out, grid_segment_sum, grid_ticket, N);
    cudaDeviceSynchronize();
    block_data last_block_data;
    cudaMemcpy(&last_block_data, &grid_segment_sum[gsm_siz-1], sizeof(block_data), cudaMemcpyDeviceToHost);
    cudaMemset(&out[last_block_data.pref_sum], 0, sizeof(float) * (N - last_block_data.pref_sum));
    auto end = std::chrono::high_resolution_clock::now();
    
    auto success = cudaGetLastError();
    if(success != cudaSuccess)
    {
        std::cout << "compaction kernel error.\n";
        std::exit(1);
    }

    auto dur = std::chrono::duration<float, std::milli>(end-start);
    std::cout << "device stream compaction takes " << dur.count() << "ms.\n";
    std::printf("gpu nvalid: %d\n", last_block_data.pref_sum);

    cudaFree(grid_ticket);
    cudaFree(grid_segment_sum);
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

template<typename Iterator, class Cond>
int cpu_stream_compaction(Iterator a_begin, Iterator a_end, Iterator res, Cond pred)
{
    std::size_t len = a_end - a_begin;
    int num_valid = 0;

    for(; a_begin != a_end; ++a_begin)
    {
        if(pred(*a_begin))
        {
            *res++ = *a_begin;
            --len;
            ++num_valid;
        }
    }

    while(len > 0)
    {
        *res++ = 0.0f;
        --len;
    }

    return num_valid;
}

#define LEN 100000
int main()
{
    std::printf("LEN: %d\n", LEN);


    std::vector<float> host_arr(LEN);
    randomizer(host_arr.data(), LEN);

    float *gpu_arr, *gpu_res;
    cudaMalloc(&gpu_arr, sizeof(float) * LEN);
    cudaMalloc(&gpu_res, sizeof(float) * LEN);
    cudaMemcpy(gpu_arr, host_arr.data(), sizeof(float) * LEN, cudaMemcpyHostToDevice);

    solve(gpu_arr, LEN, gpu_res);

    std::vector<float> host_gpu_res(LEN);
    cudaMemcpy(host_gpu_res.data(), gpu_res, sizeof(float) * LEN, cudaMemcpyDeviceToHost);

    std::vector<float> host_res(LEN);
    auto start = std::chrono::high_resolution_clock::now();
    int n_cpu = cpu_stream_compaction(host_arr.begin(), host_arr.end(), host_res.begin(), [](float f){return f > 0.0f;});
    auto end = std::chrono::high_resolution_clock::now();

    auto dur = std::chrono::duration<float, std::milli>(end-start);
    std::cout << "host stream compaction takes " << dur.count() << "ms.\n";
    std::printf("cpu nvalid: %d\n", n_cpu);

    for(std::size_t i = 0; i < LEN; ++i)
    {
        if(std::abs(host_res[i] - host_gpu_res[i]) != 0)
        {
            std::cout << "Error at idx: " << i << "\n"
            << "host: " << host_res[i] << " device: " << host_gpu_res[i] << "\n";
            std::exit(1);
        }
    }
    std::cout << "stream compaction verified.\n";

    cudaFree(gpu_arr);
    cudaFree(gpu_res);
    return 0;
}