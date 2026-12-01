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

int inline constexpr BLOCKSIZ = 1024;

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
    float pref_sum;
    STATE status;
};

}

template<int VECTOR_SIZE>
__launch_bounds__(BLOCKSIZ)
__global__ static void inclusive_scan_kernel
(
    float const *__restrict__ input, 
    float *__restrict__ output, 
    block_data *__restrict__ grid_segment_sum,
    int *__restrict__ grid_ticket,
    std::size_t N
)
{
    static_assert(VECTOR_SIZE % 4 == 0, "VECTOR_SIZE must be multiple of 4");

    __shared__ float block_shmem[32];
    __shared__ int block_id;
    __shared__ float lookback_sum;

    auto block = cg::this_thread_block();
    auto warp = cg::tiled_partition<32>(block);

    if(block.thread_rank() == 0)
    {
        lookback_sum = 0;
        block_id = atomicAdd(grid_ticket, 1);
    }
    block.sync();

    std::size_t t_glob_idx = (blockDim.x * block_id + threadIdx.x) * VECTOR_SIZE;

    float4 t_chunk[VECTOR_SIZE/4] = {0};
    if(t_glob_idx + VECTOR_SIZE-1 < N)
    {
        #pragma unroll
        for(int i = 0; i < VECTOR_SIZE-1; ++i)
        {
            t_chunk[i] = *(float4 const*)&input[t_glob_idx + i*4];
        }
    }
    else
    {
        int left = N - t_glob_idx;
        #pragma unroll
        for(int i = 0; i < VECTOR_SIZE-1; ++i)
        {
            if(i < left)
            {
                ((float*)t_chunk)[i] = input[t_glob_idx + i];
            }
        }
    }

    #pragma unroll
    for(int i = 1; i < VECTOR_SIZE; ++i)
    {
        ((float*)t_chunk)[i] += ((float*)t_chunk)[i-1];
    }

    float prev = ((float*)t_chunk)[VECTOR_SIZE-1];
    prev = cg::exclusive_scan(warp, prev, cg::plus<float>());
    if(warp.thread_rank() > 0)
    {
        #pragma unroll
        for(int i = 0; i < VECTOR_SIZE; ++i)
        {
            ((float*)t_chunk)[i] += prev;
        }
    }

    if(warp.thread_rank() == 31)
    {
        block_shmem[warp.meta_group_rank()] = ((float*)t_chunk)[VECTOR_SIZE-1];
    }
    block.sync();

    if(warp.meta_group_rank() == 0)
    {
        float tmp = block_shmem[warp.thread_rank()];
        tmp = cg::inclusive_scan(warp, tmp, cg::plus<float>());
        block_shmem[warp.thread_rank()] = tmp;
    }
    block.sync();

    if(block_id > 0 && block.thread_rank() == block.size() - 1)
    {
        block_data this_block_data{.pref_sum=((float*)t_chunk)[VECTOR_SIZE-1] + block_shmem[warp.meta_group_rank()-1],.status=STATE::AGGREGATE};
        // __nv_atomic_store(&grid_segment_sum[block_id], &this_block_data, __NV_ATOMIC_RELEASE, __NV_THREAD_SCOPE_DEVICE);
        cuda::atomic_ref<block_data, cuda::thread_scope_device> guarded_gsm(grid_segment_sum[block_id]);
        guarded_gsm.store(this_block_data, cuda::memory_order_release);
    }

    if(warp.meta_group_rank() > 0)
    {
        prev = block_shmem[warp.meta_group_rank()-1];
        #pragma unroll
        for(int i = 0; i < VECTOR_SIZE; ++i)
        {
            ((float*)t_chunk)[i] += prev;
        }
    }
    
    block.sync();

    if(block_id > 0)
    {
        if(warp.meta_group_rank() == 0)
        {
            int walk_back_idx = block_id - warp.thread_rank()-1;
            block_data prev_block_data {.pref_sum=0,.status=STATE::INVALID};
            float current_running_aggregate = 0.0f;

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
                    walk_back_idx -= 32;
                    prev_block_data.pref_sum = 0;
                    prev_block_data.status = STATE::INVALID;
                }
                else
                {
                    current_running_aggregate = cg::reduce(warp, current_running_aggregate, cg::plus<float>());
                    int prefix_founder = __ffs(found_PREFIX_mask) - 1;
                    float tmp = warp.thread_rank() < prefix_founder ? prev_block_data.pref_sum : 0;
                    current_running_aggregate += cg::reduce(warp, tmp, cg::plus<float>());
                    current_running_aggregate += warp.shfl(prev_block_data.pref_sum, prefix_founder);


                    if(warp.thread_rank() == 0)
                    {
                        lookback_sum = current_running_aggregate;
                    }
                    break;
                }
            }
        }
        block.sync();
    }

    if(block.thread_rank() == block.size() - 1)
    {
        block_data this_block_data{.pref_sum=((float*)t_chunk)[VECTOR_SIZE-1] + lookback_sum,.status=STATE::PREFIX};
        // __nv_atomic_store(&grid_segment_sum[block_id], &this_block_data, __NV_ATOMIC_RELEASE, __NV_THREAD_SCOPE_DEVICE);
        cuda::atomic_ref<block_data, cuda::thread_scope_device> guarded_gsm(grid_segment_sum[block_id]);
        guarded_gsm.store(this_block_data, cuda::memory_order_release);
    }

    prev = lookback_sum;
    #pragma unroll
    for(int i = 0; i < VECTOR_SIZE; ++i)
    {
        ((float*)t_chunk)[i] += prev;
    }

    if(t_glob_idx + VECTOR_SIZE-1 < N)
    {
        #pragma unroll
        for(int i = 0; i < VECTOR_SIZE/4; ++i)
        {
            *(float4*)&output[t_glob_idx + i*4] = t_chunk[i];
        }
    }
    else
    {
        int left = N - t_glob_idx;
        #pragma unroll
        for(int i = 0; i < VECTOR_SIZE-1; ++i)
        {
            if(i < left)
            {
                output[t_glob_idx + i] = ((float*)t_chunk)[i];
            }
        }
    }
}

// input, output are device pointers
extern "C" void solve(float const* input, float* output, int N) 
{
    // cudaMemcpy(output, input, sizeof(float) * N, cudaMemcpyDeviceToDevice);
    dim3 blockSiz{BLOCKSIZ};
    int constexpr t_chunk = 12;
    dim3 gridSiz{(N + blockSiz.x * t_chunk - 1) / (blockSiz.x * t_chunk) };

    block_data *grid_segment_sum;
    int gsm_siz = (N + blockSiz.x * t_chunk - 1) / (blockSiz.x * t_chunk);
    cudaMalloc(&grid_segment_sum, sizeof(block_data) * (gsm_siz));
    cudaMemset(grid_segment_sum, 0, sizeof(block_data) * (gsm_siz));

    int *grid_ticket;
    cudaMalloc(&grid_ticket, sizeof(int));
    cudaMemset(grid_ticket, 0, sizeof(int));

    auto start = std::chrono::high_resolution_clock::now();
    inclusive_scan_kernel<t_chunk><<<gridSiz, blockSiz>>>(input, output, grid_segment_sum, grid_ticket, N);
    cudaDeviceSynchronize();
    auto end = std::chrono::high_resolution_clock::now();
    
    auto success = cudaGetLastError();
    if(success != cudaSuccess)
    {
        std::cout << "decoupled lookback kernel error.\n";
        std::exit(1);
    }

    auto dur = std::chrono::duration<float, std::milli>(end-start);
    std::cout << "device scan takes " << dur.count() << "ms.\n";

    cudaFree(grid_ticket);
    cudaFree(grid_segment_sum);
}

void randomizer(float *ptr, std::size_t len)
{
    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_real_distribution<float> dist(-1000.0f, 1000.0f);

    for(std::size_t i = 0; i < len; ++i)
    {
        ptr[i] = dist(gen);
    }
}

#define LEN 250000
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
    auto start = std::chrono::high_resolution_clock::now();
    std::inclusive_scan(host_arr.begin(), host_arr.end(), host_res.begin());
    auto end = std::chrono::high_resolution_clock::now();

    auto dur = std::chrono::duration<float, std::milli>(end-start);
    std::cout << "host scan takes " << dur.count() << "ms.\n";

    for(std::size_t i = 0; i < LEN; ++i)
    {
        if(std::abs(host_res[i] - host_gpu_res[i]) > 5.0f)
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