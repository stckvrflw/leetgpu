/*
Name: Petrus E. Manurung
MIT License
*/

#include <iostream>
#include <random>
#include <algorithm>

#include <cuda_runtime.h>
#include <cooperative_groups.h>
#include <cuda/atomic>

namespace cg = cooperative_groups;

__global__ void reduce_max(float const *__restrict__ in, float *__restrict__ out, int N, float const FLOAT_MIN)
{
    __shared__ cuda::atomic<float, cuda::thread_scope_block> block_max;

    if(threadIdx.x == 0) block_max.store(FLOAT_MIN, cuda::memory_order_relaxed);
    __syncthreads();

    std::size_t t_glob_id = (blockDim.x * blockIdx.x + threadIdx.x) * 8;

    float t_sum = FLOAT_MIN;
    auto do_vec4_chunk = [&t_sum](float4 const *__restrict__ in) __attribute__((always_inline))
    {
        float4 f = *in;
        t_sum = max(f.x, t_sum);
        t_sum = max(f.y, t_sum);
        t_sum = max(f.z, t_sum);
        t_sum = max(f.w, t_sum);
    };
    auto do_leftover_chunk = [&t_sum](int left, float const *__restrict__ in) __attribute__((always_inline))
    {
        #pragma unroll
        for(int i = 0; i < 3; ++i)
        {
            if(i < left)
            {
                t_sum = max(in[i], t_sum);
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

    t_sum = max(warp.shfl_down(t_sum, 16), t_sum);
    t_sum = max(warp.shfl_down(t_sum, 8), t_sum);
    t_sum = max(warp.shfl_down(t_sum, 4), t_sum);
    t_sum = max(warp.shfl_down(t_sum, 2), t_sum);
    t_sum = max(warp.shfl_down(t_sum, 1), t_sum);

    if(warp.thread_rank() == 0)
    {
        float old = block_max.load(cuda::memory_order_acquire);
        while(t_sum > old && !block_max.compare_exchange_weak(old, t_sum, cuda::memory_order_release, cuda::memory_order_relaxed));
    }

    block.sync();

    if(block.thread_rank() == 0)
    {
        cuda::atomic_ref<float, cuda::thread_scope_device> glob_max(*out);
        float old = glob_max.load(cuda::memory_order_acquire);
        while(block_max > old && !glob_max.compare_exchange_weak(old, block_max, cuda::memory_order_release, cuda::memory_order_relaxed));
    }
}

__global__ void reduce_expf_no_overflow(float *__restrict__ in, float *__restrict__ out, float const *__restrict__ max_val, int N)
{
    __shared__ float block_sum;

    if(threadIdx.x == 0) block_sum = 0.0f;
    __syncthreads();

    std::size_t t_glob_id = (blockDim.x * blockIdx.x + threadIdx.x) * 8;

    float t_sum = 0.0f;
    float const maxv = *max_val;
    auto do_vec4_chunk = [maxv, &t_sum](float4 *__restrict__ in) __attribute__((always_inline))
    {
        float4 f = *in;
        f.x = expf(f.x - maxv);
        f.y = expf(f.y - maxv);
        f.z = expf(f.z - maxv);
        f.w = expf(f.w - maxv);
        t_sum += f.x;
        t_sum += f.y;
        t_sum += f.z;
        t_sum += f.w;
        *in = f;
    };
    auto do_leftover_chunk = [maxv, &t_sum](int left, float *__restrict__ in) __attribute__((always_inline))
    {
        #pragma unroll
        for(int i = 0; i < 3; ++i)
        {
            if(i < left)
            {
                float tmp = expf(in[i] - maxv);
                t_sum += tmp;
                in[i] = tmp;
            }
        }
    };
    if(t_glob_id + 7 < N) [[likely]]
    {   
        #pragma unroll
        for(int i = 0; i < 2; ++i)
        {
            do_vec4_chunk((float4 *)&in[t_glob_id + i * 4]);
        }
    }
    else if(t_glob_id < N)
    {
        int left = N - t_glob_id;
        if(left >= 4)
        {
            do_vec4_chunk((float4 *)&in[t_glob_id]);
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

__global__ void softmax_kernel(float const *__restrict__ input, float *__restrict__ output, float const *__restrict__ sum_expf, int N) 
{
    std::size_t t_glob_id = (blockDim.x * blockIdx.x + threadIdx.x) * 8;
    if(t_glob_id >= N) return;

    float const sum_exp = *sum_expf;
    auto do_vec4_chunk = [sum_exp](float4 const *__restrict__ in, float4 *__restrict__ out) __attribute__((always_inline))
    {
        float4 f = *in;
        f.x /= sum_exp;
        f.y /= sum_exp;
        f.z /= sum_exp;
        f.w /= sum_exp;
        *out = f;
    };
    auto do_leftover_chunk = [sum_exp](int left, float const *__restrict__ in, float *__restrict__ out) __attribute__((always_inline))
    {
        #pragma unroll
        for(int i = 0; i < 3; ++i)
        {
            if(i < left)
            {
                out[i] = in[i] / sum_exp;
            }
        }
    };
    if(t_glob_id + 7 < N) [[likely]]
    {   
        #pragma unroll
        for(int i = 0; i < 2; ++i)
        {
            do_vec4_chunk((float4 const*)&input[t_glob_id + i * 4], (float4 *)&output[t_glob_id + i * 4]);
        }
    }
    else if(t_glob_id < N)
    {
        int left = N - t_glob_id;
        if(left >= 4)
        {
            do_vec4_chunk((float4 const*)&input[t_glob_id], (float4 *)&output[t_glob_id]);
            left -= 4;
            do_leftover_chunk(left, &input[t_glob_id + 4], &output[t_glob_id + 4]);
        }
        else
        {
            do_leftover_chunk(left, &input[t_glob_id], &output[t_glob_id]);
        }
    }
}

// input, output are device pointers
extern "C" void solve(const float* input, float* output, int N) 
{
    dim3 blockDim {256};
    int thread_chunk = 8;
    dim3 gridDim {(N + blockDim.x * thread_chunk - 1) / (blockDim.x * thread_chunk)};

    cudaStream_t streamA;
    cudaStreamCreate(&streamA);

    float float_min = std::numeric_limits<float>::min();
    float *max_val, *sum_expf, *input2;
    cudaMallocAsync(&max_val, sizeof(float), streamA);
    cudaMallocAsync(&sum_expf, sizeof(float), streamA);
    cudaMallocAsync(&input2, sizeof(float) * N, streamA);
    cudaMemcpyAsync(max_val, &float_min, sizeof(float), cudaMemcpyHostToDevice, streamA);
    cudaMemcpyAsync(input2, input, sizeof(float) * N, cudaMemcpyDeviceToDevice, streamA);
    reduce_max<<<gridDim, blockDim, 0, streamA>>>(input, max_val, N, float_min);
    reduce_expf_no_overflow<<<gridDim, blockDim, 0, streamA>>>(input2, sum_expf, max_val, N);
    softmax_kernel<<<gridDim, blockDim, 0, streamA>>>(input2, output, sum_expf, N);

    cudaFreeAsync(input2, streamA);
    cudaFreeAsync(sum_expf, streamA);
    cudaFreeAsync(max_val, streamA);
    cudaStreamSynchronize(streamA);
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

void host_softmax(std::vector<float> &out, std::vector<float> &in, int const N)
{
    float fmax = std::numeric_limits<float>::min();
    fmax = *std::max_element(in.begin(), in.end());

    std::vector<float> exps(N);
    for(int i = 0; i < N; ++i)
    {
        exps[i] = std::expf(in[i] - fmax);
    }

    float sum_exps = std::accumulate(exps.begin(), exps.end(), 0.0f);

    for(int i = 0; i < N; ++i)
    {
        out[i] = exps[i] / sum_exps;
    }
}

#define LEN 69420
int main()
{
    std::vector<float> host_arr(LEN);
    randomizer(host_arr.data(), LEN);

    float *gpu_arr, *gpu_res;
    cudaMalloc(&gpu_arr, sizeof(float) * LEN);
    cudaMemcpy(gpu_arr, host_arr.data(), sizeof(float) * LEN, cudaMemcpyHostToDevice);
    cudaMalloc(&gpu_res, sizeof(float) * LEN);
    solve(gpu_arr, gpu_res, LEN);

    std::vector<float> host_gpu_res(LEN);
    cudaMemcpy(host_gpu_res.data(), gpu_res, sizeof(float) * LEN, cudaMemcpyDeviceToHost);

    std::vector<float> host_res(LEN);
    host_softmax(host_res, host_arr, LEN);

    for(int i = 0; i < LEN; ++i)
    {
        if(std::abs(host_res[i] - host_gpu_res[i]) > 1e-5f)
        {
            std::cout << "Error:\n"
            << "host: " << host_res[i] << " gpu: " << host_gpu_res[i] << ".";
            std::exit(1);
        }
    }
    std::cout << "softmax verified.\n";

    cudaFree(gpu_res);
    cudaFree(gpu_arr);
    return 0;
}