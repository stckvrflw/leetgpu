/*
Name: Petrus E. Manurung
gh: stckvrflw
MIT License
*/

#include <random>
#include <iostream>

#include <cuda_runtime.h>

__launch_bounds__(512)
__global__ void histogram_kernel(int const *__restrict__ input, int *__restrict__ output, int const N, int const num_bins)
{
    extern __shared__ int block_bin[];
    std::size_t t_glob_id = (blockDim.x * blockIdx.x + threadIdx.x) * 4;

    for(unsigned i = threadIdx.x; i < num_bins; i += blockDim.x)
    {
        block_bin[i] = 0;
    }
    __syncthreads();

    auto do_atomic_add = [](int *addr, int n) __attribute__((always_inline))
    {
#ifdef __CUDACC_DEVICE_ATOMIC_BUILTINS__
        __nv_atomic_add(addr, n, __NV_ATOMIC_RELAXED, __NV_THREAD_SCOPE_BLOCK);
#else
        atomicAdd_block(addr, n);
#endif
    };
    
    while(t_glob_id + 3 < N)
    {
        int4 t_chunk = *(int4 const*)&input[t_glob_id];

        int streak = 1;
        int prev = t_chunk.x;

        #pragma unroll
        for(int i = 1; i < 4; ++i)
        {
            int curr = ((int*)&t_chunk)[i];
            if(curr != prev)
            {
                do_atomic_add(&block_bin[prev], streak);
                prev = curr;
                streak = 1;
            }
            else
            {
                ++streak;
            }
        }

        do_atomic_add(&block_bin[prev], streak);

        t_glob_id += (gridDim.x * blockDim.x * 4);
    }
    
    // leftover if any
    int left = N - t_glob_id;
    if(left)
    {
        #pragma unroll
        for(int i = 0; i < 3; ++i)
        {
            if(i < left)
            {
                do_atomic_add(&block_bin[input[t_glob_id + i]], 1);
            }
        }
    }

    __syncthreads();
    for(unsigned i = threadIdx.x; i < num_bins; i += blockDim.x)
    {
        int count = block_bin[i];
        if(count)
        {
#ifdef __CUDACC_DEVICE_ATOMIC_BUILTINS__
            __nv_atomic_add(&output[i], count, __NV_ATOMIC_RELAXED, __NV_THREAD_SCOPE_DEVICE);
#else
            atomicAdd(&output[i], count);
#endif
        }
    }
}

// input, histogram are device pointers
extern "C" void solve(const int* input, int* histogram, int N, int num_bins) 
{
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    unsigned n_sm = prop.multiProcessorCount;
    int max_blocks_per_sm = 0; 

    unsigned shmemsiz = sizeof(int) * num_bins;
    dim3 blockSiz {512};
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&max_blocks_per_sm, histogram_kernel, blockSiz.x, shmemsiz);
    dim3 gridSiz {n_sm * max_blocks_per_sm};
    
    histogram_kernel<<<gridSiz,blockSiz, shmemsiz>>>(input,histogram,N,num_bins);
    cudaDeviceSynchronize();

    auto success = cudaGetLastError();
    if(success != cudaSuccess)
    {
        std::cout << "kernel error.\n";
        std::exit(1);
    }
}

void randomizer(int *ptr, int len)
{
    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_int_distribution<int> dist(0, 255);

    for(int i = 0; i < len; ++i)
    {
        ptr[i] = dist(gen);
    }
}

#define LEN 50000000
#define NBINS 256
int main()
{
    std::vector<int> host_arr(LEN);
    randomizer(host_arr.data(), LEN);

    int *gpu_arr;
    int *gpu_output;
    cudaMalloc(&gpu_arr, sizeof(int) * LEN);
    cudaMemcpy(gpu_arr, host_arr.data(), sizeof(int) * LEN, cudaMemcpyHostToDevice);

    cudaMalloc(&gpu_output, sizeof(int) * NBINS);

    solve(gpu_arr, gpu_output, LEN, NBINS);

    std::vector<int> host_gpu_res(NBINS);
    cudaMemcpy(host_gpu_res.data(), gpu_output, sizeof(int) * NBINS, cudaMemcpyDeviceToHost);

    std::vector<int> host_res(NBINS, 0);
    for(std::size_t i = 0; i < LEN; ++i)
    {
        host_res[host_arr[i]] += 1;
    }

    for(int i = 0; i < NBINS; ++i)
    {
        if(host_res[i] != host_gpu_res[i])
        {
            std::cout << "Error at idx: " << i << "\n"
            << "host: " << host_res[i] << " gpu: " << host_gpu_res[i] << ".";
            std::exit(1);
        }
    }
    std::cout << "histogramming verified.\n";

    cudaFree(gpu_output);
    cudaFree(gpu_arr);
    return 0;
}