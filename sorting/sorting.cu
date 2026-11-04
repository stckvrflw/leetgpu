/*
Name: Petrus E. Manurung
gh: stckvrflw
MIT License
*/

#include <chrono>
#include <random>
#include <cstdio>
#include <vector>
#include <unordered_map>
#include <queue>
#include <execution> // compile with -ltbb

#include <cstdint>
#include <cuda_runtime.h>
#include <cooperative_groups.h>
#include <cooperative_groups/scan.h>
#include <cub/block/block_merge_sort.cuh>
#include <cub/cub.cuh>

namespace cg = cooperative_groups;


#define TCHUNK 4

__device__ __forceinline__ int load_coalesced(float *__restrict__ dst, float const *__restrict__ src, float const *const lim)
{ 
    int count = 0;

    #pragma unroll
    for(int i = 0; i < TCHUNK; ++i)
    {
        unsigned off = i * gridDim.x * blockDim.x;
        if(src + off < lim)
        {
            dst[i] = *(src + off);
            ++count;
        }
    }

    return count;
}

template<class V>
__device__ __forceinline__ int store_coalesced(V *__restrict__ dst, V const *__restrict__ src, V const *const lim, int count)
{
    int cnt = 0;

    #pragma unroll
    for(int i = 0; i < TCHUNK; ++i)
    {
        unsigned off = i * gridDim.x * blockDim.x;
        if(dst + off < lim && i < count)
        {
            *(dst + off) = src[i];
            ++cnt;
        }
    }

    return cnt;
}

__global__ void map_le_g(float const *__restrict__ arr, uint64_t *scan_off, unsigned l, unsigned r, float pivot)
{
    float t_priv[TCHUNK];
    uint64_t t_res[TCHUNK];

    unsigned t_glob_id = blockDim.x * blockIdx.x + threadIdx.x;
    int loaded = load_coalesced(t_priv, arr + l + t_glob_id, arr + r + 1);

    #pragma unroll
    for(int i = 0; i < TCHUNK; ++i)
    {
        if(i < loaded)
        {
            uint64_t tmp = 0;
            if(t_priv[i] <= pivot)
            {
                tmp |= 1;
            }
            else
            {
                tmp |= (uint64_t(1) << 32);
            }
            t_res[i] = tmp;
        }
    }

    unsigned const len = r-l+1;
    store_coalesced(scan_off + t_glob_id, t_res, scan_off + len, loaded);
}

__global__ static void gather(float const *__restrict__ arr, float *__restrict__ aux, uint64_t const *__restrict__ scan_off, unsigned l, unsigned r, float pivot)
{
    unsigned const N = r - l + 1;
    uint64_t const total = scan_off[N-1];
    uint32_t const glob_g_offset = total;

    unsigned t_glob_id = blockDim.x * blockIdx.x + threadIdx.x;
    if(t_glob_id > r) return;

    float t_priv[TCHUNK] {0.0f};
    uint64_t t_priv_map[TCHUNK] {0};
    int count = 0;

    #pragma unroll
    for(int i = 0; i < TCHUNK; ++i)
    {
        unsigned t_idx = t_glob_id + i * gridDim.x * blockDim.x;
        if(l + t_idx <= r)
        {
            t_priv[i] = arr[l + t_idx];
            t_priv_map[i] = scan_off[t_idx];
            ++count;
        }
    }

    #pragma unroll
    for(int i = 0; i < TCHUNK; ++i)
    {
        if(i < count)
        {
            if(t_priv[i] <= pivot)
            {
                uint32_t off = t_priv_map[i] - 1;
                aux[off] = t_priv[i];
            }
            else
            {
                uint32_t off = (t_priv_map[i] >> 32) - 1;
                aux[off + glob_g_offset] = t_priv[i];
            }
        }
    }
}


__launch_bounds__(1024)
__global__ static void sort_small(float const *__restrict__ arr, float *__restrict__ aux, unsigned l, unsigned r)
{
    __shared__ __align__(alignof(float4)) float shmem[1024 * TCHUNK];
    
    float t_priv[TCHUNK];
    #pragma unroll
    for (int i = 0; i < TCHUNK; ++i)
    {
        t_priv[i] = cuda::std::numeric_limits<float>::max();
    }

    unsigned t_glob_id = blockDim.x * blockIdx.x + threadIdx.x;
    int t_priv_count = load_coalesced(t_priv, arr + l + t_glob_id, arr + r + 1);
    __syncthreads();

    using BlockMergeSort = cub::BlockMergeSort<float, 1024, TCHUNK>;
    using TmpStorage = BlockMergeSort::TempStorage;

    __shared__ TmpStorage tmpstorage;
    BlockMergeSort(tmpstorage).Sort(t_priv, [](float a, float b){return a < b;});

    #pragma unroll
    for(int i = 0; i < TCHUNK; ++i)
    {
        shmem[threadIdx.x*TCHUNK+i] = t_priv[i];
    }
    __syncthreads();

    for(int i = threadIdx.x; i < r-l+1; i += blockDim.x)
    {
        aux[i] = shmem[i];
    }
}


#define LEN 1000000

struct job
{
    uint64_t *scan_off;
    float *aux;
    cudaStream_t stream;
    unsigned l;
    unsigned r;

    job() = default;

    job(unsigned l, unsigned r, uint64_t *scan_off, float *aux, cudaStream_t stream): l(l), r(r), scan_off(scan_off), aux(aux), stream(stream)
    {
    }
};

struct binary_op
{
    __device__ __forceinline__ uint64_t operator()(uint64_t a, uint64_t b)
    {
        uint32_t low = (uint32_t)a + (uint32_t)b;
        uint64_t high = (a >> 32) + (b >> 32);

        return (high << 32) | low;
    }
};

extern "C" void solve(float *arr, int N)
{
    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_int_distribution<int> dist(0, LEN);

    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    int nsm = prop.multiProcessorCount;
    
    std::vector<cudaStream_t> streams(nsm);
    for(cudaStream_t &stream: streams)
    {
        cudaStreamCreate(&stream);
    }
    int i_stream = 0;

    unsigned sorted = 0;
    std::queue<job> jobs;

    float *aux;
    uint64_t *scan_off;
    cudaMalloc(&aux, sizeof(float) * N);
    cudaMalloc(&scan_off, sizeof(uint64_t) * N);

    auto launch_job = [&](job &j)
    {
        int len = j.r-j.l+1;

        if(len <= 4096)
        {
            dim3 blocksiz {1024};
            dim3 gridSiz {1};
            sort_small<<<gridSiz, blocksiz, 0, j.stream>>>(arr, j.aux, j.l, j.r);
        }
        else
        {
            float pivot;
            unsigned p = dist(gen) % len;
            cudaMemcpyAsync(&pivot, &arr[j.l + p], sizeof(float), cudaMemcpyDeviceToHost, j.stream);

            dim3 blocksiz {512};
            dim3 gridsiz{(len+blocksiz.x*TCHUNK-1)/(blocksiz.x*TCHUNK)};
            map_le_g<<<gridsiz, blocksiz, 0, j.stream>>>(arr, j.scan_off, j.l, j.r, pivot);
            // gpu_inplace_prefix_sum(j.scan_off, len);

            void *d_temp_storage = nullptr;
            size_t temp_storage_bytes = 0;
            cub::DeviceScan::InclusiveScan(
            d_temp_storage, temp_storage_bytes,
            j.scan_off, j.scan_off, binary_op(), len, j.stream);

            // Allocate temporary storage for inclusive prefix scan
            cudaMallocAsync(&d_temp_storage, temp_storage_bytes, j.stream);

            // Run inclusive prefix min-scan
            cub::DeviceScan::InclusiveScan(
            d_temp_storage, temp_storage_bytes,
            j.scan_off, j.scan_off, binary_op(), len, j.stream);


            gather<<<gridsiz, blocksiz, 0, j.stream>>>(arr, j.aux, j.scan_off, j.l, j.r, pivot);
        }
    };

    auto post_process = [&](job &j)
    {
        int len = j.r-j.l+1;
        cudaMemcpy(arr + j.l, j.aux, sizeof(float) * len, cudaMemcpyDeviceToDevice);

        if(len <= 4096)
        {
            sorted += len;
        }
        else [[likely]]
        {
            uint64_t tmp;
            cudaMemcpy(&tmp, &j.scan_off[len-1], sizeof(uint64_t), cudaMemcpyDeviceToHost);

            unsigned p = tmp;

            if(j.l+p-1 - j.l + 1 > 0)
            {
            job newjob(j.l, j.l+p-1, scan_off + j.l, aux + j.l, streams[i_stream]); i_stream = (i_stream + 1) % nsm;
            jobs.push(newjob);
            launch_job(newjob);
            }

            if(j.r - (j.l+p) + 1 > 0)
            {
            job newjob(j.l+p, j.r, scan_off + j.l+p, aux +j.l+p, streams[i_stream]); i_stream = (i_stream + 1) % nsm;
            jobs.push(newjob);
            launch_job(newjob);
            }
        }
    };
    
    jobs.emplace(0, N-1, scan_off, aux, streams[i_stream]);
    launch_job(jobs.front());
    
    while(sorted < N)
    {
        cudaDeviceSynchronize();

        int currjobcount = jobs.size();
        while(currjobcount-- > 0)
        {
            job &curr = jobs.front();
            post_process(curr);
            jobs.pop();
        }
    }
    cudaDeviceSynchronize();

    cudaFree(scan_off);
    cudaFree(aux);
    for(cudaStream_t &stream: streams)
    {
        cudaStreamDestroy(stream);
    }
}

void randomize(float *arr, std::size_t len)
{
    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_real_distribution<float> dist(-10.0f, 10.0f);

    for(std::size_t i = 0; i < len; ++i)
    {
        arr[i] = dist(gen);
    }
}

void test_duplicate(std::vector<float> &gpu, std::vector<float> &host)
{
    std::unordered_map<float, int> um;
    for(auto f: host)
    {
        ++um[f];
    }

    int oota = 0;
    int dup = 0;
    for(auto f: gpu)
    {
        auto found = um.find(f);
        if(found == um.end())
        {
            ++oota;
        }
        else if(found->second <= 0)
        {
            ++dup;
        }
        else
        {
            found->second -= 1;
        }
    }

    if(oota != 0)
    {
        std::printf("oota: %d\n", oota);
    }
    if(dup != 0)
    {
        std::printf("dup: %d\n", dup);
    }
}

int main()
{
    std::vector<float> host_data(LEN);
    randomize(host_data.data(), LEN);

    float *gpu_data;
    unsigned gpu_le, gpu_g;
    float pivot;
    unsigned g_off;
    cudaMalloc(&gpu_data, sizeof(float) * LEN);
    cudaMemcpy(gpu_data, host_data.data(), sizeof(float) * LEN, cudaMemcpyHostToDevice);

    auto start = std::chrono::high_resolution_clock::now();
    solve(gpu_data, LEN);
    auto end = std::chrono::high_resolution_clock::now();

    auto dur = std::chrono::duration<float, std::milli>(end-start);
    std::printf("gpusort duration: %fms\n", dur.count());


    std::vector<float> gpu_res(LEN);
    cudaMemcpy(gpu_res.data(), gpu_data, sizeof(float) * LEN, cudaMemcpyDeviceToHost);

    test_duplicate(gpu_res, host_data);

    start = std::chrono::high_resolution_clock::now();
    std::sort(std::execution::seq, host_data.begin(), host_data.end());
    end = std::chrono::high_resolution_clock::now();

    dur = std::chrono::duration<float, std::milli>(end-start);
    std::printf("std::sort took: %fms\n", dur.count());


    // std::sort(gpu_res.begin(), gpu_res.end());

    for(int i = 0; i < LEN; ++i)
    {
        float host_f = host_data[i];
        float gpu_f = gpu_res[i];
        if(host_f != gpu_f)
        {
            std::printf("wrong at i: %d\n", i);
            std::exit(1);
        }
    }
    std::printf("sort verified.\n");

    cudaFree(gpu_data);
    return 0;
}