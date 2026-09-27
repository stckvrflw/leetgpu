/*
Name: Petrus E. Manurung
MIT License
*/

#include <limits>
#include <random>
#include <iostream>


#include <cuda_runtime.h>

__host__ __device__ __attribute__((always_inline)) unsigned int fnv1a_hash(unsigned int input) 
{
    const unsigned int FNV_PRIME = 16777619;
    const unsigned int OFFSET_BASIS = 2166136261;

    unsigned int hash = OFFSET_BASIS;

    #pragma unroll
    for (int byte_pos = 0; byte_pos < 4; byte_pos++) {
        unsigned char byte = (input >> (byte_pos * 8)) & 0xFFu;
        hash = (hash ^ byte) * FNV_PRIME;
    }

    return hash;
}

__global__ void fnv1a_hash_kernel(int const *__restrict__ input, unsigned int *__restrict__ output, int N, int R) 
{
    auto do_hash_rounds = [R](int4 &i4) __attribute__((always_inline))
    {
        for(int j = 0; j < R; ++j)
        {
            i4.x = fnv1a_hash(i4.x);
            i4.y = fnv1a_hash(i4.y);
            i4.z = fnv1a_hash(i4.z);
            i4.w = fnv1a_hash(i4.w);
        }
    };

    std::size_t t_glob_id = (blockDim.x * blockIdx.x + threadIdx.x) * 8; 
    int4 t_local[2]; 

    if(t_glob_id + 7 < N) [[likely]]
    {
        t_local[0] = *(int4*)&input[t_glob_id];
        t_local[1] = *(int4*)&input[t_glob_id + 4];

        do_hash_rounds(t_local[0]);
        do_hash_rounds(t_local[1]);

        *(int4*)&output[t_glob_id] = t_local[0];
        *(int4*)&output[t_glob_id + 4] = t_local[1];
    }
    else
    {
        if(t_glob_id + 4 < N)
        {
            t_local[0] = *(int4*)&input[t_glob_id];
            do_hash_rounds(t_local[0]);

            *(int4*)&output[t_glob_id] = t_local[0];

            t_glob_id += 4;
            int left = N - t_glob_id;
            for(int j = 0; j < left; ++j)
            {
                int tmp = input[t_glob_id + j];
                for(int r = 0; r < R; ++r)
                {
                    tmp = fnv1a_hash(tmp);
                }
                output[t_glob_id + j] = tmp;
            }
        }
        else
        {
            int left = N - t_glob_id;
            for(int j = 0; j < left; ++j)
            {
                int tmp = input[t_glob_id + j];
                for(int r = 0; r < R; ++r)
                {
                    tmp = fnv1a_hash(tmp);
                }
                output[t_glob_id + j] = tmp;
            }
        }
    }
}

// input, output are device pointers (i.e. pointers to memory on the GPU)
extern "C" void solve(const int* input, unsigned int* output, int N, int R) {
    int threadsPerBlock = 256;
    int blocksPerGrid = (N + threadsPerBlock * 8 - 1) / (threadsPerBlock * 8);

    fnv1a_hash_kernel<<<blocksPerGrid, threadsPerBlock>>>(input, output, N, R);
    cudaDeviceSynchronize();
}

void randomizer(int *ptr, int len)
{
    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_int_distribution<int> dist(std::numeric_limits<int>::min(), std::numeric_limits<int>::max());

    for(int i = 0; i < len; ++i)
    {
        ptr[i] = dist(gen);
    }
}

#define LEN 3
#define R 2
int main()
{
    std::vector<int> host_arr(LEN);
    randomizer(host_arr.data(), LEN);


    int *gpu_arr;
    unsigned *gpu_output;
    cudaMalloc(&gpu_arr, sizeof(int) * LEN);
    cudaMemcpy(gpu_arr, host_arr.data(), sizeof(int) * LEN, cudaMemcpyHostToDevice);

    cudaMalloc(&gpu_output, sizeof(unsigned) * LEN);

    solve(gpu_arr, gpu_output, LEN, R);

    std::vector<unsigned> host_gpu_res(LEN);
    cudaMemcpy(host_gpu_res.data(), gpu_output, sizeof(unsigned) * LEN, cudaMemcpyDeviceToHost);

    std::vector<unsigned> host_res(LEN);
    for(std::size_t i = 0; i < LEN; ++i)
    {
        unsigned tmp = host_arr[i];
        for(int j = 0; j < R; ++j)
        {
            tmp = fnv1a_hash(tmp);
        }
        host_res[i] = tmp;
    }

    for(int i = 0; i < LEN; ++i)
    {
        if(host_res[i] != host_gpu_res[i])
        {
            std::cout << "Error at idx: " << i << "\n"
            << "host: " << host_res[i] << " gpu: " << host_gpu_res[i] << ".";
            std::exit(1);
        }
    }
    std::cout << "rainbow table verified.\n";

    cudaFree(gpu_output);
    cudaFree(gpu_arr);
    return 0;
}