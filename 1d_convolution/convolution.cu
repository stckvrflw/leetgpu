/*
Name: Petrus E. Manurung
gh: stckvrflw
MIT License
*/

#include <iostream>
#include <random>
#include <memory>

#include <cuda_runtime.h>
#include <cooperative_groups.h>

namespace cg = cooperative_groups;


__global__ void convolution_1d_kernel
(
    float const *__restrict__ input, 
    float const *__restrict__ kernel, 
    float *__restrict__ output,
    int const input_size, 
    int const kernel_size, 
    int const shmem_siz, 
    int const output_size
) 
{
    extern __shared__ float shmem[];

    auto block = cg::this_thread_block();

    int block_start = blockIdx.x * blockDim.x;
    int input_glob_idx = block_start + threadIdx.x;
    int input_shm_idx = threadIdx.x;
    
    for(int i = input_glob_idx; i < input_glob_idx + shmem_siz;  i += blockDim.x)
    {
        bool is_within_bound = i >= 0 && i < input_size;
        
        shmem[input_shm_idx] = is_within_bound ? input[i]: 0.0f;
        input_shm_idx += blockDim.x;
    }
    block.sync();

    auto ldu = [](float const *addr) __attribute__((always_inline))
    {
        float f;
        asm volatile("ldu.global.f32 %0, [%1];" : "=f"(f) : "l"(reinterpret_cast<std::uintptr_t>(addr)) : "memory");
        return f;
    };

    float t_res = 0.0f;
    int t_idx = threadIdx.x;
    for(int j = 0; j < kernel_size; ++j)
    {
        if(t_idx < shmem_siz)
        {   
            float curr_k = ldu(&kernel[j]);
            float f = shmem[t_idx];

            t_res += curr_k * f;
            t_idx += 1;
        }
    }

    auto stcs = [](float *addr, float &f) __attribute__((always_inline))
    {
        asm volatile("st.global.cs.f32 [%0], %1;" : : "l"(reinterpret_cast<std::uintptr_t>(addr)), "f"(f) : "memory");
    };

    unsigned const outidx = block_start + threadIdx.x;
    if(outidx < output_size)
    stcs(&output[outidx], t_res);
}

// input, kernel, output are device pointers (i.e. pointers to memory on the GPU)
extern "C" void solve(const float* input, const float* kernel, float* output, int input_size,
                      int kernel_size) 
{
    int output_size = input_size - kernel_size + 1;
    int threadsPerBlock = 256;
    int blocksPerGrid = (output_size + threadsPerBlock - 1) / threadsPerBlock;

    int shmemsiz = threadsPerBlock + kernel_size;

    convolution_1d_kernel<<<blocksPerGrid, threadsPerBlock, sizeof(float) * shmemsiz>>>
    (input, kernel, output, input_size,kernel_size,shmemsiz, output_size);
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
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    for(int i = 0; i < len; ++i)
    {
        ptr[i] = dist(gen);
    }
}

void cpu_1d_convolution(float const *arr, float const *kernel, float *res, int nlen, int klen)
{
    int r = klen / 2;
    int curr = 0;
    for(int i = 0; i < (nlen - 2 *r); ++i)
    {
        res[i] = 0;

        for(int j = 0; j < klen; ++j)
        {
            res[i] += kernel[j] * arr[curr + j];
        }

        curr += 1;
    }
}

#define NLEN 1000006
#define KLEN 2047

static_assert(KLEN % 2 != 0, "kernel len must be an odd number.");

int main()
{
    std::unique_ptr<float[]> hostarr(new float[NLEN]);
    std::unique_ptr<float[]> hostkern(new float[KLEN]);

    randomizer(hostarr.get(), NLEN);
    randomizer(hostkern.get(), KLEN);

    int rad = KLEN / 2;

    // for(int i = 0; i < NLEN; ++i)
    // {
    //     std::cout << hostarr.get()[i] << " ";
    // }
    // std::cout << "\n";
    // for(int i = 0; i < KLEN; ++i)
    // {
    //     std::cout << hostkern.get()[i] << " ";
    // }
    // std::cout << "\n";

    std::unique_ptr<float[]> hostres(new float[NLEN - 2*rad]);
    std::unique_ptr<float[]> hostgpures(new float[NLEN - 2*rad]);

    float *gpuarr, *gpukern, *gpures;
    cudaMalloc(&gpuarr, sizeof(float) * NLEN);
    cudaMemcpy(gpuarr, hostarr.get(), sizeof(float) * NLEN, cudaMemcpyHostToDevice);

    cudaMalloc(&gpukern, sizeof(float) * KLEN);
    cudaMemcpy(gpukern, hostkern.get(), sizeof(float) * KLEN, cudaMemcpyHostToDevice);

    cudaMalloc(&gpures, sizeof(float) * (NLEN - 2 * rad));

    solve(gpuarr, gpukern, gpures, NLEN, KLEN);

    cudaMemcpy(hostgpures.get(), gpures, sizeof(float) * (NLEN - 2 *rad), cudaMemcpyDeviceToHost);

    cpu_1d_convolution(hostarr.get(), hostkern.get(), hostres.get(), NLEN, KLEN);

    for(int i = 0; i < (NLEN - 2 *rad); ++i)
    {
        if(std::abs(hostres.get()[i] - hostgpures.get()[i]) > 1e-3f)
        {
            std::cout << "Error at idx: " << i << "\n"
            << "host: " << hostres.get()[i] << " gpu: " << hostgpures.get()[i] << "\n.";
            std::exit(1);
        }
    }

    std::cout << "result verified.\n";

    cudaFree(gpures);
    cudaFree(gpukern);
    cudaFree(gpuarr);
}