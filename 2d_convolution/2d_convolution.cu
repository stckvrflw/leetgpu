/*
Name: Petrus E. Manurung
gh: stckvrflw
MIT License
*/

#include <cstdint>
#include <random>
#include <iostream>
#include <chrono>

#include <cuda_runtime.h>

__global__ void convolution_2d
(
    float const *__restrict__ input,
    float const *__restrict__ kernel,
    float *__restrict__ output,
    int const iR, // input
    int const iC,
    int const kR, // kernel
    int const kC,
    int const oR, // output
    int const oC,
    int const shR, // shmem
    int const shC
)
{
    extern __shared__ float shmem[];
    
    std::size_t const t_glob_id_y = blockDim.y * blockIdx.y;
    std::size_t const t_glob_id_x = blockDim.x * blockIdx.x;

    int t_shmem_in_y = threadIdx.y;
    int t_shmem_in_x = threadIdx.x;

    if(((t_glob_id_y + t_shmem_in_y) >= iR) || ((t_glob_id_x + t_shmem_in_x) >= iC)) return;

    auto ldnc = [](float const *__restrict__ addr) __attribute__((always_inline))
    {
        float f;
        asm volatile("ld.global.cs.nc.f32 %0, [%1];" : "=f"(f) : "l"(reinterpret_cast<std::uintptr_t>(addr)) : "memory");
        return f;
    };

    for(int r = t_shmem_in_y; r < shR; r += blockDim.y)
    {
        for(int c = t_shmem_in_x; c < shC; c += blockDim.x)
        {
            std::size_t tr = t_glob_id_y + r;
            std::size_t tc = t_glob_id_x + c;

            // shmem[(r)*shC + (c)] = (tr < iR && tc < iC) ? input[tr * iC + tc] : 0.0f;
            shmem[r*shC + c] = (tr < iR && tc < iC) ? ldnc(&input[tr * iC + tc]) : 0.0f;
        }
    }
    __syncthreads();

    auto ldu = [](float const *__restrict__ addr) __attribute__((always_inline))
    {
        float f;
        asm volatile("ldu.global.f32 %0, [%1];" : "=f"(f) : "l"(reinterpret_cast<std::uintptr_t>(addr)) : "memory");
        return f;
    };

    std::size_t const t_glob_out_y = blockDim.y * blockIdx.y + threadIdx.y;
    std::size_t const t_glob_out_x = blockDim.x * blockIdx.x + threadIdx.x;
    if(t_glob_out_y >= oR || t_glob_out_x >= oC) return;

    float t_output = 0.0f;
    int t_shmem_start_y = t_shmem_in_y;
    int t_shmem_start_x = t_shmem_in_x;

    for(int kr = 0; kr < kR; ++kr)
    {
        for(int kc = 0; kc < kC; ++kc)
        {
            float curr_k = ldu(&kernel[kr * kC + kc]);

            t_output += curr_k * shmem[(t_shmem_start_y+kr)*shC + (t_shmem_start_x+kc)];
            // t_shmem_start_x += 1;
        }
        // t_shmem_start_y += 1;
        // t_shmem_start_x = t_shmem_in_x;
    }

    auto stcs = [](float *__restrict__ addr, float &f) __attribute__((always_inline))
    {
        asm volatile("st.global.cs.f32 [%0], %1;" : : "l"(reinterpret_cast<std::uintptr_t>(addr)), "f"(f) : "memory");
    };

    // output[t_glob_out_y*oC + t_glob_out_x] = t_output;
    stcs(&output[t_glob_out_y*oC + t_glob_out_x], t_output);
}

// input, kernel, output are device pointers
extern "C" void solve(const float* input, const float* kernel, float* output, int input_rows,
                      int input_cols, int kernel_rows, int kernel_cols) 
{
    int output_rows = input_rows - kernel_rows + 1; // output
    int output_cols = input_cols - kernel_cols + 1;

    dim3 blockSiz {16, 16};
    int constexpr thread_chunk_y = 1;
    int constexpr thread_chunk_x = 1;
    dim3 gridSiz {(output_cols + blockSiz.x * thread_chunk_x - 1) / (blockSiz.x * thread_chunk_x),
                    (output_rows + blockSiz.y * thread_chunk_y - 1) / (blockSiz.y * thread_chunk_y)};

    int shmem_rows = blockSiz.y + kernel_rows - 1;
    int shmem_cols = blockSiz.x + kernel_cols - 1;
    int shmem_siz = shmem_rows * (shmem_cols+1);
    std::cout << "shmem siz: " << shmem_siz << "\n";
    
    auto start = std::chrono::high_resolution_clock::now();
    convolution_2d<<<gridSiz, blockSiz, sizeof(float)*shmem_siz>>>
    (
        input, 
        kernel, 
        output, 
        input_rows,
        input_cols,
        kernel_rows,
        kernel_cols,
        output_rows,
        output_cols,
        shmem_rows,
        shmem_cols+1
    );
    cudaDeviceSynchronize();
    auto end = std::chrono::high_resolution_clock::now();

    auto dur = std::chrono::duration<float, std::milli>(end-start);
    std::cout << "2d convolution takes " << dur.count() << "ms.\n";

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

void host_convolution_2d
(
    std::vector<float> &in, 
    std::vector<float> &out, 
    std::vector<float> &kernel, 
    int inR, int inC, 
    int kernR, int kernC
)
{
    int outR = inR - kernR + 1;
    int outC = inC - kernC + 1;

    for(std::size_t i = 0; i < outR; ++i)
    {
        for(std::size_t j = 0; j < outC; ++j)
        {
            for(std::size_t r = 0; r < kernR; ++r)
            {
                for(std::size_t c = 0; c < kernC; ++c)
                {
                    out[i*outC+j] += kernel[r*kernC+c] * in[(i+r)*inC+(j+c)];
                }
            }
        }
    }
}


#define IR 2
#define IC 3
#define KR 1
#define KC 2

int main()
{
    std::size_t OR = IR-KR+1;
    std::size_t OC = IC-KC+1;

    std::vector<float> host_in(IR*IC);
    std::vector<float> host_kernel(KR*KC);
    randomizer(host_in.data(), IR*IC);
    randomizer(host_kernel.data(), KR*KC);

    float *gpu_in, *gpu_out, *gpu_kernel;
    cudaMalloc(&gpu_in, sizeof(float) * IR*IC);
    cudaMalloc(&gpu_out, sizeof(float) * OR*OC);
    cudaMalloc(&gpu_kernel, sizeof(float) * KR*KC);
    cudaMemcpy(gpu_in, host_in.data(), sizeof(float) * IR*IC, cudaMemcpyHostToDevice);
    cudaMemcpy(gpu_kernel, host_kernel.data(), sizeof(float) * KR*KC, cudaMemcpyHostToDevice);
    solve(gpu_in, gpu_kernel, gpu_out, IR, IC, KR, KC);

    std::vector<float> host_gpu_res(OR*OC);
    cudaMemcpy(host_gpu_res.data(), gpu_out, sizeof(float) * OR*OC, cudaMemcpyDeviceToHost);

    std::vector<float> host_res(OR*OC, 0.0f);
    host_convolution_2d(host_in, host_res, host_kernel, IR, IC, KR, KC);
    
    for(std::size_t i = 0; i < OR; ++i)
    {
        for(std::size_t j = 0; j < OC; ++j)
        {
            float cpu = host_res[i*OC + j];
            float gpu = host_gpu_res[i*OC + j];
            if(std::abs(cpu - gpu) > 1e-3f)
            {
                std::cout << "Error at i: " << i << " j: " << j << "\n"
                << "cpu: " << cpu << " gpu: " << gpu << ".\n";
                std::exit(1);
            }
        }
    }
    std::cout << "2d convolution verified.\n";

    cudaFree(gpu_kernel);
    cudaFree(gpu_out);
    cudaFree(gpu_in);

    return 0;
}
