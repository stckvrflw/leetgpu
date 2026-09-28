/*
Name: Petrus E. Manurung
MIT License
*/

#include <random>
#include <iostream>

#include <cuda_runtime.h>

__global__ void rgb_to_grayscale_kernel(float const *__restrict__ input, float *__restrict__ output, int const N) 
{
    float constexpr GR = 0.299f;
    float constexpr GG = 0.587f;
    float constexpr GB = 0.114f;

    std::size_t const t_glob_id = (blockDim.x * blockIdx.x + threadIdx.x) * 4;
    std::size_t const t_glob_in = t_glob_id * 3;
    std::size_t const t_glob_out = t_glob_id;
    if(t_glob_out >= N) return;

    float4 gsums;
    if(t_glob_out + 3 < N)
    {
        #pragma unroll
        for(int i = 0; i < 4; ++i)
        {
            float3 &curr = *(float3*)&input[i*3+t_glob_in];
            float gsum = curr.x * GR + curr.y * GG + curr.z * GB;
            ((float*)&gsums)[i] = gsum;
        }

        *(float4*)&output[t_glob_out] = gsums;
    }
    else
    {

        int left = N - t_glob_out;

        #pragma unroll
        for(int i = 0; i < 3; ++i)
        {
            if(i < left)
            {
                float3 &curr = *(float3*)&input[i*3+t_glob_in];
                float gsum = curr.x * GR + curr.y * GG + curr.z * GB;
                ((float*)&gsums)[i] = gsum;
            }
        }

        #pragma unroll
        for(int i = 0; i < 3; ++i)
        {
            if(i < left)
            {
                output[t_glob_out + i] = ((float*)&gsums)[i];
            }
        }
    }
}

// input, output are device pointers
extern "C" void solve(const float* input, float* output, int width, int height) {
    int total_pixels = width * height;
    int threadsPerBlock = 256;
    int blocksPerGrid = (total_pixels + threadsPerBlock * 4 - 1) / (threadsPerBlock * 4);

    rgb_to_grayscale_kernel<<<blocksPerGrid, threadsPerBlock>>>(input, output, width * height);
    cudaDeviceSynchronize();
}

void randomizer(float *ptr, int len)
{
    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_real_distribution<float> dist(0.0f, 255.0f);

    for(int i = 0; i < len; ++i)
    {
        ptr[i] = dist(gen);
    }
}

#define W 2
#define H 2

int main()
{
    float constexpr GR = 0.299f;
    float constexpr GG = 0.587f;
    float constexpr GB = 0.114f;

    std::vector<float> host_in(W*H*3);
    randomizer(host_in.data(), W*H*3);

    float *gpu_in;
    float *gpu_out;
    cudaMalloc(&gpu_in, sizeof(float) * W * H * 3);
    cudaMemcpy(gpu_in, host_in.data(), sizeof(float) * W * H * 3, cudaMemcpyHostToDevice);
    cudaMalloc(&gpu_out, sizeof(float) * W * H);
    solve(gpu_in, gpu_out, W, H);

    std::vector<float> host_gpu_out(W*H);
    cudaMemcpy(host_gpu_out.data(), gpu_out, sizeof(float) * W * H, cudaMemcpyDeviceToHost);

    std::vector<float> host_out(W*H);
    for(int i = 0; i < W*H; ++i)
    {
        float tmp = 0.0f;

        tmp += host_in[i*3+0] * GR;
        tmp += host_in[i*3+1] * GG;
        tmp += host_in[i*3+2] * GB;

        host_out[i] = tmp;
    }

    for(int i = 0; i < W*H; ++i)
    {
        if(std::abs(host_out[i] - host_gpu_out[i]) > 1e-4f)
        {
            std::cout << "\nError at idx: " << i << "\n"
            << "host: " << host_out[i] << " device: " << host_gpu_out[i] << "\n.";
            std::exit(1);
        }
        
    }
    std::cout << "rgb to grayscale verified.\n";

    cudaFree(gpu_out);
    cudaFree(gpu_in);
    return 0;
}