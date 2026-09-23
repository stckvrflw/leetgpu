/*
Name: Petrus E. Manurung
MIT License
*/

#include <iostream>
#include <random>
#include <memory>
#include <chrono>

#include <cuda_runtime.h>
#include <cstdint>
#include <cuda_fp16.h>
#include <cublas_v2.h>
#include <cooperative_groups.h>


namespace cg = cooperative_groups;


#define WARPSIZ 32

#define BLOCKDIM_Y 4
#define BLOCKDIM_X 32

#define WARP_PER_BLOCK 4

__launch_bounds__(BLOCKDIM_Y*BLOCKDIM_X)
__global__ void matrix_transpose_kernel
(
    float const *__restrict__ input,
    float *__restrict__ output, 
    std::size_t pitch_input,
    std::size_t pitch_output,
    int rows, 
    int cols
) 
{
    __shared__ __align__(alignof(float4)) float block_fshared[32][32];

    auto warp_transpose_8x8 = [](float &f0, float &f1) __attribute__((always_inline))
    {
        uint32_t &uf0 = *reinterpret_cast<uint32_t*>(&f0);
        uint32_t &uf1 = *reinterpret_cast<uint32_t*>(&f1);

        uint32_t u0 = __byte_perm(uf0, uf1, 0x4501u);
        uint32_t u1 = __byte_perm(uf0, uf1, 0x6723u);

        asm ("movmatrix.sync.aligned.m8n8.trans.b16 %0, %0;": "+r"(u0) : );
        asm ("movmatrix.sync.aligned.m8n8.trans.b16 %0, %0;": "+r"(u1) : );

        uf0 = __byte_perm(u0, u1, 0x4501u);
        uf1 = __byte_perm(u0, u1, 0x6723u);
    };

    auto block = cg::this_thread_block();
    auto warp = cg::tiled_partition<32>(block);

    unsigned const warp_intrablock_y = warp.meta_group_rank() / 2;
    unsigned const warp_intrablock_x = warp.meta_group_rank() % 2;

    unsigned const thread_intrawarp_y = warp.thread_rank() / 4;
    unsigned const thread_intrawarp_x = warp.thread_rank() % 4;

    float2 fthread_local;

    #pragma unroll
    for(int j = 0; j < 2; ++j)
    {
        #pragma unroll
        for(int i = 0; i < 2; ++i)
        {
            unsigned thread_shared_y = warp_intrablock_x * 8 + thread_intrawarp_y;
            unsigned thread_shared_x = warp_intrablock_y * 8 + thread_intrawarp_x * 2;

            unsigned const in_global_y = blockIdx.y * 32 + warp_intrablock_y * 8 + thread_intrawarp_y + j * 16;
            unsigned const in_global_x = blockIdx.x * 32 + warp_intrablock_x * 8 + thread_intrawarp_x * 2 + i * 16;

            fthread_local = *reinterpret_cast<float2 const*>(&input[in_global_y * pitch_input / sizeof(float) + in_global_x]);
            warp_transpose_8x8(fthread_local.x, fthread_local.y);
            
            int ii = i, jj = j;
            if(ii != jj) ii = j, jj = i;

            *reinterpret_cast<float2*>(&block_fshared[thread_shared_y + jj * 16][thread_shared_x + ii * 16]) = fthread_local;
        }
    }
    block.sync();

    unsigned thread_shared_x = (block.thread_rank() % 8) * 4;
    unsigned thread_shared_y = block.thread_rank() / 8;

    unsigned out_global_y = blockIdx.x * 32 + thread_shared_y;
    unsigned out_global_x = blockIdx.y * 32 + thread_shared_x;

    #pragma unroll
    for(int j = 0; j < 2; ++j)
    {
        // float4 tmp;
        // tmp.x = block_fshared[thread_shared_y + j * 16][thread_shared_x];
        // tmp.y = block_fshared[thread_shared_y + j * 16][thread_shared_x+1];
        // tmp.z = block_fshared[thread_shared_y + j * 16][thread_shared_x+2];
        // tmp.w = block_fshared[thread_shared_y + j * 16][thread_shared_x+3];

        *reinterpret_cast<float4*>(&output[(out_global_y + j * 16) * pitch_output / sizeof(float) + out_global_x]) 
        = 
        // tmp;
        *reinterpret_cast<float4*>(&block_fshared[thread_shared_y + j * 16][thread_shared_x]);
    }
}


// input, output are device pointers (i.e. pointers to memory on the GPU)
extern "C" void solve(float const *__restrict__ input, float *__restrict__ output, int rows, int cols) 
{
    dim3 threadsPerBlock(WARPSIZ, 4);
    unsigned per_block_y = 32;
    unsigned per_block_x = 32;
    dim3 blocksPerGrid((cols + per_block_x - 1) / per_block_x,
                       (rows + per_block_y - 1) / per_block_y);

    float *dev_input;
    std::size_t pitch_input;
    cudaMallocPitch(&dev_input, &pitch_input, cols * sizeof(float), rows);
    cudaMemcpy2D(dev_input, pitch_input, input, sizeof(float) * cols, cols * sizeof(float), rows, cudaMemcpyHostToDevice);

    float *dev_output;
    std::size_t pitch_output;
    cudaMallocPitch(&dev_output, &pitch_output, rows * sizeof(float), pitch_input / sizeof(float));
    
    auto start = std::chrono::high_resolution_clock::now();
    matrix_transpose_kernel<<<blocksPerGrid, threadsPerBlock>>>(dev_input, dev_output, pitch_input, pitch_output, rows, cols);
    cudaDeviceSynchronize();
    auto end = std::chrono::high_resolution_clock::now();

    auto duration = std::chrono::duration<float, std::milli>(end-start);
    std::cout << "kernel duration: " << duration.count() << "ms\n";

    cudaMemcpy2D(output, sizeof(float) * rows, dev_output, pitch_output, rows * sizeof(float), cols, cudaMemcpyDeviceToHost);

    cudaFree(dev_output);
    cudaFree(dev_input);
}

void cublas_transpose(float *out, float *in, int m, int n, int k)
{
    cublasHandle_t cublashandle;
    cublasCreate(&cublashandle);

    float alpha = 1.0f, beta=0.0f;
    cublasSgeam(cublashandle, CUBLAS_OP_T, CUBLAS_OP_T, n, m, &alpha, in, n, &beta, in, k, out, n);
    cudaDeviceSynchronize();
    cublasDestroy(cublashandle);
}

void cpu_transpose(float *out, float *in, int rows, int cols)
{
    for(int i = 0; i < cols; ++i)
    {
        for(int j = 0; j < rows; ++j)
        {
            out[i*rows+j] = in[j*cols+i];
        }
    }
}

#define ROW 6969
#define COL 7361

int main()
{
    std::unique_ptr<float> host_in(new float[ROW * COL]);
    std::unique_ptr<float> host_out(new float[COL * ROW]);

    float *in = host_in.get();
    float *out = host_out.get();

    std::random_device rd;
    std::mt19937 rng(rd());
    std::uniform_real_distribution<float> dist(0.0f, 1.0f);
    for(int r = 0; r < ROW; ++r)
    {
        for(int c = 0; c < COL; ++c)
        {
            in[r*COL+c] = dist(rng);
        }
    }
    
    solve(in, out, ROW, COL);

    // float *cublas_transposed;
    // cudaMallocManaged(&cublas_transposed, sizeof(float) * COL * ROW);
    // cublas_transpose(cublas_transposed, in, ROW, COL, COL);

    std::unique_ptr<float> cpu_res(new float[COL * ROW]);
    float *cpu_transposed = cpu_res.get();
    cpu_transpose(cpu_transposed, in, ROW, COL);

    for(int r = 0; r < COL; ++r)
    {
        for(int c = 0; c < ROW; ++c)
        {
            if(out[r*ROW+c] != cpu_transposed[r*ROW+c])
            {
                std::cout << "not same\n";
                goto DONE;
            }
        }
    }

    // for(int r = 0; r < ROW; ++r)
    // {
    //     for(int c = 0; c < COL; ++c)
    //     {
    //         std::cout << in[r*COL+c] << " ";
    //     }
    //     std::cout << "\n";
    // }

    // std::cout << "\n\n";

    // for(int r = 0; r < COL; ++r)
    // {
    //     for(int c = 0; c < ROW; ++c)
    //     {
    //         std::cout << out[r*ROW+c] << " ";
    //     }
    //     std::cout << "\n";
    // }

    // std::cout << "\n\n";

    // for(int r = 0; r < COL; ++r)
    // {
    //     for(int c = 0; c < ROW; ++c)
    //     {
    //         std::cout << cublas_transposed[r*ROW+c] << " ";
    //     }
    //     std::cout << "\n";
    // }

    std::cout << "transpose verified\n";
    
DONE:
//     cudaFree(cublas_transposed);
}