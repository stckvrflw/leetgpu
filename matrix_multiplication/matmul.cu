/*
Name: Petrus E. Manurung
MIT License
*/

#include <cuda_runtime.h>

#include <iostream>
#include <vector>
#include <cmath>

#include <cuda/barrier>
#include <cublas_v2.h>
#include <curand.h>

#define BLOCKTILEDIM_Y 32
#define BLOCKTILEDIM_X 32

#define WARPTILEDIM_Y 16
#define WARPTILEDIM_X 16

#define BLOCKDIM_Y 4
#define BLOCKDIM_X 32

#define VACTOR 4

__launch_bounds__(BLOCKDIM_X*BLOCKDIM_Y)
__global__ void matrix_multiplication_kernel_mbarrier(const float*__restrict__ A, const float*__restrict__ B, float*__restrict__ C, int M, int N, int K) 
{
    __shared__ float a[2][BLOCKTILEDIM_Y][BLOCKTILEDIM_X];
    __shared__ float b[2][BLOCKTILEDIM_Y][BLOCKTILEDIM_X];
    
    int const block_start_y = blockIdx.y * BLOCKTILEDIM_Y;
    int const block_start_x = blockIdx.x * BLOCKTILEDIM_X;

    if(block_start_y >= M || block_start_x >= K) return;

    __shared__ __align__(8) unsigned long long bar;
    if(threadIdx.y == 0 && threadIdx.x == 0)
    {
        asm volatile("mbarrier.init.shared.b64 [%0], %1;" : :"r"((uint32_t)__cvta_generic_to_shared(&bar)) , "r"(BLOCKTILEDIM_Y*BLOCKTILEDIM_X) : "memory");
    }
    __syncthreads();

    auto cp_async = [](float *dst, float const *src, int limy, int limx, int y, int x) __attribute__((always_inline))
    {
        unsigned fill = y < limy && x < limx ? 4 : 0;
        asm volatile ("cp.async.ca.shared.global [%0], [%1], 4, %2;": :"r"((uint32_t)__cvta_generic_to_shared(dst)) , "l"((uintptr_t)src), "r"(fill) : "memory");
    };

    auto cp_async_arrive = [](auto *bar) __attribute__((always_inline))
    {
        asm volatile ("cp.async.mbarrier.arrive.shared.b64 [%0];" : : "r"((uint32_t)__cvta_generic_to_shared(bar)) : "memory");
        
        unsigned long long token;
        asm volatile ("mbarrier.arrive.shared.b64 %0, [%1];": "=l"(token) : "l"(__cvta_generic_to_shared(bar)) : "memory");

        return token;
    };

    auto cp_async_wait = [](auto *bar, auto &&token) __attribute__((always_inline))
    {
        asm volatile 
        (
            "{\n\t"
            ".reg .pred p;\n\t"
            "spinlock:\n\t"
            "mbarrier.test_wait.shared::cta.b64 p, [%0], %1;\n\t"
            "@!p bra spinlock;\n\t"
            "}"
            : : "r"((uint32_t)__cvta_generic_to_shared(bar)), "l"(token) : "memory"
        );
    };
    
    int athread_y = block_start_y + threadIdx.y;
    int athread_x = threadIdx.x;
    int bthread_y = threadIdx.y;
    int bthread_x = block_start_x + threadIdx.x;

    int cthread = -1;

    float c = 0.0f;
    int stage = 0;

    cp_async(&a[stage][threadIdx.y][threadIdx.x], &A[athread_y * N + athread_x], M, N, athread_y, athread_x);
    cp_async(&b[stage][threadIdx.y][threadIdx.x], &B[bthread_y * K + bthread_x], N, K, bthread_y, bthread_x);

    auto token = cp_async_arrive(&bar);
    stage = (stage + 1) & 1;
    athread_x += BLOCKTILEDIM_X;
    bthread_y += BLOCKTILEDIM_Y;

    int const cthread_y = block_start_y + threadIdx.y;
    int const cthread_x = block_start_x + threadIdx.x;
    cthread = cthread_y * K + cthread_x;

    int N_roundup = ((N - 1 + BLOCKTILEDIM_X) / BLOCKTILEDIM_X);
    cp_async_wait(&bar, std::move(token));

    for(int n = 1; n < N_roundup; ++n)
    {
        cp_async(&a[stage][threadIdx.y][threadIdx.x], &A[athread_y * N + athread_x], M, N, athread_y, athread_x);
        cp_async(&b[stage][threadIdx.y][threadIdx.x], &B[bthread_y * K + bthread_x], N, K, bthread_y, bthread_x);
        auto token = cp_async_arrive(&bar);

        stage = (stage + 1) & 1;
        athread_x += BLOCKTILEDIM_X;
        bthread_y += BLOCKTILEDIM_Y;

        #pragma unroll
        for(int i = 0; i < BLOCKTILEDIM_X; ++i)
        c += a[stage][threadIdx.y][i] * b[stage][i][threadIdx.x];
        __syncthreads();

        cp_async_wait(&bar, std::move(token));
    }
    
    stage = (stage + 1) & 1;
    #pragma unroll
    for(int i = 0; i < BLOCKTILEDIM_X; ++i)
    c += a[stage][threadIdx.y][i] * b[stage][i][threadIdx.x];

    if(cthread_y < M && cthread_x < K) C[cthread] = c;
}

__launch_bounds__(BLOCKDIM_X*BLOCKDIM_Y)
__global__ void matrix_multiplication_kernel_cgroup(const float*__restrict__ A, const float*__restrict__ B, float*__restrict__ C, int M, int N, int K) 
{
    __shared__ float a[2][BLOCKTILEDIM_Y][BLOCKTILEDIM_X];
    __shared__ float b[2][BLOCKTILEDIM_Y][BLOCKTILEDIM_X];
    
    int const block_start_y = blockIdx.y * BLOCKTILEDIM_Y;
    int const block_start_x = blockIdx.x * BLOCKTILEDIM_X;

    if(block_start_y >= M || block_start_x >= K) return;

    auto cp_async = [](float *dst, float const *src, int limy, int limx, int y, int x) __attribute__((always_inline))
    {
        unsigned fill = y < limy && x < limx ? 4 : 0;
        asm volatile 
        (
            "cp.async.ca.shared.global [%0], [%1], 4, %2;" : :"r"((uint32_t)__cvta_generic_to_shared(dst)) , "l"((uintptr_t)src), "r"(fill) : "memory"
        );
    };

    auto cp_async_wait = []() __attribute__((always_inline))
    {
        asm volatile ("cp.async.wait_group 1;" : : : "memory");
        __syncthreads();
    };
    
    int athread_y = block_start_y + threadIdx.y;
    int athread_x = threadIdx.x;
    int bthread_y = threadIdx.y;
    int bthread_x = block_start_x + threadIdx.x;

    int cthread = -1;

    float c = 0.0f;
    int stage = 0;

    cp_async(&a[stage][threadIdx.y][threadIdx.x], &A[athread_y * N + athread_x], M, N, athread_y, athread_x);
    cp_async(&b[stage][threadIdx.y][threadIdx.x], &B[bthread_y * K + bthread_x], N, K, bthread_y, bthread_x);
    asm volatile ("cp.async.commit_group;" : : : "memory");

    stage = (stage + 1) & 1;
    athread_x += BLOCKTILEDIM_X;
    bthread_y += BLOCKTILEDIM_Y;

    int const cthread_y = block_start_y + threadIdx.y;
    int const cthread_x = block_start_x + threadIdx.x;
    cthread = cthread_y * K + cthread_x;

    int N_roundup = ((N - 1 + BLOCKTILEDIM_X) / BLOCKTILEDIM_X);

    cp_async(&a[stage][threadIdx.y][threadIdx.x], &A[athread_y * N + athread_x], M, N, athread_y, athread_x);
    cp_async(&b[stage][threadIdx.y][threadIdx.x], &B[bthread_y * K + bthread_x], N, K, bthread_y, bthread_x);
    asm volatile ("cp.async.commit_group;" : : : "memory");

    for(int n = 1; n < N_roundup; ++n)
    {
        stage = (stage + 1) & 1;
        athread_x += BLOCKTILEDIM_X;
        bthread_y += BLOCKTILEDIM_Y;

        cp_async_wait();

        #pragma unroll
        for(int i = 0; i < BLOCKTILEDIM_X; ++i)
        c += a[stage][threadIdx.y][i] * b[stage][i][threadIdx.x];
        __syncthreads();

        cp_async(&a[stage][threadIdx.y][threadIdx.x], &A[athread_y * N + athread_x], M, N, athread_y, athread_x);
        cp_async(&b[stage][threadIdx.y][threadIdx.x], &B[bthread_y * K + bthread_x], N, K, bthread_y, bthread_x);
        asm volatile ("cp.async.commit_group;" : : : "memory");
    }

    stage = (stage + 1) & 1;
    asm volatile ("cp.async.wait_group 0;" : : : "memory");
    __syncthreads();

    #pragma unroll
    for(int i = 0; i < BLOCKTILEDIM_X; ++i)
    c += a[stage][threadIdx.y][i] * b[stage][i][threadIdx.x];

    if(cthread_y < M && cthread_x < K) C[cthread] = c;
}

__launch_bounds__(BLOCKDIM_X*BLOCKDIM_Y)
__global__ void matrix_multiplication_kernel_cgroup_vectorized(const float*__restrict__ A, const float*__restrict__ B, float*__restrict__ C, int M, int N, int K) 
{
    __shared__ __align__(16) float a[2][BLOCKTILEDIM_Y][BLOCKTILEDIM_X+4];
    __shared__ __align__(16) float b[2][BLOCKTILEDIM_Y][BLOCKTILEDIM_X+4];
    // __shared__ __align__(8) uint64_t bar[2];
    
    int const block_start_y = blockIdx.y * BLOCKTILEDIM_Y;
    int const block_start_x = blockIdx.x * BLOCKTILEDIM_X;

    if(block_start_y >= M || block_start_x >= K) return;

    auto cp_async = [](float *dst, float const *src, int limy, int limx, int y, int x) __attribute__((always_inline))
    {
        unsigned remainder = (limx - x >= VACTOR ? VACTOR : limx - x) * sizeof(float);
        unsigned fill = y < limy && x < limx ? remainder : 0;
        asm volatile ("cp.async.cg.shared.global [%0], [%1], 16, %2;" : :"r"((uint32_t)__cvta_generic_to_shared(dst)) , "l"((uintptr_t)src), "r"(fill) : "memory");
    };

    auto cp_async_safe = [](float *dst, float const *src, int limy, int limx, int y, int x) __attribute__((always_inline))
    {
        int remainder = (limx - x >= VACTOR ? VACTOR : limx - x) * sizeof(float);
        int fill = y < limy && x < limx ? remainder : 0;

        int misalignment = (uintptr_t)src % alignof(float4);
        switch(misalignment)
        {
            case 0:
            asm volatile ("cp.async.cg.shared.global [%0], [%1], 16, %2;" : :"r"((uint32_t)__cvta_generic_to_shared(dst)) , "l"((uintptr_t)src), "r"(fill) : "memory");
            break;
            // case 8:
            // asm volatile ("cp.async.ca.shared.global [%0], [%1], 8, %2;" : :"r"((uint32_t)__cvta_generic_to_shared(dst)) , "l"((uintptr_t)src), "r"(fill) : "memory");
            // fill -= 2*sizeof(float);
            // asm volatile ("cp.async.ca.shared.global [%0], [%1], 8, %2;" : :"r"((uint32_t)__cvta_generic_to_shared(dst+2)) , "l"((uintptr_t)src), "r"(fill) : "memory");
            // break;
            // case 4:
            // case 12:
            // asm volatile ("cp.async.ca.shared.global [%0], [%1], 4, %2;" : :"r"((uint32_t)__cvta_generic_to_shared(dst)) , "l"((uintptr_t)src), "r"(fill) : "memory");
            // fill -= sizeof(float);
            // asm volatile ("cp.async.ca.shared.global [%0], [%1], 8, %2;" : :"r"((uint32_t)__cvta_generic_to_shared(dst+1)) , "l"((uintptr_t)src), "r"(fill) : "memory");
            // fill -= 2*sizeof(float);
            // asm volatile ("cp.async.ca.shared.global [%0], [%1], 4, %2;" : :"r"((uint32_t)__cvta_generic_to_shared(dst)) , "l"((uintptr_t)src), "r"(fill) : "memory");
            // break;
            default:
            #pragma unroll
            for(int n =0 ; n < 4; ++n)
            {
                asm volatile ("cp.async.ca.shared.global [%0], [%1], 4, %2;" : :"r"((uint32_t)__cvta_generic_to_shared(dst+n)) , "l"((uintptr_t)(src+n)), "r"(fill>0?4:0) : "memory");
                fill -= sizeof(float);
            }
        }
    };

    auto cp_async_commit = []() __attribute__((always_inline))
    {
        asm volatile("cp.async.commit_group;": : : "memory");
    };

    auto cp_async_wait = []() __attribute__((always_inline))
    {
        asm volatile ("cp.async.wait_group 1;" : : : "memory");
        __syncthreads();
    };

    auto cp_async_arrive = [](auto *bar) __attribute__((always_inline))
    {
        asm volatile ("cp.async.mbarrier.arrive.shared.b64 [%0];" : : "r"((uint32_t)__cvta_generic_to_shared(bar)) : "memory");
        asm volatile ("mbarrier.arrive.shared.b64 _, [%0];": : "l"(__cvta_generic_to_shared(bar)) : "memory");
    };

    auto cp_async_wait_parity = [](auto *bar, int &parity) __attribute__((always_inline))
    {
        asm volatile 
        (
            "{\n\t"
            ".reg .pred p;\n\t"
            "spinlock:\n\t"
            "mbarrier.test_wait.parity.shared.b64 p, [%0], %1;\n\t"
            "@!p bra spinlock;\n\t"
            "}"
            : : "r"((uint32_t)__cvta_generic_to_shared(bar)), "r"(parity) : "memory"
        );
    };


    int constexpr btid_rows = (BLOCKTILEDIM_Y/(BLOCKDIM_Y*BLOCKDIM_X/(BLOCKTILEDIM_X/VACTOR)));
    int constexpr btid_cols = VACTOR;
    int constexpr wtid_rows = (WARPTILEDIM_X/(32/(WARPTILEDIM_X/VACTOR)));
    int constexpr wtid_cols = VACTOR;

    int constexpr blocktiledim = BLOCKTILEDIM_X;
    int constexpr warptiledim  = WARPTILEDIM_X;

    int const btid = threadIdx.y * BLOCKDIM_X + threadIdx.x;
    int const btid_y = (btid / (blocktiledim/btid_cols)) * btid_rows;
    int const btid_x = (btid % (blocktiledim/btid_cols)) * btid_cols;

    int const wid = btid / 32;
    int const wtid = btid % 32;
    int wtid_y = wtid / (warptiledim/wtid_cols) * wtid_rows;
    int wtid_x = wtid % (warptiledim/wtid_cols) * wtid_cols;

    int const athread_y = block_start_y + btid_y;
    int athread_x = btid_x;
    int bthread_y = btid_y;
    int const bthread_x = block_start_x + btid_x;

    // if(btid < 2) 
    // asm volatile("mbarrier.init.shared.b64 [%0], %1;" : : "r"((uint32_t)__cvta_generic_to_shared(&bar[btid])), "r"(BLOCKDIM_Y*BLOCKDIM_X) : "memory");
    // __syncthreads();

    float t_c[wtid_rows][wtid_cols] = {0.0f};
    int parity[2] = {0};
    int stage_a = 0;
    int stage_b = 0;
    // int N_roundup = ((N - 1 + (BLOCKTILEDIM_X)) / (BLOCKTILEDIM_X));

    #pragma unroll
    for(int r = 0; r < btid_rows; ++r)
    {
        cp_async_safe(&a[stage_a][btid_y+r][btid_x], &A[(athread_y+r)*N + athread_x], M, N, athread_y+r, athread_x);
    }
    // cp_async_arrive(&bar[stage_a]);

    #pragma unroll
    for(int r = 0; r < btid_rows; ++r)
    {
        cp_async_safe(&b[stage_b][btid_y+r][btid_x], &B[(bthread_y+r)*K + bthread_x], N, K, bthread_y+r, bthread_x);
    }
    cp_async_commit();

    stage_a ^= 1;
    stage_b ^= 1;
    athread_x += BLOCKTILEDIM_X;
    bthread_y += BLOCKTILEDIM_Y;

    int constexpr wtile_n = BLOCKTILEDIM_Y/WARPTILEDIM_Y;
    // int constexpr wtile_y = BLOCKTILEDIM_Y/WARPTILEDIM_Y;
    // int constexpr wtile_x = BLOCKTILEDIM_X/WARPTILEDIM_X;
    int const wtile_offset_y = (wid / 2) * 16;
    int const wtile_offset_x = (wid % 2) * 16;
    
    for(int n = 0; n < N; n+=BLOCKTILEDIM_X) /*block tiling*/
    {
        #pragma unroll
        for(int r = 0; r < btid_rows; ++r)
        {
            cp_async_safe(&a[stage_a][btid_y+r][btid_x], &A[(athread_y+r)*N + athread_x], M, N, athread_y+r, athread_x);
        }
        // cp_async_arrive(&bar[stage_a]);

        stage_a ^= 1;
        athread_x += BLOCKTILEDIM_X;

        #pragma unroll
        for(int r = 0; r < btid_rows; ++r)
        {
            cp_async_safe(&b[stage_b][btid_y+r][btid_x], &B[(bthread_y+r)*K + bthread_x], N, K, bthread_y+r, bthread_x);
        }
        cp_async_commit();

        stage_b ^= 1;
        bthread_y += BLOCKTILEDIM_Y;
        
        // cp_async_wait_parity(&bar[stage_a], parity[stage_a]);
        // parity[stage_a] ^= 1;

        cp_async_wait();

        
        float t_a[wtid_rows][wtid_cols];
        float t_b[wtid_rows][wtid_cols];

        #pragma unroll /*warp tiling*/
        for(int wtile = 0; wtile < wtile_n; ++wtile)
        {
            #pragma unroll /*thread tiling*/
            for(int tn = 0; tn < warptiledim; tn+=wtid_cols)
            {
                #pragma unroll
                for(int ta = 0; ta < wtid_rows; ++ta)
                {
                    *reinterpret_cast<float4*>(&t_a[ta]) = *reinterpret_cast<float4*>(&a[stage_a][wtile_offset_y+wtid_y+ta][wtile*warptiledim+tn]);
                }

                #pragma unroll
                for(int tt = 0; tt < 2; ++tt)
                {
                    #pragma unroll
                    for(int ttt = 0; ttt < 2; ++ttt)
                    {
                        *reinterpret_cast<float4*>(&t_b[ttt]) = *reinterpret_cast<float4*>(&b[stage_b][wtile*warptiledim+tn+tt*2+ttt][wtile_offset_x+wtid_x]);
                    }

                    #pragma unroll
                    for(int tttt = 0; tttt < 2; ++tttt)
                    {
                        #pragma unroll
                        for(int tr = 0; tr < 2; ++tr)
                        {
                            #pragma unroll
                            for(int tc = 0; tc < 2; ++tc)
                            {
                                #pragma unroll
                                for(int tn = 0; tn < 2; ++tn)
                                {
                                    t_c[tr][tttt*2+tc] += t_a[tr][tt*2+tn] * t_b[tn][tttt*2+tc];
                                }
                            }
                        }
                    }
                }
            }
        }

        __syncthreads();
    }

    int const cthread_y = block_start_y + wtile_offset_y + wtid_y;
    int const cthread_x = block_start_x + wtile_offset_x + wtid_x;
    #pragma unroll
    for(int r = 0; r < wtid_rows; ++r)
    {
        int cthread = (cthread_y+r) * K + cthread_x;
        #pragma unroll
        for(int v = 0; v < 4; ++v)
        if(cthread_y+r<M && cthread_x+v<K) 
        __stcs(&C[cthread+v], t_c[r][v]);
    }
}

__global__ void matrix_multiplication_kernel_classic(const float*__restrict__ A, const float*__restrict__ B, float*__restrict__ C, int M, int N, int K) 
{
    __shared__ float a[BLOCKTILEDIM_Y][BLOCKTILEDIM_X];
    __shared__ float b[BLOCKTILEDIM_Y][BLOCKTILEDIM_X];
    
    int const block_start_y = blockIdx.y * BLOCKTILEDIM_Y;
    int const block_start_x = blockIdx.x * BLOCKTILEDIM_X;

    if(block_start_y >= M || block_start_x >= K) return;
    
    int athread_y = block_start_y + threadIdx.y;
    int athread_x = threadIdx.x;
    int bthread_y = threadIdx.y;
    int bthread_x = block_start_x + threadIdx.x;

    float c = 0.0f;

    int const cthread_y = block_start_y + threadIdx.y;
    int const cthread_x = block_start_x + threadIdx.x;
    int cthread = cthread_y * K + cthread_x;

    int N_roundup = ((N - 1 + BLOCKTILEDIM_X) / BLOCKTILEDIM_X);

    for(int n = 0; n < N_roundup; ++n)
    {
        a[threadIdx.y][threadIdx.x] = (athread_y < M && athread_x < N) ? A[athread_y * N + athread_x] : 0.0f;
        b[threadIdx.y][threadIdx.x] = (bthread_y < N && bthread_x < K) ? B[bthread_y * K + bthread_x] : 0.0f;

        __syncthreads();

        if(cthread_y < M && cthread_x < K)
        {
        #pragma unroll
        for(int i = 0; i < BLOCKTILEDIM_X; ++i)
        c += a[threadIdx.y][i] * b[i][threadIdx.x];
        }
        __syncthreads();

        athread_x += BLOCKTILEDIM_X;
        bthread_y += BLOCKTILEDIM_Y;
    }

    if(cthread_y < M && cthread_x < K) C[cthread] = c;
}

#define WARMUP 0
#define REPEAT 1

void do_matmul(float *dev_A, float *dev_B, float *dev_C, int M, int N, int K)
{
    cudaEvent_t start, end;
    cudaEventCreate(&start);
    cudaEventCreate(&end);

    cudaStream_t str;
    cudaStreamCreateWithFlags(&str, cudaStreamNonBlocking);

    dim3 threadsPerBlock(BLOCKDIM_X, BLOCKDIM_Y);
    dim3 blocksPerGrid((K + BLOCKTILEDIM_X - 1) / BLOCKTILEDIM_X,
                       (M + BLOCKTILEDIM_Y - 1) / BLOCKTILEDIM_Y);

    // int shmem = 2 * sizeof(float) * 2 * TILEDIM_Y * TILEDIM_X * DIM_SCALE;
    // cudaFuncSetAttribute(matrix_multiplication_kernel_cgroup_vectorized, cudaFuncAttributeMaxDynamicSharedMemorySize, shmem);
    float dur = 0.0f;
    for(int n = 0; n < WARMUP; ++n)
    {
        matrix_multiplication_kernel_cgroup_vectorized<<<blocksPerGrid, threadsPerBlock, 0, str>>>(dev_A, dev_B, dev_C, M, N, K);
    }
    cudaEventRecord(start, str);
    for(int n = 0; n < REPEAT; ++n)
    {
        matrix_multiplication_kernel_cgroup_vectorized<<<blocksPerGrid, threadsPerBlock, 0, str>>>(dev_A, dev_B, dev_C, M, N, K);
    }
    cudaEventRecord(end, str);
    // cudaDeviceSynchronize();
    cudaStreamSynchronize(str);

    cudaEventElapsedTime(&dur, start, end);
    dur /= REPEAT;
    double flops = 2.0 * N * M * K / (dur * 1e6);
    std::cout << "matmul took " << dur << "ms\n";
    std::cout << flops << "gflops\n\n";

    cudaEventDestroy(start);
    cudaEventDestroy(end);
    cudaStreamDestroy(str);
}

void do_matmul_classic(float *dev_A, float *dev_B, float *dev_C, int M, int N, int K)
{
    cudaEvent_t start, end;
    cudaEventCreate(&start);
    cudaEventCreate(&end);

    dim3 threadsPerBlock(BLOCKTILEDIM_X, BLOCKTILEDIM_Y);
    dim3 blocksPerGrid((K + threadsPerBlock.x - 1) / threadsPerBlock.x,
                       (M + threadsPerBlock.y - 1) / threadsPerBlock.y);

    // int shmem = 2 * sizeof(float) * 2 * TILEDIM_Y * TILEDIM_X * DIM_SCALE;
    // cudaFuncSetAttribute(matrix_multiplication_kernel_cgroup_vectorized, cudaFuncAttributeMaxDynamicSharedMemorySize, shmem);
    cudaEventRecord(start);
    matrix_multiplication_kernel_classic<<<blocksPerGrid, threadsPerBlock>>>(dev_A, dev_B, dev_C, M, N, K);
    cudaEventRecord(end);
    cudaDeviceSynchronize();

    float dur;
    cudaEventElapsedTime(&dur, start, end);
    double flops = 2.0 * N * M * K / (dur * 1e6);
    std::cout << "matmul took " << dur << "ms\n";
    std::cout << flops << "gflops\n\n";

    cudaEventDestroy(start);
    cudaEventDestroy(end);
}

void do_cublas(float *dev_A, float *dev_B, float *dev_C, int M, int N, int K, int ldA, int ldB, int ldC)
{
    cublasHandle_t cublasH;
    cudaStream_t cublasStream;

    cublasOperation_t transa = CUBLAS_OP_N;
    cublasOperation_t transb = CUBLAS_OP_N;

    cudaEvent_t start, end;
    cudaEventCreate(&start);
    cudaEventCreate(&end);

    float const alpha = 1.0f;
    float const beta = 0.0f;

    cublasCreate(&cublasH);
    cudaStreamCreateWithFlags(&cublasStream, cudaStreamNonBlocking);
    cublasSetStream(cublasH, cublasStream);

    for(int n = 0; n < WARMUP; ++n)
    {
        cublasSgemm(cublasH, transa, transb, N, M, K, &alpha, dev_B, N, dev_A, K,  &beta, dev_C, N);
    }
    float dur = 0.0f;
    cudaEventRecord(start, cublasStream);
    for(int n = 0; n < REPEAT; ++n)
    {
        cublasSgemm(cublasH, transa, transb, N, M, K, &alpha, dev_B, N, dev_A, K,  &beta, dev_C, N);
    }
    cudaEventRecord(end, cublasStream);
    cudaStreamSynchronize(cublasStream);

    cudaEventElapsedTime(&dur, start, end);
    dur /= REPEAT;
    double flops = 2.0 * N * M * K / (dur * 1e6);
    std::cout << "cuBLAS took " << dur << "ms\n";
    std::cout << flops << "gflops\n\n";

    cudaEventDestroy(start);
    cudaEventDestroy(end);

    cudaStreamDestroy(cublasStream);
    cublasDestroy(cublasH);
}

void init_curand(float *d_A, float *d_B, int lenA, int lenB, unsigned long long offset, unsigned long long seed, float mean, float stddev)
{
    curandGenerator_t gen;
    curandOrdering_t order = CURAND_ORDERING_PSEUDO_BEST;
    curandRngType_t rng = CURAND_RNG_PSEUDO_MT19937;
    cudaStream_t curandStream;

    cudaStreamCreateWithFlags(&curandStream, cudaStreamNonBlocking);

    curandCreateGenerator(&gen, rng);
    curandSetStream(gen, curandStream);
    curandSetGeneratorOffset(gen, offset);
    curandSetGeneratorOrdering(gen, order);
    curandSetPseudoRandomGeneratorSeed(gen, seed);
    curandGenerateNormal(gen, d_A, lenA, mean, stddev);
    curandGenerateNormal(gen, d_B, lenB, mean, stddev);

    cudaStreamSynchronize(curandStream);
    cudaStreamDestroy(curandStream);
    curandDestroyGenerator(gen);
}

// Constraints

//     1 ≤ M, N, K ≤ 8192
//     Performance is measured with M = 8192, N = 6144, K = 4096

// A, B, C are device pointers (i.e. pointers to memory on the GPU)
// extern "C" void solve(const float* A, const float* B, float* C, int M, int N, int K) {
//     dim3 threadsPerBlock(16, 16);
//     dim3 blocksPerGrid((K + threadsPerBlock.x - 1) / threadsPerBlock.x,
//                        (M + threadsPerBlock.y - 1) / threadsPerBlock.y);
    
//     matrix_multiplication_kernel<<<blocksPerGrid, threadsPerBlock>>>(A, B, C, M, N, K);
//     cudaDeviceSynchronize();
// }

int main()
{
    int constexpr M = 4096;
    int constexpr N = 4096;
    int constexpr K = 4096;

    std::vector<float> h_C_matmul(M*K), h_C_cublas(M*K);

    float *d_A, *d_B, *d_C_matmul, *d_C_cublas;
    cudaMalloc(&d_A, sizeof(float) * M * N);
    cudaMalloc(&d_B, sizeof(float) * N * K);
    cudaMalloc(&d_C_matmul, sizeof(float) * M * K);
    cudaMalloc(&d_C_cublas, sizeof(float) * M * K);

    unsigned long long offset = 0ULL;
    unsigned long long seed = 69420ULL;
    float mean = 0.0f;
    float stddev = -25.25f;
    init_curand(d_A, d_B, M*N, N*K, offset,seed, mean, stddev);
    // cudaMemset(d_A, 1, sizeof(float)*M*N);
    // cudaMemset(d_B, 1, sizeof(float)*N*K);

    do_matmul(d_A, d_B, d_C_matmul, M, N, K);
    cudaMemcpy(h_C_matmul.data(), d_C_matmul, sizeof(float) * M*K, cudaMemcpyDeviceToHost);

    int ldA = K;
    int ldB = N;
    int ldC = K;
    do_cublas(d_A,d_B,d_C_cublas,M,K,N,ldA,ldB,ldC);
    // do_matmul_classic(d_A, d_B, d_C_cublas, M, N, K);
    cudaMemcpy(h_C_cublas.data(), d_C_cublas, sizeof(float) * M*K, cudaMemcpyDeviceToHost);

    std::vector<float> h_A(M*N), h_B(N*K);
    cudaMemcpy(h_A.data(), d_A, sizeof(float)*M*N, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_B.data(), d_B, sizeof(float)*N*K, cudaMemcpyDeviceToHost);

    float err = 0;

    for(int i = 0; i < M; ++i)
    {
        for(int j = 0; j < K; ++j)
        {
            // bool cond = std::trunc(h_C_matmul[i*K+j]) != std::trunc(h_C_cublas[i*K+j]);
            // bool cond = std::abs(h_C_matmul[i*K+j]) - std::trunc(h_C_cublas[i*K+j]) >= 0.5f;
            // if(cond)
            // {
            //     std::cout << std::format("not same at row {} col {}.\n", i, j);
            //     std::cout << std::format("matmul[{},{}]={} ::: cublas[{},{}]={}\n", i,j, h_C_matmul[i*K+j], i,j, h_C_cublas[i*K+j]);

            //     std::cout << "\n";
            //     float cpusum = 0.0f;
            //     for(int k = 0; k < N; ++k)
            //     {
            //         cpusum += h_A[i*N+k] * h_B[k*K+j];
            //     }
            //     std::cout << "cpusum: " << cpusum << "\n";

            //     goto DONE;
            // }
            err += std::abs(h_C_matmul[i*K+j] - h_C_cublas[i*K+j]);
        }
    }

    err /= (M*K);
    // std::cout << "result verified.\n";
    std::cout << "Err: " << err << "\n";

DONE:
    // for(int r = 0; r < M; ++r)
    // {
    //     for(int c = 0; c < N; ++c)
    //     {
    //         std::cout << h_A[r*N + c] << " ";
    //     }
    //     std::cout << "\n";
    // }
    // std::cout << "\n";
    // for(int r = 0; r < N; ++r)
    // {
    //     for(int c = 0; c < K; ++c)
    //     {
    //         std::cout << h_B[r*K + c] << " ";
    //     }
    //     std::cout << "\n";
    // }

    cudaFree(d_C_cublas);
    cudaFree(d_C_matmul);
    cudaFree(d_B);
    cudaFree(d_A);
}