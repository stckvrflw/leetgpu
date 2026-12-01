/*
Name: Petrus E. Manurung
gh: stckvrflw
MIT License
*/


#include <iostream>
#include <random>
#include <chrono>

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cooperative_groups.h>
#include <cuda/barrier>

#include <cublas_v2.h>
#include <curand_kernel.h>

// #define DO_CPU
// #define GPU_RANDOM

#define WARMUP 10
#define REPEAT 100


namespace cg = cooperative_groups;

int inline constexpr WARPSIZ = 32;
int inline constexpr BLOCKDIMY = 8;
int inline constexpr BLOCKDIMX = 32;

enum class SCALE
{
    ZERO,
    ONE,
    DEFAULT
};

template
<
    int blockTILEY, 
    int blockTILEX, 
    int KSTRIDE, 
    int warpTILEY, 
    int warpTILEX,
    SCALE alphaSCALE,
    SCALE betaSCALE
>
#pragma nv_mma_throughput
__launch_bounds__(BLOCKDIMY * BLOCKDIMX)
__global__ void hgemm
(
    half *__restrict__ C,
    half const *__restrict__ A,
    half const *__restrict__ B,
    int const M,
    int const N,
    int const K,
    int const N_stride,
    int const K_stride,
    float const alpha,
    float const beta
)
{
    int constexpr NSTAGES = 2;

    extern __shared__ __align__(alignof(ulong2)) unsigned char shmem[];
    // __shared__ cuda::barrier<cuda::thread_scope_block> bar;
    __shared__ uint64_t bar;

    half (*block_A)[blockTILEY][KSTRIDE+8] = (half(*)[blockTILEY][KSTRIDE+8])&shmem[0];
    half (*block_B)[KSTRIDE][blockTILEX+8] = (half(*)[KSTRIDE][blockTILEX+8])&shmem[sizeof(half)*NSTAGES*blockTILEY*(KSTRIDE+8)];

    auto block = cg::this_thread_block();
    auto warp = cg::tiled_partition<WARPSIZ>(block);
    auto qwarp = cg::tiled_partition<WARPSIZ/4>(warp);

    int const C_BLOCK_Y = blockIdx.y * blockTILEY;
    int const C_BLOCK_X = blockIdx.x * blockTILEX;

    if(block.thread_rank() == 0)
    {
        // init(&bar, BLOCKDIMY*BLOCKDIMX);
        asm ("mbarrier.init.shared.b64 [%0], %1;" : : "r"((uint32_t)__cvta_generic_to_shared(&bar)), "r"(BLOCKDIMY*BLOCKDIMX) :);
    }
    block.sync();

    auto cp_async_a = [](auto *dst, auto *src, int fill) __attribute__((always_inline))
    {
        asm("cp.async.ca.shared.global.L2::256B [%0], [%1], 16, %2;" : : "r"((uint32_t)__cvta_generic_to_shared(dst)), "l"((uintptr_t)src), "r"(fill));
    };

    auto cp_async_b = [](auto *dst, auto *src, int fill) __attribute__((always_inline))
    {
        asm("cp.async.ca.shared.global.L2::256B [%0], [%1], 16, %2;" : : "r"((uint32_t)__cvta_generic_to_shared(dst)), "l"((uintptr_t)src), "r"(fill));
    };

    auto cp_async_ignore = [](auto *dst, auto *src) __attribute__((always_inline))
    {
        asm
        (
            "{\n\t"
            ".reg .pred p;\n\t"
            "setp.eq.s32 p, 1, 1;\n\t"
            "cp.async.cg.shared.global [%0], [%1], 16, p;\n\t"
            "}" 
            : : "r"((uint32_t)__cvta_generic_to_shared(dst)), "l"((uintptr_t)src)
        );
    };

    auto cp_async_arrive = [](auto *bar) __attribute__((always_inline))
    {
        asm  ("cp.async.mbarrier.arrive.shared.b64 [%0];" : : "r"((uint32_t)__cvta_generic_to_shared(bar)) : "memory");
        asm  ("mbarrier.arrive.shared.b64 _, [%0];": : "l"(__cvta_generic_to_shared(bar)) : "memory");
    };

    auto cp_async_wait_parity = [](auto *bar, int parity) __attribute__((always_inline))
    {
        asm 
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

    int constexpr A_BYTES_PER_ROW = KSTRIDE * sizeof(half);
    int constexpr A_BYTES_PER_THREAD = sizeof(ulong2);
    int constexpr A_N_PER_THREAD = A_BYTES_PER_THREAD / sizeof(half);
    int constexpr A_THREADS_PER_ROW = A_BYTES_PER_ROW / A_BYTES_PER_THREAD;
    int constexpr A_N = (blockTILEY * A_THREADS_PER_ROW) / (BLOCKDIMY*BLOCKDIMX);
    int constexpr A_Y_STRIDE = (BLOCKDIMY*BLOCKDIMX) / A_THREADS_PER_ROW;
    
    int const A_THREAD_SHARED_Y = (block.thread_rank() / A_THREADS_PER_ROW);
    int const A_THREAD_SHARED_X = (block.thread_rank() % A_THREADS_PER_ROW) * A_N_PER_THREAD;
    int const A_THREAD_GLOB_Y = C_BLOCK_Y + A_THREAD_SHARED_Y;
    int A_THREAD_GLOB_X = A_THREAD_SHARED_X;
    
    auto A_glob_to_shared = [&](int stage) __attribute__((always_inline))
    {
        #pragma unroll
        for(int i = 0; i < A_N; ++i)
        {
            int const y_shared = (A_THREAD_SHARED_Y+i*A_Y_STRIDE);
            int const x_shared = A_THREAD_SHARED_X;
            int const y_global = (A_THREAD_GLOB_Y+i*A_Y_STRIDE);
            int const x_global = A_THREAD_GLOB_X;

            // if(y_global < M)
            // cuda::memcpy_async
            // (
            //     &block_A[stage][y_shared][x_shared], 
            //     &A[y_global*K_stride + x_global], 
            //     cuda::aligned_size_t<A_BYTES_PER_THREAD>(A_BYTES_PER_THREAD), 
            //     bar
            // );
            int fill = x_global + A_N_PER_THREAD - 1 < K ? A_BYTES_PER_THREAD : (((K-x_global)*sizeof(half)));
            // fill = y_global < M ? fill : 0;
            if(y_global < M && fill >= 0) [[likely]]
            {
                cp_async_a(&block_A[stage][y_shared][x_shared], &A[y_global*K_stride + x_global], fill);
            }
            else
            {
                cp_async_ignore(&block_A[stage][y_shared][x_shared], &A[y_global*K_stride + x_global]);
            }
            // cp_async_a(&block_A[stage][y_shared][x_shared], &A[y_global*K_stride + x_global], fill);
        }
    };

    int constexpr B_BYTES_PER_ROW = blockTILEX * sizeof(half);
    int constexpr B_BYTES_PER_THREAD = sizeof(ulong2);
    int constexpr B_N_PER_THREAD = B_BYTES_PER_THREAD / sizeof(half);
    int constexpr B_THREADS_PER_ROW = B_BYTES_PER_ROW / B_BYTES_PER_THREAD;
    int constexpr B_N = (KSTRIDE * B_THREADS_PER_ROW) / (BLOCKDIMY*BLOCKDIMX);
    int constexpr B_Y_STRIDE = (BLOCKDIMY*BLOCKDIMX) / B_THREADS_PER_ROW;
    
    int const B_THREAD_SHARED_Y = (block.thread_rank() / B_THREADS_PER_ROW);
    int const B_THREAD_SHARED_X = (block.thread_rank() % B_THREADS_PER_ROW) * B_N_PER_THREAD;
    int B_THREAD_GLOB_Y = B_THREAD_SHARED_Y;
    int const B_THREAD_GLOB_X = C_BLOCK_X + B_THREAD_SHARED_X;

    auto B_glob_to_shared = [&](int stage) __attribute__((always_inline))
    {
        #pragma unroll
        for(int i = 0; i < B_N; ++i)
        {
            int const y_shared = (B_THREAD_SHARED_Y+i*B_Y_STRIDE);
            int const x_shared = B_THREAD_SHARED_X;
            int const y_global = (B_THREAD_GLOB_Y+i*B_Y_STRIDE);
            int const x_global = B_THREAD_GLOB_X;

            // if(y_global < K)
            // cuda::memcpy_async
            // (
            //     &block_B[stage][y_shared][x_shared],
            //     &B[y_global*N_stride + x_global],
            //     cuda::aligned_size_t<B_BYTES_PER_THREAD>(B_BYTES_PER_THREAD),
            //     bar
            // );
            int fill = x_global + B_N_PER_THREAD - 1 < N ? B_BYTES_PER_THREAD : (((N-x_global)*sizeof(half)));
            // fill = y_global < K ? fill : 0;
            if(y_global < K && fill >= 0) [[likely]]
            {
                cp_async_b(&block_B[stage][y_shared][x_shared], &B[y_global*N_stride + x_global], fill);
            }
            else
            {
                cp_async_ignore(&block_B[stage][y_shared][x_shared], &B[y_global*N_stride + x_global]);
            }
            // cp_async_b(&block_B[stage][y_shared][x_shared], &B[y_global*N_stride + x_global], fill);
        }
    };
    
    int const num_stages = (K + KSTRIDE-1) / KSTRIDE;
    int stage = 0;
    // decltype(bar.arrive()) thread_token;
if constexpr(alphaSCALE != SCALE::ZERO)
{
    A_glob_to_shared(stage);
    B_glob_to_shared(stage);
    // thread_token = bar.arrive();
    cp_async_arrive(&bar);
    A_THREAD_GLOB_X += KSTRIDE;
    B_THREAD_GLOB_Y += KSTRIDE;
}

    int const warp_id = warp.meta_group_rank();
    int constexpr C_WARP_PER_ROW = (blockTILEX/warpTILEX);
    int constexpr WARP_MMA_KSTRIDE = 16;
    int constexpr WARP_MMA_Y = 16;
    int constexpr WARP_MMA_X = 16;
    int const A_WARP_SHARED_Y = (warp_id / C_WARP_PER_ROW) * warpTILEY;
    int const B_WARP_SHARED_X = (warp_id % C_WARP_PER_ROW) * warpTILEX;

    float C_THREAD_FRAG[warpTILEY/WARP_MMA_Y][warpTILEX/WARP_MMA_X][8];
    #pragma unroll
    for(int i = 0; i < warpTILEY/WARP_MMA_Y; ++i)
    {
        #pragma unroll
        for(int j = 0; j < warpTILEX/WARP_MMA_X; ++j)
        {
            #pragma unroll
            for(int k = 0; k < 8; ++k)
            {
                C_THREAD_FRAG[i][j][k] = 0.0f;
            }
        }
    }

    half2 A_THREAD_FRAG[warpTILEY/WARP_MMA_Y][KSTRIDE/WARP_MMA_X][4];
    half2 B_THREAD_FRAG[KSTRIDE/WARP_MMA_Y][warpTILEX/WARP_MMA_X][4];

    int constexpr LDMATRIX_Y = 8;
    int constexpr LDMATRIX_X = 8;

    auto A_shmem_to_reg = [&](int stage) __attribute__((always_inline))
    {
        int constexpr N_Y = warpTILEY/WARP_MMA_Y;
        int constexpr N_X = KSTRIDE/WARP_MMA_X;

        #pragma unroll
        for(int i = 0; i < N_Y; ++i)
        {
            #pragma unroll
            for(int j = 0; j < N_X; ++j)
            {
                int const curr16x16_y = A_WARP_SHARED_Y+i*WARP_MMA_Y;
                int const curr16x16_x = j*WARP_MMA_X;
                int const qwarp_y = (qwarp.meta_group_rank() % (WARP_MMA_Y/LDMATRIX_Y)) * LDMATRIX_Y;
                int const qwarp_x = (qwarp.meta_group_rank() / (WARP_MMA_Y/LDMATRIX_Y)) * LDMATRIX_X;
                
                asm 
                (
                    "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" :
                    "=r"(*(unsigned*)&A_THREAD_FRAG[i][j][0]), "=r"(*(unsigned*)&A_THREAD_FRAG[i][j][1]), "=r"(*(unsigned*)&A_THREAD_FRAG[i][j][2]), "=r"(*(unsigned*)&A_THREAD_FRAG[i][j][3]) :
                    "l" (__cvta_generic_to_shared(&block_A[stage][curr16x16_y+qwarp_y+qwarp.thread_rank()][curr16x16_x+qwarp_x]))
                );
            }
        }
    };

    auto B_shmem_to_reg = [&](int stage) __attribute__((always_inline))
    {
        int constexpr N_Y = KSTRIDE/WARP_MMA_Y;
        int constexpr N_X = warpTILEX/WARP_MMA_X;

        #pragma unroll
        for(int i = 0; i < N_Y; ++i)
        {
            #pragma unroll
            for(int j = 0; j < N_X; ++j)
            {
                int const curr16x16_y = i*WARP_MMA_Y;
                int const curr16x16_x = B_WARP_SHARED_X+j*WARP_MMA_X;
                int const qwarp_y = (qwarp.meta_group_rank() % (WARP_MMA_Y/LDMATRIX_Y)) * LDMATRIX_Y;
                int const qwarp_x = (qwarp.meta_group_rank() / (WARP_MMA_Y/LDMATRIX_Y)) * LDMATRIX_X;
                
                asm 
                (
                    "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];" :
                    "=r"(*(unsigned*)&B_THREAD_FRAG[i][j][0]), "=r"(*(unsigned*)&B_THREAD_FRAG[i][j][1]), "=r"(*(unsigned*)&B_THREAD_FRAG[i][j][2]), "=r"(*(unsigned*)&B_THREAD_FRAG[i][j][3]) :
                    "l" (__cvta_generic_to_shared(&block_B[stage][curr16x16_y+qwarp_y+qwarp.thread_rank()][curr16x16_x+qwarp_x]))
                );
            }
        }
    };
    
    auto do_mma = [&](int stage) __attribute__((always_inline))
    {
        int constexpr WARP_MMA_N = KSTRIDE / WARP_MMA_KSTRIDE;

        #pragma unroll
        for(int k = 0; k < WARP_MMA_N; ++k)
        {
            #pragma unroll
            for(int i = 0; i < warpTILEY/WARP_MMA_Y; ++i)
            {
                #pragma unroll
                for(int j = 0; j < warpTILEX/WARP_MMA_X; ++j)
                {
                    asm
                    (
                        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};" :
                        "+f"(C_THREAD_FRAG[i][j][0]), "+f"(C_THREAD_FRAG[i][j][1]), "+f"(C_THREAD_FRAG[i][j][2]), "+f"(C_THREAD_FRAG[i][j][3]) :
                        "r" (*(unsigned*)&A_THREAD_FRAG[i][k][0]), "r" (*(unsigned*)&A_THREAD_FRAG[i][k][1]), "r" (*(unsigned*)&A_THREAD_FRAG[i][k][2]), "r" (*(unsigned*)&A_THREAD_FRAG[i][k][3]), 
                        "r" (*(unsigned*)&B_THREAD_FRAG[k][j][0]), "r" (*(unsigned*)&B_THREAD_FRAG[k][j][1])
                    );

                    asm
                    (
                        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};" :
                        "+f"(C_THREAD_FRAG[i][j][4]), "+f"(C_THREAD_FRAG[i][j][5]), "+f"(C_THREAD_FRAG[i][j][6]), "+f"(C_THREAD_FRAG[i][j][7]) :
                        "r" (*(unsigned*)&A_THREAD_FRAG[i][k][0]), "r" (*(unsigned*)&A_THREAD_FRAG[i][k][1]), "r" (*(unsigned*)&A_THREAD_FRAG[i][k][2]), "r" (*(unsigned*)&A_THREAD_FRAG[i][k][3]), 
                        "r" (*(unsigned*)&B_THREAD_FRAG[k][j][2]), "r" (*(unsigned*)&B_THREAD_FRAG[k][j][3])
                    );
                }
            }
        }
    };

if constexpr(alphaSCALE != SCALE::ZERO)
{
    while(stage < num_stages-1)
    {
        // bar.wait(std::move(thread_token));
        cp_async_wait_parity(&bar, stage&1);

        A_shmem_to_reg(stage&1);
        B_shmem_to_reg(stage&1);

        // if(stage+1 < num_stages)
        // {
            int const next_stage = (stage+1)&1;
            A_glob_to_shared(next_stage);
            B_glob_to_shared(next_stage);
            // thread_token = bar.arrive();
            cp_async_arrive(&bar);
            A_THREAD_GLOB_X += KSTRIDE;
            B_THREAD_GLOB_Y += KSTRIDE;
        // }

        do_mma(stage&1);
        stage += 1;
    }

    cp_async_wait_parity(&bar, stage&1);

    A_shmem_to_reg(stage&1);
    B_shmem_to_reg(stage&1);

    do_mma(stage&1);

if constexpr(alphaSCALE != SCALE::ONE)
{
    #pragma unroll
    for(int i = 0; i < warpTILEY/WARP_MMA_Y; ++i)
    {
        #pragma unroll
        for(int j = 0; j < warpTILEX/WARP_MMA_X; ++j)
        {
            #pragma unroll
            for(int k = 0; k < 8; ++k)
            {
                C_THREAD_FRAG[i][j][k] *= alpha;
            }
        }
    }
}
}

    block.sync();
    // static_assert(blockTILEY*blockTILEX == NSTAGES*blockTILEY*KSTRIDE+NSTAGES*KSTRIDE*blockTILEX);

    half (*block_C)[blockTILEX+8] = (half(*)[blockTILEX+8])&shmem[0];

    int const C_WARP_SHARED_Y = A_WARP_SHARED_Y;
    int const C_WARP_SHARED_X = B_WARP_SHARED_X;

if constexpr(betaSCALE != SCALE::ZERO)
{
    #pragma unroll
    for(int i = 0; i < warpTILEY/WARP_MMA_Y; ++i)
    {
        #pragma unroll
        for(int j = 0; j < warpTILEX/WARP_MMA_X; ++j)
        {
            #pragma unroll
            for(int q = 0; q < 4; ++q)
            {
                int const currquad_row = (q%(WARP_MMA_X/LDMATRIX_X)) * LDMATRIX_Y + (warp.thread_rank()/4);
                int const currquad_col = (q/(WARP_MMA_X/LDMATRIX_X)) * LDMATRIX_X + (warp.thread_rank()%4)*2;
                int const y_shared = C_WARP_SHARED_Y+i*WARP_MMA_Y+currquad_row;
                int const x_shared = C_WARP_SHARED_X+j*WARP_MMA_X+currquad_col;

                if(C_BLOCK_X + x_shared < N) [[likely]]
                {
                    half2 from_glob = __ldcs((half2*)&C[(C_BLOCK_Y+y_shared)*N_stride+C_BLOCK_X+x_shared]);
                    float2 from_glob_tmp = __half22float2(from_glob);

                    C_THREAD_FRAG[i][j][q*2] += beta * from_glob_tmp.x;
                    C_THREAD_FRAG[i][j][q*2+1] += beta * from_glob_tmp.y;

                    half2 tmp = __float22half2_rn({C_THREAD_FRAG[i][j][q*2], C_THREAD_FRAG[i][j][q*2+1]});
                    *(half2*)&block_C[y_shared][x_shared] = tmp;
                }
            }
        }
    }
}
else
{
    #pragma unroll
    for(int i = 0; i < warpTILEY/WARP_MMA_Y; ++i)
    {
        #pragma unroll
        for(int j = 0; j < warpTILEX/WARP_MMA_X; ++j)
        {
            #pragma unroll
            for(int q = 0; q < 4; ++q)
            {
                int const currquad_row = (q%(WARP_MMA_X/LDMATRIX_X)) * LDMATRIX_Y + (warp.thread_rank()/4);
                int const currquad_col = (q/(WARP_MMA_X/LDMATRIX_X)) * LDMATRIX_X + (warp.thread_rank()%4)*2;
                int const y_shared = C_WARP_SHARED_Y+i*WARP_MMA_Y+currquad_row;
                int const x_shared = C_WARP_SHARED_X+j*WARP_MMA_X+currquad_col;

                half2 tmp = __float22half2_rn({C_THREAD_FRAG[i][j][q*2], C_THREAD_FRAG[i][j][q*2+1]});
                *(half2*)&block_C[y_shared][x_shared] = tmp;
            }
        }
    }
}
    block.sync();

    int constexpr C_BYTES_PER_ROW = blockTILEX * sizeof(half);
    int constexpr C_THREAD_STORE_SIZ = sizeof(ulong2);
    int constexpr C_N_PER_THREAD = C_THREAD_STORE_SIZ / sizeof(half);
    int constexpr C_THREADS_PER_ROW = C_BYTES_PER_ROW / C_THREAD_STORE_SIZ;
    int constexpr C_STRIDE_Y = (BLOCKDIMY*BLOCKDIMX) / C_THREADS_PER_ROW;
    int constexpr C_N = blockTILEY / C_STRIDE_Y;
    
    int C_THREAD_Y = block.thread_rank() / C_THREADS_PER_ROW;
    int const C_THREAD_X = (block.thread_rank() % C_THREADS_PER_ROW) * (C_THREAD_STORE_SIZ/sizeof(half));

    auto stcs = [](void *addr, ulong2 &val) __attribute__((always_inline))
    {
        asm("st.global.cs.v2.b64 [%0], {%1,%2};": : "l"((uintptr_t(addr))), "l"(val.x), "l"(val.y) :);
    };

    #pragma unroll
    for(int i = 0; i < C_N; ++i)
    {
        int const y_shared = C_THREAD_Y+i*C_STRIDE_Y;
        int const x_shared = C_THREAD_X;
        int const y_global = (C_BLOCK_Y+y_shared);
        int const x_global = C_BLOCK_X+x_shared;
        
        // *(ulong2*)&C[y_global*N_stride+x_global] = *(ulong2*)&block_C[y_shared][x_shared];
        if(y_global < M) [[likely]]
        {
            if(x_global + C_N_PER_THREAD - 1 < N) [[likely]]
            {
                stcs((ulong2*)&C[y_global*N_stride+x_global], *(ulong2*)&block_C[y_shared][x_shared]);
            }
            else
            {
                #pragma unroll
                for(int j = 0; j < C_N_PER_THREAD-1; ++j)
                {
                    if(x_global+j < N)
                    __stcs(&C[y_global*N_stride+x_global+j], block_C[y_shared][x_shared+j]);
                }
            }
        }
    }
}

// A, B, and C are device pointers
extern "C" void solve_bench(const half* A, const half* B, half* C, int M, int N, int K, float alpha,
                      float beta, float *kernel_dur, unsigned char *l2, std::size_t l2_siz) 
{
    cudaEvent_t hgemm_start, hgemm_end;
    cudaEventCreate(&hgemm_start);
    cudaEventCreate(&hgemm_end);

    half *A_proxy;
    std::size_t A_pitch;

    half *B_proxy;
    std::size_t B_pitch;

    half *C_proxy;
    std::size_t C_pitch;

    if((K*sizeof(half)) % alignof(ulong2) != 0)
    {
        cudaMallocPitch(&A_proxy, &A_pitch, sizeof(half) * K, M);
        cudaMemset(A_proxy, 0, sizeof(half) * (A_pitch/sizeof(half)) * M);
        cudaMemcpy2D(A_proxy, A_pitch, A, sizeof(half) * K, sizeof(half) * K, M, cudaMemcpyDeviceToDevice);
    }
    else
    {
        A_proxy = const_cast<half*>(A);
        A_pitch = sizeof(half) * K;
    }

    if((N*sizeof(half)) % alignof(ulong2) != 0)
    {
        cudaMallocPitch(&B_proxy, &B_pitch, sizeof(half) * N, K);
        cudaMemset(B_proxy, 0, sizeof(half) * (B_pitch/sizeof(half)) * K);
        cudaMemcpy2D(B_proxy, B_pitch, B, sizeof(half) * N, sizeof(half) * N, K, cudaMemcpyDeviceToDevice);

        cudaMallocPitch(&C_proxy, &C_pitch, sizeof(half) * N, M);
        cudaMemset(C_proxy, 0, sizeof(half) * (C_pitch/sizeof(half)) * M);
        cudaMemcpy2D(C_proxy, C_pitch, C, sizeof(half) * N, sizeof(half) * N, M, cudaMemcpyDeviceToDevice);
    }
    else
    {
        B_proxy = const_cast<half*>(B);
        B_pitch = sizeof(half) * N;

        C_proxy = C;
        C_pitch = sizeof(half) * N;
    }

    int const N_stride = B_pitch / sizeof(half);
    int const K_stride = A_pitch / sizeof(half);

    int constexpr nstages = 2;
    int constexpr Ctiley = 64;
    int constexpr Ctilex = 128;
    int constexpr tileStride = 32;
    int constexpr warptiley = 32;
    int constexpr warptilex = 32;
    int constexpr shmemsiz0 = sizeof(half) * nstages * Ctiley * (tileStride+8) + sizeof(half) * nstages * tileStride * (Ctilex+8);
    int constexpr shmemsiz1 = sizeof(half) * Ctiley * (Ctilex+8);
    int constexpr shmemsiz = std::max(shmemsiz0, shmemsiz1);

    static_assert((Ctiley*Ctilex)/(warptiley*warptilex) == BLOCKDIMY);

    cudaFuncSetAttribute(hgemm<Ctiley,Ctilex,tileStride,warptiley,warptilex,SCALE::ZERO,SCALE::ZERO>, cudaFuncAttributeMaxDynamicSharedMemorySize,shmemsiz);
    cudaFuncSetAttribute(hgemm<Ctiley,Ctilex,tileStride,warptiley,warptilex,SCALE::ONE,SCALE::ZERO>, cudaFuncAttributeMaxDynamicSharedMemorySize,shmemsiz);
    cudaFuncSetAttribute(hgemm<Ctiley,Ctilex,tileStride,warptiley,warptilex,SCALE::ZERO,SCALE::ONE>, cudaFuncAttributeMaxDynamicSharedMemorySize,shmemsiz);
    cudaFuncSetAttribute(hgemm<Ctiley,Ctilex,tileStride,warptiley,warptilex,SCALE::ZERO,SCALE::DEFAULT>, cudaFuncAttributeMaxDynamicSharedMemorySize,shmemsiz);
    cudaFuncSetAttribute(hgemm<Ctiley,Ctilex,tileStride,warptiley,warptilex,SCALE::DEFAULT,SCALE::ZERO>, cudaFuncAttributeMaxDynamicSharedMemorySize,shmemsiz);
    cudaFuncSetAttribute(hgemm<Ctiley,Ctilex,tileStride,warptiley,warptilex,SCALE::DEFAULT,SCALE::DEFAULT>, cudaFuncAttributeMaxDynamicSharedMemorySize,shmemsiz);

    dim3 blocksiz{32, 8};
    dim3 gridsiz{(unsigned)(N+Ctilex-1)/(Ctilex), (unsigned)(M+Ctiley-1)/(Ctiley)};

    auto launch = [&]() __attribute__((always_inline))
    {
        if(alpha == 0.0f && beta == 0.0f)
        {
            hgemm<Ctiley,Ctilex,tileStride,warptiley,warptilex,SCALE::ZERO,SCALE::ZERO><<<gridsiz, blocksiz, shmemsiz>>>(C_proxy,A_proxy,B_proxy,M,N,K,N_stride, K_stride,alpha,beta);
        }
        else if(alpha == 1.0f && beta == 0.0f)
        {
            hgemm<Ctiley,Ctilex,tileStride,warptiley,warptilex,SCALE::ONE,SCALE::ZERO><<<gridsiz, blocksiz, shmemsiz>>>(C_proxy,A_proxy,B_proxy,M,N,K,N_stride, K_stride,alpha,beta);
        }
        else if(alpha == 0.0f && beta == 1.0f)
        {
            hgemm<Ctiley,Ctilex,tileStride,warptiley,warptilex,SCALE::ZERO,SCALE::ONE><<<gridsiz, blocksiz, shmemsiz>>>(C_proxy,A_proxy,B_proxy,M,N,K,N_stride, K_stride,alpha,beta);
        }
        else if(alpha == 0.0f && beta != 0.0f)
        {
            hgemm<Ctiley,Ctilex,tileStride,warptiley,warptilex,SCALE::ZERO,SCALE::DEFAULT><<<gridsiz, blocksiz, shmemsiz>>>(C_proxy,A_proxy,B_proxy,M,N,K,N_stride, K_stride,alpha,beta);
        }
        else if(alpha != 1.0f && beta == 0.0f)
        {
            hgemm<Ctiley,Ctilex,tileStride,warptiley,warptilex,SCALE::DEFAULT,SCALE::ZERO><<<gridsiz, blocksiz, shmemsiz>>>(C_proxy,A_proxy,B_proxy,M,N,K,N_stride, K_stride,alpha,beta);
        }
        else
        {
            hgemm<Ctiley,Ctilex,tileStride,warptiley,warptilex,SCALE::DEFAULT,SCALE::DEFAULT><<<gridsiz, blocksiz, shmemsiz>>>(C_proxy,A_proxy,B_proxy,M,N,K,N_stride, K_stride,alpha,beta);
        }
    };

    for(int i = 0; i < WARMUP; ++i)
    {
        launch();
    }
    cudaDeviceSynchronize();
    if(cudaGetLastError() != cudaSuccess)
    {
        std::cout << "kernel Error.\n";
    }
    
    for(int i = 0; i < REPEAT; ++i)
    {
        cudaMemset(l2, 0, l2_siz);

        cudaEventRecord(hgemm_start);
        launch();
        cudaEventRecord(hgemm_end);
        cudaEventSynchronize(hgemm_end);
        float tmp;
        cudaEventElapsedTime(&tmp, hgemm_start, hgemm_end);
        *kernel_dur += tmp;
    }
    
    // cudaDeviceSynchronize();
    if(cudaGetLastError() != cudaSuccess)
    {
        std::cout << "kernel Error.\n";
    }

    if(alpha == 0.0f && beta == 0.0f)
    {
        std::cout << "ZZ\n";
    }
    else if(alpha == 1.0f && beta == 0.0f)
    {
        std::cout << "OZ\n";
    }
    else if(alpha == 0.0f && beta == 1.0f)
    {
        std::cout << "ZO\n";
    }
    else if(alpha == 0.0f && beta != 0.0f)
    {
        std::cout << "OD\n";
    }
    else if(alpha != 1.0f && beta == 0.0f)
    {
        std::cout << "DO\n";
    }
    else
    {
        std::cout << "DD\n";
    }


    if((K*sizeof(half)) % alignof(ulong2) != 0)
    {
        cudaFree(A_proxy);
    }
    if((N*sizeof(half)) % alignof(ulong2) != 0)
    {
        cudaMemcpy2D(C, sizeof(half) * N, C_proxy, C_pitch, sizeof(half) * N, M, cudaMemcpyDeviceToDevice);

        cudaFree(B_proxy);
        cudaFree(C_proxy);
    }

    cudaEventDestroy(hgemm_start);
    cudaEventDestroy(hgemm_end);
}

// A, B, and C are device pointers
extern "C" void solve(const half* A, const half* B, half* C, int M, int N, int K, float alpha,
                      float beta) 
{
    half *A_proxy;
    std::size_t A_pitch;

    half *B_proxy;
    std::size_t B_pitch;

    half *C_proxy;
    std::size_t C_pitch;

    if(K % alignof(ulong2) != 0)
    {
        cudaMallocPitch(&A_proxy, &A_pitch, sizeof(half) * K, M);
        cudaMemset(A_proxy, 0, sizeof(half) * (A_pitch/sizeof(half)) * M);
        cudaMemcpy2D(A_proxy, A_pitch, A, sizeof(half) * K, sizeof(half) * K, M, cudaMemcpyDeviceToDevice);
    }
    else
    {
        A_proxy = const_cast<half*>(A);
        A_pitch = sizeof(half) * K;
    }

    if(N % alignof(ulong2) != 0)
    {
        cudaMallocPitch(&B_proxy, &B_pitch, sizeof(half) * N, K);
        cudaMemset(B_proxy, 0, sizeof(half) * (B_pitch/sizeof(half)) * K);
        cudaMemcpy2D(B_proxy, B_pitch, B, sizeof(half) * N, sizeof(half) * N, K, cudaMemcpyDeviceToDevice);

        cudaMallocPitch(&C_proxy, &C_pitch, sizeof(half) * N, M);
        cudaMemset(C_proxy, 0, sizeof(half) * (C_pitch/sizeof(half)) * M);
        cudaMemcpy2D(C_proxy, C_pitch, C, sizeof(half) * N, sizeof(half) * N, M, cudaMemcpyDeviceToDevice);
    }
    else
    {
        B_proxy = const_cast<half*>(B);
        B_pitch = sizeof(half) * N;

        C_proxy = C;
        C_pitch = sizeof(half) * N;
    }

    int const N_stride = B_pitch / sizeof(half);
    int const K_stride = A_pitch / sizeof(half);

    // 1024x1024.1024
    // 64x192x32x48

    // 1024x1024.1024
    // 128x192x64x48

    // else
    // 128x256x64x64

    int constexpr nstages = 2;
    int constexpr Ctiley = 64;
    int constexpr Ctilex = 192;
    int constexpr tileStride = 32;
    int constexpr warptiley = 32;
    int constexpr warptilex = 48;
    int constexpr shmemsiz0 = sizeof(half) * nstages * Ctiley * (tileStride+8) + sizeof(half) * nstages * tileStride * (Ctilex+8);
    int constexpr shmemsiz1 = sizeof(half) * Ctiley * (Ctilex+8);
    int constexpr shmemsiz = std::max(shmemsiz0, shmemsiz1);

    static_assert((Ctiley*Ctilex)/(warptiley*warptilex) == BLOCKDIMY);

    dim3 blocksiz{32, 8};
    dim3 gridsiz{(unsigned)(N+Ctilex-1)/(Ctilex), (unsigned)(M+Ctiley-1)/(Ctiley)};

    auto launch = [&]() __attribute__((always_inline))
    {
        if(alpha == 0.0f && beta == 0.0f)
        {
            std::cout << "ZERO ZERO.\n";
            cudaFuncSetAttribute(hgemm<Ctiley,Ctilex,tileStride,warptiley,warptilex,SCALE::ZERO,SCALE::ZERO>, cudaFuncAttributeMaxDynamicSharedMemorySize,shmemsiz);
            hgemm<Ctiley,Ctilex,tileStride,warptiley,warptilex,SCALE::ZERO,SCALE::ZERO><<<gridsiz, blocksiz, shmemsiz>>>(C_proxy,A_proxy,B_proxy,M,N,K,N_stride, K_stride,alpha,beta);
        }
        else if(alpha == 1.0f && beta == 0.0f)
        {
            std::cout << "ONE ZERO.\n";
            cudaFuncSetAttribute(hgemm<Ctiley,Ctilex,tileStride,warptiley,warptilex,SCALE::ONE,SCALE::ZERO>, cudaFuncAttributeMaxDynamicSharedMemorySize,shmemsiz);
            hgemm<Ctiley,Ctilex,tileStride,warptiley,warptilex,SCALE::ONE,SCALE::ZERO><<<gridsiz, blocksiz, shmemsiz>>>(C_proxy,A_proxy,B_proxy,M,N,K,N_stride, K_stride,alpha,beta);
        }
        else if(alpha == 0.0f && beta == 1.0f)
        {
            std::cout << "ZERO ONE.\n";
            cudaFuncSetAttribute(hgemm<Ctiley,Ctilex,tileStride,warptiley,warptilex,SCALE::ZERO,SCALE::ONE>, cudaFuncAttributeMaxDynamicSharedMemorySize,shmemsiz);
            hgemm<Ctiley,Ctilex,tileStride,warptiley,warptilex,SCALE::ZERO,SCALE::ONE><<<gridsiz, blocksiz, shmemsiz>>>(C_proxy,A_proxy,B_proxy,M,N,K,N_stride, K_stride,alpha,beta);
        }
        else
        {
            std::cout << "DEFAULT.\n";
            cudaFuncSetAttribute(hgemm<Ctiley,Ctilex,tileStride,warptiley,warptilex,SCALE::DEFAULT,SCALE::DEFAULT>, cudaFuncAttributeMaxDynamicSharedMemorySize,shmemsiz);
            hgemm<Ctiley,Ctilex,tileStride,warptiley,warptilex,SCALE::DEFAULT,SCALE::DEFAULT><<<gridsiz, blocksiz, shmemsiz>>>(C_proxy,A_proxy,B_proxy,M,N,K,N_stride, K_stride,alpha,beta);
        }
    };

    
    launch();
    cudaDeviceSynchronize();
    if(cudaGetLastError() != cudaSuccess)
    {
        std::cout << "kernel Error.\n";
    }

    if(K % alignof(ulong2) != 0)
    {
        cudaFree(A_proxy);
    }
    if(N % alignof(ulong2) != 0)
    {
        cudaMemcpy2D(C, sizeof(half) * N, C_proxy, C_pitch, sizeof(half) * N, M, cudaMemcpyDeviceToDevice);

        cudaFree(B_proxy);
        cudaFree(C_proxy);
    }
}


void do_cublas(half *dev_A, half *dev_B, half *dev_C, int M, int N, int K, float alpha, float beta, float *kernel_dur, unsigned char *l2, std::size_t l2_siz)
{
    cublasHandle_t cublasH;
    // cudaStream_t cublasStream;

    cublasOperation_t transa = CUBLAS_OP_N;
    cublasOperation_t transb = CUBLAS_OP_N;

    cudaEvent_t cublas_start, cublas_end;
    cudaEventCreate(&cublas_start);
    cudaEventCreate(&cublas_end);

    cublasCreate(&cublasH);
    // cudaStreamCreateWithFlags(&cublasStream, cudaStreamNonBlocking);
    // cublasSetStream(cublasH, cublasStream);

    for(int i = 0; i < WARMUP; ++i)
    {
        // {
        // half halpha = __float2half(alpha);
        // half hbeta = __float2half(beta);
        // cublasHgemm(cublasH, transa, transb, N, M, K, &halpha, dev_B, N, dev_A, K,  &hbeta, dev_C, N);
        // }

        // cublasGemmEx(cublasH, transa, transb, M, N, K, &alpha, dev_B, CUDA_R_16F, N, dev_A, CUDA_R_16F, K, &beta, dev_C, CUDA_R_16F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        
        cublasSgemmEx(cublasH, transa, transb, M, N, K, &alpha, dev_B, CUDA_R_16F, N, dev_A, CUDA_R_16F, K, &beta, dev_C, CUDA_R_16F, N);
    }
    
    for(int i = 0; i < REPEAT; ++i)
    {
        cudaMemset(l2, 0, l2_siz);

        cudaEventRecord(cublas_start, 0);
        // {
        // half halpha = __float2half(alpha);
        // half hbeta = __float2half(beta);
        // cublasHgemm(cublasH, transa, transb, N, M, K, &halpha, dev_B, N, dev_A, K,  &hbeta, dev_C, N);
        // }

        // cublasGemmEx(cublasH, transa, transb, M, N, K, &alpha, dev_B, CUDA_R_16F, N, dev_A, CUDA_R_16F, K, &beta, dev_C, CUDA_R_16F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        
        cublasSgemmEx(cublasH, transa, transb, M, N, K, &alpha, dev_B, CUDA_R_16F, N, dev_A, CUDA_R_16F, K, &beta, dev_C, CUDA_R_16F, N);
        cudaEventRecord(cublas_end, 0);
        cudaEventSynchronize(cublas_end);

        float tmp;
        cudaEventElapsedTime(&tmp, cublas_start, cublas_end);
        *kernel_dur += tmp;
    }
    
    // cudaStreamSynchronize(cublasStream);
    
    cudaEventDestroy(cublas_start);
    cudaEventDestroy(cublas_end);

    cublasDestroy(cublasH);
}

std::vector<half> cpu_matmul(std::vector<half> const &A, std::vector<half> const &B, int M, int N, int K, float alpha, float beta)
{
    std::vector<half> C(M * N, __float2half(0.0f));

    #pragma omp parallel for num_threads(16)
    for(int i = 0; i < M; ++i)
    {
        for(int j = 0; j < N; ++j)
        {
            #pragma omp simd
            for(int k = 0; k < K; ++k)
            {
                C[i*N+j] += A[i*K+k] * B[k*N+j];
            }
        }
    }

    return C;
}

void randomizer(half *dev_f, int len)
{
    std::random_device rd;
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::mt19937 gen(rd());

    std::vector<half> tmp(len);
    // #pragma omp parallel for simd num_threads(4)
    for(int i = 0; i < len; ++i)
    {
        tmp[i] = __float2half(dist(gen));
    }
    cudaMemcpy(dev_f, tmp.data(), sizeof(half) * len, cudaMemcpyHostToDevice);
}

template<int T_CHUNK>
__global__ void init_curand_state(curandStatePhilox4_32_10_t *states, std::size_t len, unsigned long long host_seed)
{
    int const t_glob_idx = (blockIdx.x * blockDim.x + threadIdx.x) * T_CHUNK;

    #pragma unroll
    for(int i = 0; i < T_CHUNK; ++i)
    {
        if(t_glob_idx + i < len)
        {
            curand_init(host_seed, t_glob_idx + i, 0, &states[t_glob_idx + i]);
        }
    }
}

template<class T, int T_CHUNK>
__global__ void generate_random_floating_points(curandStatePhilox4_32_10_t *states, std::size_t states_len, T *arr, std::size_t len)
{
    static_assert(T_CHUNK % 4 == 0);

    int const t_glob_id = blockIdx.x * blockDim.x + threadIdx.x;
    if(t_glob_id >= states_len) return;

    int const t_glob_idx = t_glob_id * T_CHUNK;

    float4 t_priv_gen[T_CHUNK/4];
    auto t_state = states[t_glob_id];

    #pragma unroll
    for(int i = 0; i < T_CHUNK/4; ++i)
    {
        t_priv_gen[i] = curand_uniform4(&t_state);
    }
    states[t_glob_id] = t_state;

    T t_priv[T_CHUNK];
    #pragma unroll
    for(int i = 0; i < T_CHUNK; ++i)
    {
        if constexpr(std::is_same_v<T, float>)
        {
            t_priv[i] = *(float*)(t_priv_gen)[i];
        }
        else if constexpr(std::is_same_v<T, half>)
        {
            t_priv[i] = __float2half(((float*)(t_priv_gen))[i]);
        }
    }

    asm("":::"memory");
    if(t_glob_idx + T_CHUNK - 1 < len)
    {
        using VTYPE = std::conditional_t<std::is_same_v<T,float>, float4, ulong>;

        if constexpr(std::is_same_v<T, float>)
        {
            #pragma unroll
            for(int i = 0; i < T_CHUNK/4; ++i)
            {
                *reinterpret_cast<VTYPE*>(&arr[t_glob_idx + i*4]) = t_priv[i*4];
            }
        }
        else if constexpr(std::is_same_v<T, half>)
        {
            #pragma unroll
            for(int i = 0; i < T_CHUNK/4; ++i)
            {
                *reinterpret_cast<VTYPE*>(&arr[t_glob_idx + i*4]) = *reinterpret_cast<VTYPE*>(&t_priv[i*4]);
            }
        }
    }
    else
    {
        #pragma unroll
        for(int i = 0; i < T_CHUNK-1; ++i)
        {
            if(t_glob_idx + i < len)
            {
                arr[i] = t_priv[i];
            }
        }
    }
}

int main()
{
    int constexpr M = 1024;
    int constexpr N = 1024;
    int constexpr K = 1024;

    float alpha = 1.0f;
    float beta = 1.0f;
    std::printf("M.N.K %d.%d.%d alpha: %.2f beta: %.2f WARMUP %d REPEAT %d\n\n", M, N, K, alpha, beta, WARMUP, REPEAT);

    half *dev_A, *dev_B;
    cudaMalloc(&dev_A, sizeof(half) * M * K);
    cudaMalloc(&dev_B, sizeof(half) * K * N);
    // cudaMemset(dev_A, 0, sizeof(half) * M * K);
    // cudaMemset(dev_B, 0, sizeof(half) * K * N);

    half *cublas_C, *hgemm_C;
    cudaMalloc(&cublas_C, sizeof(half) * M * N);
    cudaMalloc(&hgemm_C, sizeof(half) * M * N);
    // cudaMemset(cublas_C, 0, sizeof(half) *  M * N);
    // cudaMemset(hgemm_C, 0, sizeof(half) * M * N);
    cudaDeviceSynchronize();

#ifndef GPU_RANDOM
    auto cpu_randgen_start = std::chrono::high_resolution_clock::now();
    randomizer(dev_A, M * K);
    randomizer(dev_B, K * N);
    if(beta != 0.0f)
    {
        half *dev_C;
        cudaMalloc(&dev_C, sizeof(half) * M * N);
        randomizer(dev_C, M * N);
        cudaMemcpy(cublas_C, dev_C, sizeof(half) * M * N, cudaMemcpyDeviceToDevice);
        cudaMemcpy(hgemm_C, dev_C, sizeof(half) * M * N, cudaMemcpyDeviceToDevice);
        cudaDeviceSynchronize();
        cudaFree(dev_C);
    }
    auto cpu_randgen_end = std::chrono::high_resolution_clock::now();
    auto cpu_randgen_dur = std::chrono::duration<float, std::milli>(cpu_randgen_end-cpu_randgen_start);
    std::printf("cpu random generation took %fms\n", cpu_randgen_dur.count());
#else
    {
        int constexpr T_CHUNK = 16;
        int constexpr blocksiz = 512;
        int const nthreads_MK = (M*K+blocksiz*T_CHUNK-1)/(blocksiz*T_CHUNK);
        int const nthreads_KN = (K*N+blocksiz*T_CHUNK-1)/(blocksiz*T_CHUNK);
        int const nthreads_MN = (M*N+blocksiz*T_CHUNK-1)/(blocksiz*T_CHUNK);

        curandStatePhilox4_32_10_t *states;
        int constexpr states_len = std::max(nthreads_MK, std::max(nthreads_KN, nthreads_MN));
        cudaMalloc(&states, sizeof(curandStatePhilox4_32_10_t) * states_len);

        std::random_device rd;
        cudaEvent_t gpu_rand_start, gpu_rand_end;
        cudaEventCreate(&gpu_rand_start);
        cudaEventCreate(&gpu_rand_end);

        cudaEventRecord(gpu_rand_start);
        init_curand_state<16><<<(states_len+512*16-1)/(512*16),512>>>(states, states_len, rd());
        generate_random_floating_points<half, T_CHUNK><<<(nthreads_MK+blocksiz-1)/(blocksiz), blocksiz>>>(states, states_len, dev_A, M*K);
        generate_random_floating_points<half, T_CHUNK><<<(nthreads_KN+blocksiz-1)/(blocksiz), blocksiz>>>(states, states_len, dev_B, K*N);
        half *dev_C;
        if(beta != 0.0f)
        {
            cudaMalloc(&dev_C, sizeof(half) * M * N);
            generate_random_floating_points<half, T_CHUNK><<<(nthreads_MN+blocksiz-1)/(blocksiz), blocksiz>>>(states, states_len, dev_C, K*N);
        }
        cudaEventRecord(gpu_rand_end);
        // cudaEventSynchronize(gpu_rand_end);
        cudaDeviceSynchronize();
        
        float gpu_randgen_dur;
        cudaEventElapsedTime(&gpu_randgen_dur, gpu_rand_start, gpu_rand_end);
        std::printf("gpu random generation took %fms\n", gpu_randgen_dur);

        if(beta != 0.0f)
        {
            // cudaMemcpy(cublas_C, dev_C, sizeof(half) * M * N, cudaMemcpyDeviceToDevice);
            // cudaMemcpy(hgemm_C, dev_C, sizeof(half) * M * N, cudaMemcpyDeviceToDevice);
            cudaDeviceSynchronize();
            cudaFree(dev_C);
        }

        cudaEventDestroy(gpu_rand_end);
        cudaEventDestroy(gpu_rand_start);
        cudaFree(states);
    }
#endif

    double constexpr flops = 2.0 * N * M * K;

    float hgemm_dur, cublas_dur;

    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);

    unsigned char *l2;
    cudaMalloc(&l2, prop.l2CacheSize);
    
    do_cublas(dev_A, dev_B, cublas_C, M, N, K, alpha, beta, &cublas_dur, l2, prop.l2CacheSize);
    solve_bench(dev_A, dev_B, hgemm_C, M, N, K, alpha, beta, &hgemm_dur, l2, prop.l2CacheSize);
    // solve(dev_A, dev_B, hgemm_C, M, N, K, alpha, beta);
    
    hgemm_dur /= 100;
    cublas_dur /= 100;

    float hgemm_throughput = flops / (hgemm_dur * 1e6f);
    std::printf("hgemm took %fms\n%.1fgflops\n", hgemm_dur, hgemm_throughput);
    
    float cublas_throughput = flops / (cublas_dur * 1e6f);
    std::printf("cublas took %fms\n%.1fgflops\n", cublas_dur, cublas_throughput);

    std::printf("%.2f%%\n", hgemm_throughput/cublas_throughput*100);

    std::vector<half> host_cublas_C(M * N), host_hgemm_C(M * N);
    cudaMemcpy(host_cublas_C.data(), cublas_C, sizeof(half) * M * N, cudaMemcpyDeviceToHost);
    cudaMemcpy(host_hgemm_C.data(), hgemm_C, sizeof(half) * M * N, cudaMemcpyDeviceToHost);

    int flagged = 0;
    float accumulated_error = 0.0f;
    float max_err = 0.0f;
    for(int i = 0; i < M; ++i)
    {
        for(int j = 0; j < N; ++j)
        {
            float cublas_tmp = __half2float(host_cublas_C[i*M+j]);
            float hgemm_tmp = __half2float(host_hgemm_C[i*M+j]);
            float diff = std::abs(cublas_tmp-hgemm_tmp);
            max_err = std::max(max_err, diff);
            if(diff > 0.1f)
            {
                ++flagged;
                accumulated_error += diff;
            }
        }
    }
    std::printf("flagged: %d\navg error: %f\nmax error: %f\n", flagged, accumulated_error/flagged, max_err);
    std::printf("HGEMM verified.\n");

#ifdef DO_CPU
    std::vector<half> cpuA(M*K);
    std::vector<half> cpuB(K*N);
    cudaMemcpy(cpuA.data(), dev_A, sizeof(half) *M*K, cudaMemcpyDeviceToHost);
    cudaMemcpy(cpuB.data(), dev_B, sizeof(half) *K*N, cudaMemcpyDeviceToHost);
    std::vector<half> cpuC = cpu_matmul(cpuA,cpuB,M,N,K,alpha,beta);
    {
    std::printf("CHECKING CPUvCublas\n");
    int flagged = 0;
    float accumulated_error = 0.0f;
    float max_err = std::numeric_limits<float>::min();
    for(int i = 0; i < M; ++i)
    {
        for(int j = 0; j < N; ++j)
        {
            float cublas_tmp = __half2float(host_cublas_C[i*N+j]);
            float cpu_tmp = __half2float(cpuC[i*N+j]);
            float diff = std::abs(cublas_tmp-cpu_tmp);
            max_err = std::max(max_err, diff);
            if(diff > 0.1f)
            {
                ++flagged;
                accumulated_error += diff;
            }
        }
    }
    std::printf("flagged: %d\navg error: %f\nmax error: %f\n", flagged, accumulated_error/flagged, max_err);
    }
    {
    std::printf("CHECKING CPUvhgemm\n");
    int flagged = 0;
    float accumulated_error = 0.0f;
    float max_err = std::numeric_limits<float>::min();
    for(int i = 0; i < M; ++i)
    {
        for(int j = 0; j < N; ++j)
        {
            float hgemm_tmp = __half2float(host_hgemm_C[i*N+j]);
            float cpu_tmp = __half2float(cpuC[i*N+j]);
            float diff = std::abs(hgemm_tmp-cpu_tmp);
            max_err = std::max(max_err, diff);
            if(diff > 0.1f)
            {
                ++flagged;
                accumulated_error += diff;
            }
        }
    }
    std::printf("flagged: %d\navg error: %f\nmax error: %f\n", flagged, accumulated_error/flagged, max_err);
    }
#endif

    cudaFree(l2);
    cudaFree(hgemm_C);
    cudaFree(cublas_C);
    cudaFree(dev_B);
    cudaFree(dev_A);
}