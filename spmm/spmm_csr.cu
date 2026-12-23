/*
Name: Petrus E. Manurung
gh: stckvrflw
MIT License
*/

#include <random>
#include <cstdio>
#include <string_view>

#include <cuda_runtime.h>
#include <cuda/atomic>
#include <cooperative_groups.h>
#include <cooperative_groups/scan.h>
#include <cooperative_groups/reduce.h>
#include <cuda/barrier>

#include <thrust/sort.h>
#include <thrust/scan.h>
#include <thrust/execution_policy.h>

#include <cusparse.h>

namespace cg = cooperative_groups;

__launch_bounds__(512)
__global__ void scan_row_ptr
(
    float const *__restrict__ A, 
    int M, 
    int N, 
    int *__restrict__ row_ptr, 
    int *__restrict__ sorted_rows
)
{
    int const block_y = blockDim.y * blockIdx.y;
    int const block_x = blockDim.x * blockIdx.x;

    int const thread_y = block_y + threadIdx.y;
    int thread_x = block_x + threadIdx.x;

    int thread_row_nnz = 0;

    if(thread_y < M)
    {
        while(thread_x < N)
        {
            if(A[thread_y * N + thread_x] != 0.0f) 
            {
                ++thread_row_nnz;
            }
            thread_x += blockDim.x;
        }
    }

    thread_row_nnz = __reduce_add_sync(0xFFFFFFFF, thread_row_nnz);

    if(threadIdx.x == 0 && thread_y < M)
    {
        row_ptr[thread_y] = thread_row_nnz;
        sorted_rows[thread_y] = (thread_row_nnz << 16) | thread_y;
    }
}

template<int VECTORSIZE>
__launch_bounds__(512)
__global__ void scan_row_ptr
(
    float const *__restrict__ A, 
    int M, 
    int N, 
    int *__restrict__ row_ptr, 
    int *__restrict__ sorted_rows
)
{
    using VECTORTYPE = std::conditional_t<VECTORSIZE == 4, float4, std::conditional_t<VECTORSIZE == 2, float2, float>>;

    int const block_y = blockDim.y * blockIdx.y;
    int const block_x = blockDim.x * blockIdx.x;

    int const thread_y = block_y + threadIdx.y;
    int thread_x = (block_x + threadIdx.x) * VECTORSIZE;

    int thread_row_nnz = 0;

    if(thread_y < M)
    {
        while(thread_x + (VECTORSIZE-1) < N)
        {
            VECTORTYPE t_priv = *(VECTORTYPE*)&A[thread_y*N + thread_x];

            #pragma unroll
            for(int i = 0; i < VECTORSIZE; ++i)
            {
                if(((float*)&t_priv)[i] != 0.0f) 
                {
                    ++thread_row_nnz;
                }
            }

            thread_x += (blockDim.x * VECTORSIZE);
        }

        if(thread_x < N)
        {
            #pragma unroll
            for(int i = 0; i < (VECTORSIZE-1); ++i)
            {
                if(thread_x + i < N && A[thread_y*N + thread_x + i] != 0.0f)
                {
                    ++thread_row_nnz;
                }
            }
        }
    }

    thread_row_nnz = __reduce_add_sync(0xFFFFFFFF, thread_row_nnz);

    if(threadIdx.x == 0 && thread_y < M)
    {
        row_ptr[thread_y] = thread_row_nnz;
        sorted_rows[thread_y] = (thread_row_nnz << 16) | thread_y;
    }
}

__launch_bounds__(512)
__global__ void scan_val_col_idx
(
    float const *__restrict__ A, 
    int M, 
    int N, 
    int const *__restrict__ row_ptr, 
    int *__restrict__ col_idx, 
    float *__restrict__ vals
)
{
    auto block = cg::this_thread_block();
    auto warp = cg::tiled_partition<32>(block);

    int const block_y = blockDim.y * blockIdx.y;
    int const block_x = blockDim.x * blockIdx.x;

    int const thread_y = block_y + threadIdx.y;
    int thread_x = block_x + threadIdx.x;

    if(thread_y >= M) return;

    int warp_row_offset = 0;
    int next_warp_offset = 0;
    int warp_lim = 0;

    warp_row_offset = row_ptr[thread_y];
    warp_lim = row_ptr[thread_y + 1] - warp_row_offset;

    while(next_warp_offset < warp_lim)
    {
        int thread_idx = thread_y * N + thread_x;
        float val = thread_y < M && thread_x < N ? A[thread_idx] : 0.0f;
        int is_val = val != 0.0f ? 1 : 0;
        int thread_offset = cg::inclusive_scan(warp, is_val, cg::plus<int>());
        if(val != 0.0f)
        {
            col_idx[warp_row_offset + next_warp_offset + thread_offset-1] = thread_x;
            vals[warp_row_offset + next_warp_offset + thread_offset-1] = val;
        }
        next_warp_offset += __shfl_sync(0xFFFFFFFF, thread_offset, 31);
        thread_x += blockDim.x;
    }
}

template<int VECTORSIZE>
__launch_bounds__(512)
__global__ void scan_val_col_idx
(
    float const *__restrict__ A, 
    int M, 
    int N, 
    int const *__restrict__ row_ptr, 
    int *__restrict__ col_idx, 
    float *__restrict__ vals
)
{
    using VECTORTYPE = std::conditional_t<VECTORSIZE == 4, float4, std::conditional_t<VECTORSIZE == 2, float2, float>>;

    auto block = cg::this_thread_block();
    auto warp = cg::tiled_partition<32>(block);

    int const block_y = blockDim.y * blockIdx.y;
    int const block_x = blockDim.x * blockIdx.x;

    int const thread_y = block_y + threadIdx.y;
    int thread_x = (block_x + threadIdx.x) * VECTORSIZE;

    if(thread_y >= M) return;

    int warp_row_offset = 0;
    int next_warp_offset = 0;
    int warp_lim = 0;

    warp_row_offset = row_ptr[thread_y];
    warp_lim = row_ptr[thread_y + 1] - warp_row_offset;

    while(next_warp_offset < warp_lim)
    {
        int thread_idx = thread_y * N + thread_x;
        VECTORTYPE t_priv = {0.0f,0.0f,0.0f,0.0f};
        if(thread_x + (VECTORSIZE-1) < N)
        {
            t_priv = *(VECTORTYPE*)&A[thread_idx];
        }
        else
        {
            #pragma unroll
            for(int i = 0; i < (VECTORSIZE-1); ++i)
            {
                if(thread_x + i < N)
                {
                    ((float*)&t_priv)[i] = A[thread_idx + i];
                }
            }
        }
        
        int nnz = 0;
        #pragma unroll
        for(int i = 0; i < VECTORSIZE; ++i)
        {
            if(((float*)&t_priv)[i] != 0.0f)
            {
                ++nnz;
            }
        }

        int thread_offset = cg::inclusive_scan(warp, nnz, cg::plus<int>());
        int tmp = 0;
        #pragma unroll
        for(int i = 0; i < VECTORSIZE; ++i)
        {
            if(((float*)&t_priv)[i] != 0.0f)
            {
                col_idx[warp_row_offset + next_warp_offset + thread_offset+tmp-nnz] = thread_x + i;
                vals[warp_row_offset + next_warp_offset + thread_offset+tmp-nnz] = ((float*)&t_priv)[i];
                ++tmp;
            }
        }
        next_warp_offset += __shfl_sync(0xFFFFFFFF, thread_offset, 31);
        
        thread_x += (blockDim.x * VECTORSIZE);
    }
}

template<int NWARPS_PER_ROW, int BLOCKSIZ_Y, int BLOCKSIZ_X, int BLOCKDIM_Y, int BLOCKDIM_X, int VECTORSIZE, bool K_ALIGNED>
__launch_bounds__(BLOCKSIZ_Y * BLOCKSIZ_X)
__global__ void spmm_accumulate
(
    int const *__restrict__ A_row_ptr,
    int const *__restrict__ A_col_idx,
    float const *__restrict__ A_vals,
    int const *__restrict__ A_sorted_rows,
    float const *__restrict__ B,
    float *__restrict__ C,
    int const M,
    int const N,
    int const K
)
{
    using VECTORTYPE = std::conditional_t<VECTORSIZE == 4, float4, std::conditional_t<VECTORSIZE == 2, float2, float>>;

    int constexpr BLOCKSIZ = BLOCKSIZ_Y * BLOCKSIZ_X;

    int constexpr WORK_UNIT_SIZ = 32 * NWARPS_PER_ROW;
    int constexpr N_WORK_UNITS = BLOCKSIZ / WORK_UNIT_SIZ;
    int constexpr WORK_UNIT_C_CHUNK = (BLOCKDIM_Y*BLOCKDIM_X) / N_WORK_UNITS;

    int constexpr C_WORK_UNIT_Y_N = BLOCKDIM_Y / N_WORK_UNITS;
    int constexpr C_NTHREADS_PER_ROW = BLOCKDIM_X / VECTORSIZE;

    static_assert((NWARPS_PER_ROW & (NWARPS_PER_ROW-1)) == 0, "NWARPS per row must be power of two.");
    static_assert((BLOCKSIZ & (BLOCKSIZ-1)) == 0, "BLOCKSIZ must be power of two.");
    static_assert((BLOCKSIZ_X % 32) == 0, "BLOCKSIZ_X must be multiple of 32 (warpsize).");
    static_assert((BLOCKDIM_X % VECTORSIZE) == 0, "BLOCKDIM_X must be divisible by VECTORSIZE");
    static_assert((VECTORSIZE*32 == BLOCKDIM_X), "A warp must have aligned copy per row");
    static_assert((N_WORK_UNITS <= BLOCKDIM_Y), "warps/WORK_UNITS are underutilized.");

    auto constexpr vector_0 = []__attribute__((always_inline)) -> VECTORTYPE
    {
        if constexpr(VECTORSIZE == 4) return float4{0.0f,0.0f,0.0f,0.0f};
        else if constexpr(VECTORSIZE == 2) return float2{0.0f,0.0f};
        else return 0.0f;
    };

    extern __shared__ __align__(alignof(float4)) unsigned char block_shmem[];
    __shared__ cuda::barrier<cuda::thread_scope_block> work_unit_bar[BLOCKSIZ/WORK_UNIT_SIZ];

    auto block = cg::this_thread_block();
    auto work_unit = cg::tiled_partition<WORK_UNIT_SIZ>(block);

    float (*C_work_unit_slab)[BLOCKDIM_X] = (float(*)[BLOCKDIM_X])&block_shmem[work_unit.meta_group_rank()*WORK_UNIT_C_CHUNK*sizeof(float)];
    
    int const C_THREAD_Y_SHARED = work_unit.thread_rank() / C_NTHREADS_PER_ROW;
    int const C_THREAD_X_SHARED = (work_unit.thread_rank() % C_NTHREADS_PER_ROW) * VECTORSIZE;
    int const C_WORK_UNIT_Y_OFFSET = work_unit.meta_group_rank() * C_WORK_UNIT_Y_N;
    #pragma unroll
    for(int i = 0; i < WORK_UNIT_C_CHUNK/WORK_UNIT_SIZ; ++i)
    {
        ((float*)C_work_unit_slab)[work_unit.thread_rank() + i*WORK_UNIT_SIZ] = 0.0f;
    }
    if(work_unit.thread_rank() == 0)
    {
        init(&work_unit_bar[work_unit.meta_group_rank()], NWARPS_PER_ROW);
    }
    block.sync();


    VECTORTYPE t_priv[C_WORK_UNIT_Y_N];
    #pragma unroll
    for(int i = 0; i < C_WORK_UNIT_Y_N; ++i)
    {
        t_priv[i] = vector_0();
    }

    int const C_BLOCK_Y_GLOB = blockIdx.y * BLOCKDIM_Y;
    int const C_BLOCK_X_GLOB = blockIdx.x * BLOCKDIM_X;
    int const A_WU_ROW = C_BLOCK_Y_GLOB + C_WORK_UNIT_Y_OFFSET;
    int const B_WU_COL = C_BLOCK_X_GLOB;

    auto ld_with_prefetch = []<typename T>(T &dst, T const *src) __attribute__((always_inline))
    {
        asm volatile("ld.global.nc.L2::256B.u32 %0, [%1];": "=r"(*reinterpret_cast<uint32_t*>(&dst)) : "l"((uintptr_t)src));
    };

    #pragma unroll
    for(int i = 0; i < C_WORK_UNIT_Y_N; ++i)
    {
        int WU_REAL_ROW;
        if(A_WU_ROW + i < M)
        {
            WU_REAL_ROW = A_sorted_rows[A_WU_ROW + i] & 0x0000FFFF;
        }
        else
        {
            continue;
        }
        int const WU_L = A_row_ptr[WU_REAL_ROW];
        int const WU_R = A_row_ptr[WU_REAL_ROW+1];
        int const WU_WORKSIZ = (WU_R - WU_L);
        int const WARP_CHUNK = WU_WORKSIZ / NWARPS_PER_ROW;
        int const WARP_OFFSET = (work_unit.thread_rank() / 32) * WARP_CHUNK;
        int const WARP_REM = WU_WORKSIZ % WARP_CHUNK;
        
        int const WARP_N = WARP_CHUNK + (((work_unit.thread_rank() / 32) == NWARPS_PER_ROW-1) ? WARP_REM : 0);
        
        int t_a_idx = work_unit.thread_rank() % 32;
        while(true)
        {
            int col_idx = -1;
            float val = 0.0f; 

            if(t_a_idx < WARP_N)
            {
                int glob_idx = WU_L + WARP_OFFSET + t_a_idx;
                if(glob_idx < WU_L + WARP_OFFSET + WARP_N && glob_idx < WU_R)
                {
                    // col_idx = A_col_idx[glob_idx];
                    // val = A_vals[glob_idx];
                    ld_with_prefetch(col_idx, &A_col_idx[glob_idx]);
                    ld_with_prefetch(val, &A_vals[glob_idx]);
                }
            }

            unsigned long packed = col_idx;
            packed <<= 32;
            packed |= __float_as_uint(val);

            #pragma unroll
            for(int t = 0; t < 32; ++t)
            {
                unsigned long const curr = __shfl_sync(0xFFFFFFFF, packed, t);
                int const curr_col = curr >> 32;
                float const curr_val = __uint_as_float(curr & 0x0FFFFFFFFul);

                if(curr_col == -1)
                {
                    goto ROW_DONE;
                }

                VECTORTYPE B_val;
                if constexpr(K_ALIGNED)
                {
                    B_val = *(VECTORTYPE const*)&B[curr_col*K + B_WU_COL + (work_unit.thread_rank() % 32) * VECTORSIZE];
                }
                else
                {
                    int const idx = B_WU_COL + (work_unit.thread_rank() % 32) * VECTORSIZE;

                    #pragma unroll
                    for(int p = 0; p < VECTORSIZE; ++p)
                    {
                        if(idx + p < K)
                        {
                            ((float*)&B_val)[p] = B[curr_col*K + idx + p];
                        }
                        else
                        {
                            break;
                        }
                    }
                }

                #pragma unroll
                for(int j = 0; j < VECTORSIZE; ++j)
                {
                    ((float*)&t_priv[i])[j] += curr_val * ((float*)&B_val)[j];
                }
            }

            t_a_idx += 32;
        }
        ROW_DONE:
    }

    if constexpr(NWARPS_PER_ROW > 1)
    {
        if(work_unit.thread_rank() % 32 == 0)
        {
            work_unit_bar[work_unit.meta_group_rank()].arrive_and_wait();
        }
        __syncwarp();

        #pragma unroll
        for(int i = 0; i < C_WORK_UNIT_Y_N; ++i)
        {
            #pragma unroll
            for(int j = 0; j < VECTORSIZE; ++j)
            {
                atomicAdd_block(&C_work_unit_slab[i][(work_unit.thread_rank()%32)*VECTORSIZE + j^(VECTORSIZE-1)], ((float*)&t_priv[i])[j]);
            }
        }

        if(work_unit.thread_rank() % 32 == 0)
        {
            work_unit_bar[work_unit.meta_group_rank()].arrive_and_wait();
        }
        __syncwarp();

        if((work_unit.thread_rank() / 32) == 0)
        {
            #pragma unroll
            for(int i = 0; i < C_WORK_UNIT_Y_N; ++i)
            {
                #pragma unroll
                for(int j = 0; j < VECTORSIZE; ++j)
                {
                    ((float*)&t_priv[i])[j] = C_work_unit_slab[i][(work_unit.thread_rank()%32)*VECTORSIZE + j^(VECTORSIZE-1)];
                }
            }
        }
    }

    if((work_unit.thread_rank() / 32) == 0)
    {
        #pragma unroll
        for(int i = 0; i < C_WORK_UNIT_Y_N; ++i)
        {
            int WU_REAL_ROW;
            if(A_WU_ROW + i < M)
            {
                WU_REAL_ROW = A_sorted_rows[A_WU_ROW+i] & 0x0000FFFF;
            }
            else
            {
                continue;
            }
            if constexpr(K_ALIGNED)
            {
                *(VECTORTYPE*)&C[(WU_REAL_ROW)*K + C_BLOCK_X_GLOB + C_THREAD_X_SHARED] = t_priv[i];
            }
            else
            {
                int const idx = C_BLOCK_X_GLOB + C_THREAD_X_SHARED;

                #pragma unroll
                for(int p = 0; p < VECTORSIZE; ++p)
                {
                    if(idx + p < K)
                    {
                        C[(WU_REAL_ROW)*K + idx + p] = ((float*)&t_priv[i])[p];
                    }
                    else
                    {
                        break;
                    }
                }
            }
        }
    }
}

namespace
{

struct comp
{
    __device__ constexpr bool operator()(int const &a, int const &b) const noexcept
    {
        return (a >> 16) < (b >> 16);
    }
};

}

extern "C" void solve(const float* A, const float *B, float *C, int M, int N, int K, int nnz) 
{
    auto KERNEL_CHECK = [](std::string_view MSG) __attribute__((always_inline))
    {
        cudaDeviceSynchronize();
        if(cudaGetLastError() != cudaSuccess)
        {
            std::cout << "Error:\n";
            std::cout << MSG << "\n";
            std::exit(1);
        }
    };

    cudaEvent_t convert_start, convert_end, accumulate_end;
    cudaEventCreate(&convert_start);
    cudaEventCreate(&convert_end);
    cudaEventCreate(&accumulate_end);

    cudaEventRecord(convert_start);

    int *row_ptr;
    int *col_idx;
    int *iter_ptr;
    float *vals;
    int *sorted_rows;
    cudaMalloc(&row_ptr, sizeof(int) * (M+1));
    cudaMalloc(&col_idx, sizeof(int) * nnz);
    cudaMalloc(&vals, sizeof(float) * nnz);
    cudaMalloc(&sorted_rows, sizeof(int) * M);

    cudaMemset(&row_ptr[M], 0, sizeof(int));

    {
        dim3 blocksiz{32, 16};
        dim3 gridsiz{1, (M+blocksiz.y-1)/(blocksiz.y)};
        if(N % 4 == 0)
        {
            scan_row_ptr<4><<<gridsiz,blocksiz>>>(A,M,N, row_ptr, sorted_rows);
        }
        else
        {
            scan_row_ptr<<<gridsiz,blocksiz>>>(A,M,N, row_ptr, sorted_rows);
        }
    }

    KERNEL_CHECK("scan_row_ptr");

    thrust::sort(thrust::device, sorted_rows, sorted_rows+M, comp());

    KERNEL_CHECK("sort sorted_rows");

    thrust::exclusive_scan(thrust::device, row_ptr, row_ptr+M+1, row_ptr);

    KERNEL_CHECK("exclusive scan row_ptr");
    
    {
        dim3 blocksiz{32,16};
        dim3 gridsiz{1, (M+blocksiz.y-1)/(blocksiz.y)};
        if(N % 4 == 0)
        {
            scan_val_col_idx<4><<<gridsiz, blocksiz>>>(A,M,N,row_ptr,col_idx,vals);
        }
        else
        {
            scan_val_col_idx<<<gridsiz, blocksiz>>>(A,M,N,row_ptr,col_idx,vals);
        }
    }

    cudaEventRecord(convert_end);
    KERNEL_CHECK("scan_val_col_idx");

    if(M == 4096 && N == 2048 && K == 512)
    {
        int constexpr NWARPS_PER_ROW = 2;
        int constexpr BLOCKSIZ_Y = 32;
        int constexpr BLOCKSIZ_X = 32;
        int constexpr BLOCKDIM_Y = 16;
        int constexpr BLOCKDIM_X = 128;
        int constexpr VECTORSIZE = 4;

        dim3 blocksiz{BLOCKSIZ_X, BLOCKSIZ_Y};
        dim3 gridsiz{(unsigned)(K+BLOCKDIM_X-1)/BLOCKDIM_X, (unsigned)(M+BLOCKDIM_Y-1)/BLOCKDIM_Y};

        int constexpr shmemsiz = BLOCKDIM_Y * BLOCKDIM_X * sizeof(float);
        spmm_accumulate<NWARPS_PER_ROW,BLOCKSIZ_Y,BLOCKSIZ_X,BLOCKDIM_Y,BLOCKDIM_X,VECTORSIZE,true><<<gridsiz, blocksiz, shmemsiz>>>
        (
            row_ptr,
            col_idx,
            vals,
            sorted_rows,
            B,
            C,
            M, N, K
        );
    }
    else
    {
        int constexpr NWARPS_PER_ROW = 1;
        int constexpr BLOCKSIZ_Y = 8;
        int constexpr BLOCKSIZ_X = 32;
        int constexpr BLOCKDIM_Y = 32;
        int constexpr BLOCKDIM_X = 32;
        int constexpr VECTORSIZE = 1;

        dim3 blocksiz{BLOCKSIZ_X, BLOCKSIZ_Y};
        dim3 gridsiz{(unsigned)(K+BLOCKDIM_X-1)/BLOCKDIM_X, (unsigned)(M+BLOCKDIM_Y-1)/BLOCKDIM_Y};

        int constexpr shmemsiz = BLOCKDIM_Y * BLOCKDIM_X * sizeof(float);
        if(K % BLOCKDIM_X == 0)
        {
            spmm_accumulate<NWARPS_PER_ROW,BLOCKSIZ_Y,BLOCKSIZ_X,BLOCKDIM_Y,BLOCKDIM_X,VECTORSIZE,true><<<gridsiz, blocksiz, shmemsiz>>>
            (
                row_ptr,
                col_idx,
                vals,
                sorted_rows,
                B,
                C,
                M, N, K
            );
        }
        else
        {
            spmm_accumulate<NWARPS_PER_ROW,BLOCKSIZ_Y,BLOCKSIZ_X,BLOCKDIM_Y,BLOCKDIM_X,VECTORSIZE,false><<<gridsiz, blocksiz, shmemsiz>>>
            (
                row_ptr,
                col_idx,
                vals,
                sorted_rows,
                B,
                C,
                M, N, K
            );
        }
    }

    cudaEventRecord(accumulate_end);
    KERNEL_CHECK("spmm_accumulate");
    cudaDeviceSynchronize();

    float convert_dur;
    cudaEventElapsedTime(&convert_dur, convert_start, convert_end);
    std::printf("conversion to jds took %.2fms.\n", convert_dur);

    float accumulate_dur;
    cudaEventElapsedTime(&accumulate_dur, convert_end, accumulate_end);
    std::printf("accumulation took %.2fms\n", accumulate_dur);
}

void cusparse_spmm(const float* A, const float *B, float *C, int M, int N, int K, int nnz) 
{
    auto KERNEL_CHECK = [](std::string_view MSG) __attribute__((always_inline))
    {
        // cudaDeviceSynchronize();
        // if(cudaGetLastError() != cudaSuccess)
        // {
        //     std::cout << "Error:\n";
        //     std::cout << MSG << "\n";
        //     std::exit(1);
        // }
    };

    cudaEvent_t convert_start, convert_end, accumulate_end;
    cudaEventCreate(&convert_start);
    cudaEventCreate(&convert_end);
    cudaEventCreate(&accumulate_end);

    cudaEventRecord(convert_start);

    int *row_ptr;
    int *col_idx;
    float *vals;
    int *sorted_rows;
    cudaMalloc(&row_ptr, sizeof(int) * (M+1));
    cudaMalloc(&col_idx, sizeof(int) * nnz);
    cudaMalloc(&vals, sizeof(float) * nnz);
    cudaMalloc(&sorted_rows, sizeof(int) * M);

    cudaMemset(&row_ptr[M], 0, sizeof(int));

    {
        dim3 blocksiz{32, 16};
        dim3 gridsiz{1, (M+blocksiz.y-1)/(blocksiz.y)};
        if(N % 4 == 0)
        {
            scan_row_ptr<4><<<gridsiz,blocksiz>>>(A,M,N, row_ptr, sorted_rows);
        }
        else
        {
            scan_row_ptr<<<gridsiz,blocksiz>>>(A,M,N, row_ptr, sorted_rows);
        }
    }

    KERNEL_CHECK("scan_row_ptr");

    thrust::sort(thrust::device, sorted_rows, sorted_rows+M, comp());

    KERNEL_CHECK("sort sorted_rows");

    thrust::exclusive_scan(thrust::device, row_ptr, row_ptr+M+1, row_ptr);

    KERNEL_CHECK("exclusive scan row_ptr");
    
    {
        dim3 blocksiz{32,16};
        dim3 gridsiz{1, (M+blocksiz.y-1)/(blocksiz.y)};
        if(N % 4 == 0)
        {
            scan_val_col_idx<4><<<gridsiz, blocksiz>>>(A,M,N,row_ptr,col_idx,vals);
        }
        else
        {
            scan_val_col_idx<<<gridsiz, blocksiz>>>(A,M,N,row_ptr,col_idx,vals);
        }
    }

    cudaEventRecord(convert_end);
    KERNEL_CHECK("scan_val_col_idx");
    cudaDeviceSynchronize();

    float dur;
    cudaEventElapsedTime(&dur, convert_start, convert_end);
    std::printf("conversion to jds took %.2fms.\n", dur);

    cudaEvent_t cusparse_spmm_begin, cusparse_spmm_end;
    cudaEventCreate(&cusparse_spmm_begin);
    cudaEventCreate(&cusparse_spmm_end);

    cusparseHandle_t handle;
    cusparseCreate(&handle);

    cusparseConstSpMatDescr_t matA;
    cusparseConstDnMatDescr_t matB;
    cusparseDnMatDescr_t matC;

    cudaEventRecord(cusparse_spmm_begin);

    cusparseCreateConstCsr(&matA, M, N, nnz, row_ptr, col_idx, vals, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, CUDA_R_32F);
    cusparseCreateConstDnMat(&matB, N, K, K, B, CUDA_R_32F, CUSPARSE_ORDER_ROW);
    cusparseCreateDnMat(&matC, M, K, K, C, CUDA_R_32F, CUSPARSE_ORDER_ROW);

    std::size_t bufsiz;
    float alpha = 1.0f;
    float beta = 0.0f;
    cusparseSpMM_bufferSize(handle, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE, &alpha, matA, matB, &beta, matC, CUDA_R_32F, CUSPARSE_SPMM_CSR_ALG2, &bufsiz);
    
    void *buf;
    cudaMalloc(&buf, bufsiz);

    cusparseSpMM_preprocess(handle, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE, &alpha, matA, matB, &beta, matC, CUDA_R_32F, CUSPARSE_SPMM_CSR_ALG2, buf);
    cusparseSpMM(handle, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE, &alpha, matA, matB, &beta, matC, CUDA_R_32F, CUSPARSE_SPMM_CSR_ALG2, buf);

    cudaEventRecord(cusparse_spmm_end);
    cudaDeviceSynchronize();

    float cusparse_spmm_dur;
    cudaEventElapsedTime(&cusparse_spmm_dur, cusparse_spmm_begin, cusparse_spmm_end);

    std::printf("cusparseSpMM took %.2fms\n", cusparse_spmm_dur);
}

void randomizer(float *dev_f, int len)
{
    std::random_device rd;
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::mt19937 gen(rd());

    std::vector<float> tmp(len);
    // #pragma omp parallel for simd num_threads(4)
    for(int i = 0; i < len; ++i)
    {
        tmp[i] = dist(gen);
    }
    cudaMemcpy(dev_f, tmp.data(), sizeof(float) * len, cudaMemcpyHostToDevice);
}

void randomizer_sparse(float *arr, int len, int *nnz)
{
    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_real_distribution<float> dist(1.0f, 10.0f);
    std::uniform_real_distribution<float> prob(0.0f, 1.0f);

    std::vector<float> tmp(len, 0.0f);

    int cnt = 0;
    for(std::size_t i = 0; i < len; ++i)
    {
        if(prob(gen) > 0.65f)
        {
            tmp[i] = dist(gen);
            ++cnt;
        }
    }
    *nnz = cnt;
    cudaMemcpy(arr, tmp.data(), sizeof(float) * len, cudaMemcpyHostToDevice);
    cudaDeviceSynchronize();

    std::printf("filled: %f%%\n", (float)cnt/(len)*100.0f);
}

bool verify(float *d0, float *d1, int rows, int cols)
{
    std::vector<float> D0(rows*cols), D1(rows*cols);
    cudaMemcpy(D0.data(), d0, sizeof(float) * rows * cols, cudaMemcpyDeviceToHost);
    cudaMemcpy(D1.data(), d1, sizeof(float) * rows * cols, cudaMemcpyDeviceToHost);

    for(int i = 0; i < rows; ++i)
    {
        for(int j = 0; j < cols; ++j)
        {
            int idx = i * cols + j;
            if(std::abs(D0[idx] - D1[idx]) > 0.1f)
            {
                std::printf("error at row: %d; col: %d\ncustom: %.7f; cusparse: %.7f\n", i, j, D0[idx], D1[idx]);
                return false;
            }
        }
    }

    return true;
}

int main()
{
    int constexpr M = 4096;
    int constexpr N = 2048;
    int constexpr K = 512;

    float *dA, *dB, *dC0, *dC1;
    cudaMalloc(&dA, sizeof(float) * M * N);
    cudaMalloc(&dB, sizeof(float) * N * K);
    cudaMalloc(&dC0, sizeof(float) * M * K);
    cudaMalloc(&dC1, sizeof(float) * M * K);

    // randomizer(dA, M * K);
    int nnz;
    randomizer_sparse(dA, M*N, &nnz);
    randomizer(dB, N*K);

    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    unsigned char *l2;
    cudaMalloc(&l2, prop.l2CacheSize);
    cudaMemset(l2, 0, prop.l2CacheSize);

    std::printf("\n\nCUSPARSE.\n");
    cusparse_spmm(dA, dB, dC1, M, N, K, nnz);
    
    cudaMemset(l2, 0, prop.l2CacheSize);

    std::printf("CUSTOM.\n");
    solve(dA, dB, dC0, M, N, K, nnz);

    bool correct = verify(dC0, dC1, M, K);
    if(correct)
    {
        std::printf("\nresult verified.\n");
    }

    return 0;
}