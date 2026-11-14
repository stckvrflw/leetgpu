/*
Name: Petrus E. Manurung
gh: stckvrflw
MIT License
*/

#include <algorithm>
#include <chrono>
#include <numeric>
#include <random>
#include <cstdio>
#include <vector>

#include <cuda_runtime.h>
#include <cooperative_groups.h>
#include <cooperative_groups/scan.h>
#include <cub/device/device_scan.cuh>

#include <cusparse.h>

namespace cg = cooperative_groups;


__launch_bounds__(512)
__global__ void scan_row_ptr(float const *__restrict__ A, int M, int N, int *__restrict__ row_ptr)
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
    }
}

__launch_bounds__(512)
__global__ void scan_val_col_idx(float const *__restrict__ A, int M, int N, int const *__restrict__ row_ptr, int *__restrict__ col_idx, float *__restrict__ vals)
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

__launch_bounds__(256)
__global__ void scan_iter_ptr(int const *__restrict__ sorted_row_siz, int *__restrict__ iter_ptr, int const largest_row_nnz, int const M)
{
    int thread_glob_id = blockDim.x * blockIdx.x + threadIdx.x;
    if(thread_glob_id >= largest_row_nnz) return;
    
    int count = 0;
    for(int r = 0; r < M; ++r)
    {
        if(thread_glob_id < sorted_row_siz[r])
        {
            ++count;
        }
        else
        {
            break;
        }
    }

    iter_ptr[thread_glob_id] = count;
}

__launch_bounds__(1024)
__global__ void to_jds
(
    int const *__restrict__ row_ptr,
    int const *__restrict__ col_idx,
    float const *__restrict__ vals,
    int const *__restrict__ sorted_rows,
    int const *__restrict__ iter_ptr,
    int const M, // num rows
    int const nnz,
    int *__restrict__ col_idx_jds,
    float *__restrict__ vals_jds
)
{
    __shared__ float block_vals[32][32+1];
    __shared__ int block_col_idx[32][32+1];
    __shared__ __align__(alignof(ulong4)) int block_per_row_count[32];

    auto block = cg::this_thread_block();

    if(block.thread_rank() < 32)
    {
        block_per_row_count[block.thread_rank()] = 0;
    }
    __syncthreads();

    int thread_y = blockIdx.y * blockDim.y + threadIdx.y;
    int const thread_x = blockIdx.x * blockDim.x + threadIdx.x;

    int iter_count = 0;
    while(thread_y < M)
    {
        int const real_row = sorted_rows[thread_y];
        int const thread_idx = row_ptr[real_row] + thread_x;
        if(thread_idx < row_ptr[real_row+1] && thread_idx < nnz)
        {
            float val = vals[thread_idx];
            int colidx = col_idx[thread_idx];
            
            block_vals[threadIdx.x][threadIdx.y] = val;
            block_col_idx[threadIdx.x][threadIdx.y] = colidx;

            atomicAdd_block(&block_per_row_count[threadIdx.x], 1);
        }

        __syncthreads();

        if(threadIdx.y < block_per_row_count[threadIdx.x])
        {
            int jds_idx = iter_ptr[thread_x] + iter_count*blockDim.y + threadIdx.y;

            col_idx_jds[jds_idx] = block_col_idx[threadIdx.x][threadIdx.y];
            vals_jds[jds_idx] = block_vals[threadIdx.x][threadIdx.y];
        }
        __syncthreads();

        cg::invoke_one(block, [&](){
            ulong4 tmp = {0,0,0,0};
            #pragma unroll
            for(int i = 0; i < 4; ++i)
            {
                *reinterpret_cast<ulong4*>(&block_per_row_count[i*8]) = tmp;
            }
        });
        __syncthreads();

        ++iter_count;
        thread_y += blockDim.y;
    }
}

__global__ void jds_spmv_accumulate
(
    int const *__restrict__ sorted_rows,
    int const *__restrict__ iter_ptr,
    int const *__restrict__ col_idx_jds,
    float const *__restrict__ vals_jds,
    float const *__restrict__ X,
    float *__restrict__ Y,
    int const M,
    int const N,
    int const n_iter
)
{
    int const thread_glob_id = blockDim.x * blockIdx.x + threadIdx.x;

    if(thread_glob_id >= M) return;

    int thread_row = sorted_rows[thread_glob_id];
    int thread_curr_id = thread_glob_id;
    for(int iter = 0; iter < n_iter; ++iter)
    {
        int next_offset = iter_ptr[iter+1];
        // int thread_jds_idx = thread_curr_id;

        if(thread_curr_id >= next_offset) break;

        Y[thread_row] += vals_jds[thread_curr_id] * X[col_idx_jds[thread_curr_id]];

        thread_curr_id = next_offset + thread_glob_id;
    }
}

__global__ void spmv_csr
(
    int const *__restrict__ row_ptr, 
    int const *__restrict__ col_idx, 
    float const *__restrict__ vals, 
    float const *__restrict__ X, 
    float *__restrict__ Y, 
    int const M, int const N, int const nnz
)
{
    __shared__ float warp_tmp[8];
    auto block = cg::this_thread_block();
    auto warp = cg::tiled_partition<32>(block);

    int const warp_row = blockIdx.x * (blockDim.x / 32) + warp.meta_group_rank();
    if(warp_row >= M) return;

    if(warp.thread_rank() == 0)
    {
        warp_tmp[warp.meta_group_rank()] = 0.0f;
    }
    __syncwarp();

    for(int i = row_ptr[warp_row] + warp.thread_rank(); i < row_ptr[warp_row+1]; i += 32)
    {
        int t_col = col_idx[i];
        float t_val = vals[i];
        atomicAdd_block(&warp_tmp[warp.meta_group_rank()], t_val * X[t_col]);
    }
    __syncwarp();

    if(warp.thread_rank() == 0)
    {
        Y[warp_row] = warp_tmp[warp.meta_group_rank()];
    }
}

extern "C" void solve_csr(const float* A, const float* x, float* y, int M, int N, int nnz)
{
    int *row_ptr;
    int *col_idx;
    float *vals;
    cudaMalloc(&row_ptr, sizeof(int) * (M+1));
    cudaMalloc(&col_idx, sizeof(int) * nnz);
    cudaMalloc(&vals, sizeof(float) * nnz);

    cudaMemset(row_ptr, 0, sizeof(int) * (M+1));
    cudaMemset(col_idx, 0, sizeof(int) * nnz);
    cudaMemset(vals, 0, sizeof(float) * nnz);

    {
        dim3 blocksiz{32, 16};
        dim3 gridsiz{1, (M+blocksiz.y-1)/(blocksiz.y)};
        scan_row_ptr<<<gridsiz,blocksiz>>>(A,M,N, row_ptr);
        cudaDeviceSynchronize();
    }

    std::vector<int> row_ptr_cpu(M+1);
    row_ptr_cpu[M] = 0;
    cudaMemcpy(row_ptr_cpu.data(), row_ptr, sizeof(int) * (M+1), cudaMemcpyDeviceToHost);
    std::exclusive_scan(row_ptr_cpu.begin(), row_ptr_cpu.end(), row_ptr_cpu.begin(), 0);
    cudaMemcpy(row_ptr, row_ptr_cpu.data(), sizeof(int) * (M+1), cudaMemcpyHostToDevice);

    {
        dim3 blocksiz{32,16};
        dim3 gridsiz{1, (M+blocksiz.y-1)/(blocksiz.y)};
        scan_val_col_idx<<<gridsiz, blocksiz>>>(A,M,N,row_ptr,col_idx,vals);
    }

    dim3 blocksiz{256};
    dim3 gridsiz{(unsigned)(M+8-1)/(8)};
    spmv_csr<<<gridsiz,blocksiz>>>(row_ptr, col_idx, vals, x, y, M, N, nnz);
    cudaDeviceSynchronize();
}

// A, x, y are device pointers
extern "C" void solve_jds(const float* A, const float* x, float* y, int M, int N, int nnz, int **csr_row_ptr, int **csr_col_idx, float **csr_vals) 
{
    int *row_ptr;
    int *col_idx;
    int *iter_ptr;
    float *vals;
    int *sorted_rows;
    cudaMalloc(&row_ptr, sizeof(int) * (M+1));
    cudaMalloc(&col_idx, sizeof(int) * nnz);
    cudaMalloc(&vals, sizeof(float) * nnz);
    cudaMalloc(&sorted_rows, sizeof(int) * M);

    cudaMemset(row_ptr, 0, sizeof(int) * (M+1));

    cudaMemset(col_idx, 0, sizeof(int) * nnz);
    cudaMemset(vals, 0, sizeof(float) * nnz);
    cudaMemset(y, 0, sizeof(float) * M);

    {
        dim3 blocksiz{32, 16};
        dim3 gridsiz{1, (M+blocksiz.y-1)/(blocksiz.y)};
        scan_row_ptr<<<gridsiz,blocksiz>>>(A,M,N, row_ptr);
    }

    cudaDeviceSynchronize();

    std::vector<int> row_ptr_cpu(M+1);
    cudaMemcpy(row_ptr_cpu.data(), row_ptr, sizeof(int) * (M+1), cudaMemcpyDeviceToHost);
    std::vector<std::size_t> sorted_rows_tmp(M);
    for(std::size_t i = 0; i < M; ++i)
    {
        sorted_rows_tmp[i] = (i << 32) | row_ptr_cpu[i];
    }
    std::sort(sorted_rows_tmp.begin(), sorted_rows_tmp.end(), [](std::size_t a, std::size_t b){return (int)a > (int)b;});

    std::vector<int> sorted_rows_cpu(M);
    std::vector<int> sorted_rows_size(M);
    for(std::size_t i = 0; i < M; ++i)
    {
        sorted_rows_cpu[i] = sorted_rows_tmp[i] >> 32;
        sorted_rows_size[i] = (int) sorted_rows_tmp[i];
    }

    cudaMemcpy(sorted_rows, sorted_rows_cpu.data(), sizeof(int) * M, cudaMemcpyHostToDevice);

    int largest_row_nnz = (int) sorted_rows_size[0];
    cudaMalloc(&iter_ptr, sizeof(int) * (largest_row_nnz+1));
    cudaMemset(iter_ptr, 0, sizeof(int)*(largest_row_nnz+1));
    {
        int *sorted_row_siz_gpu;
        cudaMalloc(&sorted_row_siz_gpu, sizeof(int) * M);
        cudaMemcpy(sorted_row_siz_gpu, sorted_rows_size.data(), sizeof(int) * M, cudaMemcpyHostToDevice);

        dim3 blocksiz{256};
        dim3 gridsiz{(largest_row_nnz+blocksiz.x-1)/(blocksiz.x)};
        scan_iter_ptr<<<gridsiz, blocksiz>>>(sorted_row_siz_gpu, iter_ptr, largest_row_nnz, M);

    }

    // {
    //     void *d_temp_storage = nullptr;
    //     std::size_t temp_storage_bytes = 0;
    //     cub::DeviceScan::ExclusiveSum(d_temp_storage, temp_storage_bytes, row_ptr, row_ptr, M+1);
    //     cudaMalloc(&d_temp_storage, temp_storage_bytes);
    //     cub::DeviceScan::ExclusiveSum(d_temp_storage, temp_storage_bytes, row_ptr, row_ptr, M+1);
    // }

    row_ptr_cpu[M] = 0;
    std::exclusive_scan(row_ptr_cpu.begin(), row_ptr_cpu.end(), row_ptr_cpu.begin(), 0);
    cudaMemcpy(row_ptr, row_ptr_cpu.data(), sizeof(int) * (M+1), cudaMemcpyHostToDevice);
    
    {
        dim3 blocksiz{32,16};
        dim3 gridsiz{1, (M+blocksiz.y-1)/(blocksiz.y)};
        scan_val_col_idx<<<gridsiz, blocksiz>>>(A,M,N,row_ptr,col_idx,vals);
    }

    // {
    //     void *d_temp_storage = nullptr;
    //     std::size_t temp_storage_bytes = 0;
    //     cub::DeviceScan::ExclusiveSum(d_temp_storage, temp_storage_bytes, iter_ptr, iter_ptr, (largest_row_nnz+1));
    //     cudaMalloc(&d_temp_storage, temp_storage_bytes);
    //     cub::DeviceScan::ExclusiveSum(d_temp_storage, temp_storage_bytes, iter_ptr, iter_ptr, (largest_row_nnz+1));
    // }

    cudaDeviceSynchronize();

    std::vector<int> iter_ptr_cpu(largest_row_nnz+1);
    cudaMemcpy(iter_ptr_cpu.data(), iter_ptr, sizeof(int) * (largest_row_nnz+1), cudaMemcpyDeviceToHost);
    iter_ptr_cpu[largest_row_nnz] = 0;
    std::exclusive_scan(iter_ptr_cpu.begin(), iter_ptr_cpu.end(), iter_ptr_cpu.begin(), 0);
    cudaMemcpy(iter_ptr, iter_ptr_cpu.data(), sizeof(int) * (largest_row_nnz+1), cudaMemcpyHostToDevice);

    int *col_idx_jds;
    float *vals_jds;
    cudaMalloc(&col_idx_jds, sizeof(int) * nnz);
    cudaMalloc(&vals_jds, sizeof(float) * nnz);
    {
        dim3 blocksiz{32,32};
        dim3 gridsiz{(largest_row_nnz+blocksiz.x-1)/(blocksiz.x), 1};
        to_jds<<<gridsiz, blocksiz>>>(row_ptr,col_idx,vals,sorted_rows,iter_ptr,M,nnz,col_idx_jds,vals_jds);
    }

    dim3 blocksiz{256};
    dim3 gridsiz{(M+blocksiz.x-1)/(blocksiz.x)};
    jds_spmv_accumulate<<<gridsiz,blocksiz>>>(sorted_rows,iter_ptr,col_idx_jds,vals_jds,x,y,M,N,largest_row_nnz);

    cudaDeviceSynchronize();

    *csr_row_ptr = row_ptr;
    *csr_col_idx = col_idx;
    *csr_vals = vals;
}

void randomize(float *arr, int len)
{
    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_real_distribution<float> dist(-10.0f, 10.0f);

    for(std::size_t i = 0; i < len; ++i)
    {
        arr[i] = dist(gen);
    }
}

void randomize_sparse(float *arr, int len, int *nnz)
{
    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_real_distribution<float> dist(-10.0f, 10.0f);
    std::uniform_real_distribution<float> prob(0.0f, 1.0f);

    int cnt = 0;
    for(std::size_t i = 0; i < len; ++i)
    {
        if(prob(gen) >= 0.6f)
        {
            arr[i] = dist(gen);
            ++cnt;
        }
    }
    *nnz = cnt;

    std::printf("filled: %f%%\n", (float)cnt/(len)*100.0f);
}

void cusparse_spmv
(
    int *d_rowptr,
    int *d_colidx,
    float *d_vals,
    float *d_X,
    float *d_Y,
    int M,
    int N,
    int nnz
)
{
    cusparseHandle_t handle;
    cusparseSpMatDescr_t matA;
    cusparseDnVecDescr_t vecX, vecY;
    void *dbuffer = nullptr;
    std::size_t buffersize = 0;

    cusparseCreate(&handle);
    cusparseCreateCsr(&matA, M, N, nnz, d_rowptr, d_colidx, d_vals, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, CUDA_R_32F);
    cusparseCreateDnVec(&vecX, N, d_X, CUDA_R_32F);
    cusparseCreateDnVec(&vecY, M, d_Y, CUDA_R_32F);
    
    float alpha = 1.0f;
    float beta = 0.0f;
    cusparseSpMV_bufferSize(handle, CUSPARSE_OPERATION_NON_TRANSPOSE, &alpha, matA, vecX, &beta, vecY, CUDA_R_32F, CUSPARSE_SPMV_ALG_DEFAULT, &buffersize);
    cudaMalloc(&dbuffer, buffersize);
    cusparseSpMV(handle, CUSPARSE_OPERATION_NON_TRANSPOSE, &alpha, matA, vecX, &beta, vecY, CUDA_R_32F, CUSPARSE_SPMV_ALG_DEFAULT, dbuffer);

    cudaFree(dbuffer);
    cusparseDestroyDnVec(vecY);
    cusparseDestroyDnVec(vecX);
    cusparseDestroySpMat(matA);
    cusparseDestroy(handle);
}

#define M 1000
#define N 10000

int main()
{
    // std::vector<float> A = {1,0,0,0,0,2,0,0,0,0,3,0};
    // std::vector<float> X = {1,2,3,4};

    std::vector<float> A(M*N,0.0f);
    std::vector<float> X(N);

    int nnz = 0;
    randomize_sparse(A.data(), M*N, &nnz);
    randomize(X.data(), N);


    float *gpuA, *gpuX, *gpuY;
    cudaMalloc(&gpuA, sizeof(float) * M*N);
    cudaMalloc(&gpuX, sizeof(float) * N);
    cudaMalloc(&gpuY, sizeof(float) * M);

    cudaMemcpy(gpuA, A.data(), sizeof(float) *M*N, cudaMemcpyHostToDevice);
    cudaMemcpy(gpuX, X.data(), sizeof(float) *N, cudaMemcpyHostToDevice);

    int *csr_rowptr;
    int *csr_colidx;
    float *csr_vals;

    auto start = std::chrono::high_resolution_clock::now();
    solve_jds(gpuA,gpuX,gpuY,M,N,nnz, &csr_rowptr, &csr_colidx, &csr_vals);
    auto end = std::chrono::high_resolution_clock::now();

    auto dur = std::chrono::duration<float, std::milli>(end-start);
    std::printf("jds spmv took %fms\n", dur.count());

    std::vector<float> gpuresY(M);
    cudaMemcpy(gpuresY.data(), gpuY, sizeof(float)*M, cudaMemcpyDeviceToHost);

    float *spmv_csr_gpuY;
    cudaMalloc(&spmv_csr_gpuY, sizeof(float) * M);
    start = std::chrono::high_resolution_clock::now();
    solve_csr(gpuA,gpuX,spmv_csr_gpuY,M,N,nnz);
    end = std::chrono::high_resolution_clock::now();
    
    dur = std::chrono::duration<float, std::milli>(end-start);
    std::printf("spmv_csr_gpu took %fms\n", dur.count());

    std::vector<float> spmv_csr_cpu(M);
    cudaMemcpy(spmv_csr_cpu.data(), spmv_csr_gpuY, sizeof(float) * M, cudaMemcpyDeviceToHost);

    float *cusparseY_gpu;
    cudaMalloc(&cusparseY_gpu, sizeof(float) * M);

    start = std::chrono::high_resolution_clock::now();
    cusparse_spmv(csr_rowptr, csr_colidx, csr_vals, gpuX, cusparseY_gpu, M, N, nnz);
    end = std::chrono::high_resolution_clock::now();

    dur = std::chrono::duration<float, std::milli>(end-start);
    std::printf("cusparse spmv csr took %fms\n", dur.count());

    std::vector<float> cusparseresY(M);
    cudaMemcpy(cusparseresY.data(), cusparseY_gpu, sizeof(float) * M, cudaMemcpyDeviceToHost);

    int errcount = 0;
    for(int i = 0; i < M; ++i)
    {
        if(std::abs(cusparseresY[i] - spmv_csr_cpu[i]) >= 1e-1f)
        {
            ++errcount;
            std::printf("error cusparse vs spmv_csr_gpu at idx %d:\ncusparse: %f spmv_csr_gpu: %f\n", i, cusparseresY[i], spmv_csr_cpu[i]);
            goto CLEANUP;
            // ++errcount;
        }
        // std::printf("%f ", gpuresY[i]);
    }
    std::printf("spmv verified.\n");
    std::printf("errcount: %d\n", errcount);

CLEANUP:
    cudaFree(spmv_csr_gpuY);
    cudaFree(csr_vals);
    cudaFree(csr_colidx);
    cudaFree(csr_rowptr);

    cudaFree(cusparseY_gpu);
    cudaFree(gpuY);
    cudaFree(gpuX);
    cudaFree(gpuA);
}