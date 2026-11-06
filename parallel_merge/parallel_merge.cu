/*
Name: Petrus E. Manurung
gh: stckvrflw
MIT License
solution from pmpp
*/

#include <cstdio>
#include <vector>
#include <algorithm>

#include <cuda_runtime.h>

__device__ __forceinline__ int co_rank(int k, float const *__restrict__ A, int m, float const *__restrict__ B, int n)
{
    int i = min(k, m);
    int j = k-i;
    int i_low = max(0, k-n);
    int j_low = max(0, k-m);
    int delta;
    while(true)
    {
        if(i>0 && j<n && A[i-1]>B[j])
        {
            delta = (i-i_low+1)/2;
            j_low = j;
            j += delta;
            i -= delta;
        }
        else if(j>0 && i<m && B[j-1]>=A[i])
        {
            delta = (j-j_low+1)/2;
            i_low = i;
            i += delta;
            j -= delta;
        }
        else
        {
            break;
        }
    }

    return i;
}

__device__ __forceinline__ void merge_seq
(
    float const *__restrict__ A, 
    int A_begin, int A_end, 
    float const *__restrict__ B, 
    int B_begin, int B_end, 
    float *__restrict__ C,
    int C_begin
)
{
    while(A_begin < A_end && B_begin < B_end)
    {
        if(A[A_begin] <= B[B_begin])
        {
            C[C_begin++] = A[A_begin++];
        }
        else
        {
            C[C_begin++] = B[B_begin++];
        }
    }
    while(A_begin < A_end)
    {
        C[C_begin++] = A[A_begin++];
    }
    while(B_begin < B_end)
    {
        C[C_begin++] = B[B_begin++];
    }
}

__global__ void merge(float const *__restrict__ A, int m, float const *__restrict__ B, int n, float *__restrict__ C)
{
    unsigned t_glob_id = blockIdx.x*blockDim.x + threadIdx.x;
    int t_chunk = ceil((float)(m+n)/(blockDim.x*gridDim.x));
    int k_begin = t_glob_id * t_chunk;
    int k_end = min(m+n, (t_glob_id+1)*t_chunk);
    int i_begin = co_rank(k_begin, A, m, B, n);
    int i_end = co_rank(k_end, A, m, B, n);
    int j_begin = k_begin - i_begin;
    int j_end = k_end - i_end;
    merge_seq(A, i_begin, i_end, B, j_begin, j_end, C, k_begin);
}

// A, B, C are device pointers (i.e. pointers to memory on the GPU)
extern "C" void solve(const float* A, const float* B, float* C, int M, int N) 
{
    dim3 blocksiz{256};
    dim3 gridsiz{((M+N)+blocksiz.x-1)/blocksiz.x};

    merge<<<gridsiz, blocksiz>>>(A,M,B,N,C);
    cudaDeviceSynchronize();
}

#define LEN 1000000
int main()
{
    std::vector<float> host_arr_A(LEN);
    std::vector<float> host_arr_B(LEN);
    std::vector<float> host_arr_C(LEN*2);

    for(int i = 0, v = 1; i < host_arr_A.size(); ++i, v+=2)
    {
        host_arr_A[i] = v;
        v += 2;
    }
    for(int i = 0, v = 0; i < host_arr_B.size(); ++i, v+=2)
    {
        host_arr_B[i] = v;
        v += 2;
    }

    float *gpu_arr_A, *gpu_arr_B, *gpu_arr_C;
    cudaMalloc(&gpu_arr_A, sizeof(float) * LEN);
    cudaMalloc(&gpu_arr_B, sizeof(float) * LEN);
    cudaMalloc(&gpu_arr_C, sizeof(float) * LEN * 2);

    cudaMemcpy(gpu_arr_A, host_arr_A.data(), sizeof(float)*LEN, cudaMemcpyHostToDevice);
    cudaMemcpy(gpu_arr_B, host_arr_B.data(), sizeof(float)*LEN, cudaMemcpyHostToDevice);
    solve(gpu_arr_A, gpu_arr_B, gpu_arr_C, LEN, LEN);
    
    std::vector<float> tmp(LEN*2);
    cudaMemcpy(tmp.data(), gpu_arr_C, sizeof(float) * LEN*2, cudaMemcpyDeviceToHost);

    std::merge(host_arr_A.begin(), host_arr_A.end(), host_arr_B.begin(), host_arr_B.end(), host_arr_C.begin());
    
    for(int i = 0; i < tmp.size(); ++i)
    {
        if(tmp[i] != host_arr_C[i])
        {
            std::printf("error at idx: %i\nhost: %f\ndevice: %f\n", i, host_arr_C[i], tmp[i]);
            goto DONE;
        }
    }
    std::printf("merge verified.\n");

DONE:
    cudaFree(gpu_arr_C);
    cudaFree(gpu_arr_B);
    cudaFree(gpu_arr_A);
    return 0;
}