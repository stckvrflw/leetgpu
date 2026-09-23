/*
Name: Petrus E. Manurung
MIT License
*/

#include <cuda_runtime.h>
#include <cooperative_groups.h>

namespace cg = cooperative_groups;


__launch_bounds__(128)
__global__ void invert_kernel(unsigned char *__restrict__ image, int width, int height) 
{
    auto grid = cg::this_grid();
    std::size_t idx = grid.thread_rank();

    if((idx+1) * 4 <= width * height) [[likely]]
    {
        uint4 uthread_local = *reinterpret_cast<uint4*>(&image[idx * 16]);
        
        #pragma unroll
        for(int i = 0; i < 4; ++i)
        {
            unsigned &u = *(reinterpret_cast<unsigned*>(&uthread_local) + i);
            unsigned char alpha = u >> 24;
            unsigned res = 0;
            #pragma unroll
            for(int j = 0; j < 3; ++j)
            {
                unsigned char c = ((u >> (8 * j)) & 255);
                res |= ((unsigned)(255 - c)) << (8 * j);
            }
            u = (alpha << 24) | res;
        }

        *reinterpret_cast<uint4*>(&image[idx * 16]) = uthread_local;
    }
    else [[unlikely]]
    {
        int left = width * height - idx * 4;
        for(int i = 0; i < left; ++i)
        {
            unsigned char *ptr = &image[idx * 16];
            unsigned &u = *(reinterpret_cast<unsigned*>(ptr) + i);
            unsigned char alpha = u >> 24;
            unsigned res = 0;
            #pragma unroll
            for(int j = 0; j < 3; ++j)
            {
                unsigned char c = ((u >> (8 * j)) & 255);
                res |= ((unsigned)(255-c)) << (8 * j);
            }
            u = (alpha << 24) | res;
        }
    }
}


// image_input, image_output are device pointers (i.e. pointers to memory on the GPU)
extern "C" void solve(unsigned char* image, int width, int height) {
    int threadsPerBlock = 128;
    int blocksPerGrid = (width * height + threadsPerBlock*4 - 1) / (threadsPerBlock*4);

    invert_kernel<<<blocksPerGrid, threadsPerBlock>>>(image, width, height);
    cudaDeviceSynchronize();
}
