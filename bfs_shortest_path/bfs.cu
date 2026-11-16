/*
Name: Petrus E. Manurung
gh: stckvrflw
MIT License
*/

#include <random>
#include <queue>

#include <cuda_runtime.h>
#include <cuda/atomic>
#include <cooperative_groups.h>
#include <cooperative_groups/scan.h>


namespace cg = cooperative_groups;

struct __attribute__((packed)) task
{
    int row;
    int col;
    int cnt;
};

__launch_bounds__(256)
__global__ void do_bfs
(
    int const *__restrict__ grid,
    int *__restrict__ result,
    int const rows,
    int const cols,
    int const srow, int const scol, // start
    int const erow, int const ecol,  // end
    task const *__restrict__ task_read,
    task *__restrict__ task_insert,
    int const *__restrict__ prev_count,
    int *__restrict__ next_count,
    int *__restrict__ visited
)
{
    __shared__ int warp_next_count[9];
    __shared__ int block_insert_start;
    __shared__ task block_task[256 * 3];
    
    if(threadIdx.x < 9)
    {
        warp_next_count[threadIdx.x] = 0;
    }
    __syncthreads();

    int t_glob_id = blockDim.x * blockIdx.x + threadIdx.x;
    int t_next_count = 0;
    task t_new_neighbors[3];

    if(t_glob_id < *prev_count)
    {
        auto is_within = [&](int row, int col) __attribute__((always_inline))
        {
            return row >= 0 && row < rows && col >= 0 && col < cols;
        };

        task const t_priv = task_read[t_glob_id];
        int const &t_row = t_priv.row;
        int const &t_col = t_priv.col;
        
        int const direction[4][2] {{0,1},{1,0},{0,-1},{-1,0}};

        #pragma unroll
        for(int d = 0; d < 4; ++d)
        {
            auto &dir = direction[d];
            int neighbor_row = t_row + dir[0];
            int neighbor_col = t_col + dir[1];

            if(!is_within(neighbor_row,neighbor_col)) continue;

            cuda::atomic_ref<int, cuda::thread_scope_device> visit(visited[neighbor_row*cols+neighbor_col]);
            int not_claimed = 0;
            if(grid[neighbor_row*cols+neighbor_col] != 1 && !visit.load() && visit.compare_exchange_strong(not_claimed, 1))
            {
                int const neighbor_cnt = t_priv.cnt + 1;
                if(neighbor_row == erow && neighbor_col == ecol)
                {
                    atomicMin_system(result, neighbor_cnt);
                }

                t_new_neighbors[t_next_count].cnt = neighbor_cnt;
                t_new_neighbors[t_next_count].col = neighbor_col;
                t_new_neighbors[t_next_count].row = neighbor_row;
                ++t_next_count;
            }
        }

        atomicAdd_block(&warp_next_count[threadIdx.x / 32], t_next_count);
    }
    __syncthreads();

    if(threadIdx.x < 9)
    {
        auto coal = cg::coalesced_threads();
        int tmp = warp_next_count[threadIdx.x];
        int offset = cg::exclusive_scan(coal, tmp, cg::plus<int>());
        warp_next_count[threadIdx.x] = offset;
    }
    __syncthreads();

    if(threadIdx.x == 0)
    {
        block_insert_start = atomicAdd_system(next_count, warp_next_count[8]);
    }
    __syncthreads();

    auto warp = cg::tiled_partition<32>(cg::this_thread_block());
    int t_offset = warp_next_count[warp.meta_group_rank()] + cg::exclusive_scan(warp, t_next_count, cg::plus<int>());

    for(int i = 0; i < t_next_count; ++i)
    {
        block_task[t_offset+i] = t_new_neighbors[i];
    }
    __syncthreads();

    for(int i = threadIdx.x; i < warp_next_count[8]; i += cuda::std::min(warp_next_count[8], (int)blockDim.x))
    {
        task_insert[block_insert_start + i] = block_task[i];
    }
}

void bfs
(
    int const *__restrict__ grid,
    int *__restrict__ result,
    int rows,
    int cols,
    int srow, int scol, // start
    int erow, int ecol,  // end
    task *__restrict__ task_list,
    int *__restrict__ prev_count,
    int *__restrict__ next_count,
    int *__restrict__ visited
)
{
    task *task_read = task_list;
    task *task_insert = task_list;
    while(*result == cuda::std::numeric_limits<int>::max() && *next_count > 0)
    {
        *prev_count = *next_count;
        *next_count = 0;

        task_insert += *prev_count;

        dim3 blocksiz {256};
        dim3 gridsiz {(*prev_count+blocksiz.x-1)/(blocksiz.x)};

        do_bfs<<<gridsiz, blocksiz>>>
        (
            grid,
            result,
            rows,cols,
            srow,scol,
            erow,ecol,
            task_read,
            task_insert,
            prev_count,
            next_count,
            visited
        );

        cudaDeviceSynchronize();

        if(cudaGetLastError() != cudaSuccess)
        {
            std::printf("kernel error.\n");
            std::exit(1);
        }
        
        task_read += *prev_count;
    }

    if(*result == cuda::std::numeric_limits<int>::max())
    {
        *result = -1;
    }
}

extern "C" void solve(const int* grid, int* result, int rows, int cols, int start_row,
                      int start_col, int end_row, int end_col) 
{
    if(start_row == end_row && start_col == end_col)
    {
        cudaMemset(result, 0, sizeof(int));
        return;
    }

    task *task_list;
    int *visited;
    int *prev_count;
    int *next_count;
    int *tmp_result;
    cudaMalloc(&task_list, sizeof(task) * rows * cols);
    cudaMalloc(&visited, sizeof(int) * rows * cols);
    cudaMallocManaged(&prev_count, sizeof(int));
    cudaMallocManaged(&next_count, sizeof(int));
    cudaMallocManaged(&tmp_result, sizeof(int));

    *tmp_result = cuda::std::numeric_limits<int>::max();
    cudaMemset(visited, 0, sizeof(int) * rows * cols);
    cudaMemset(prev_count, 0, sizeof(int));
    {
        int one = 1;
        task first_task{.row=start_row,.col=start_col,.cnt=0};

        cudaMemcpy(next_count, &one, sizeof(int), cudaMemcpyHostToDevice);
        cudaMemcpy(&task_list[0],&first_task,sizeof(task),cudaMemcpyHostToDevice);
        cudaMemcpy(&visited[start_row*cols+start_col],&one,sizeof(int),cudaMemcpyHostToDevice);
    }

    bfs(grid,tmp_result,rows,cols,start_row,start_col,end_row,end_col,task_list,prev_count,next_count,visited);

    cudaMemcpy(result,tmp_result,sizeof(int),cudaMemcpyDeviceToDevice);

    cudaFree(tmp_result);
    cudaFree(next_count);
    cudaFree(prev_count);
    cudaFree(visited);
    cudaFree(task_list);
}

void randomizer(int *arr, int len)
{
    std::random_device rd;
    std::uniform_int_distribution<int> dist(0,1);
    std::mt19937 gen(rd());

    for(int i = 0; i < len; ++i)
    {
        arr[i] = dist(gen);
    }
}

int bfs_cpu(int const *__restrict__ grid, int const rows, int const cols, int const sr, int const sc, int const er, int const ec)
{
    auto is_within = [&](int row, int col) __attribute__((always_inline))
    {
        return row >= 0 && row < rows && col >= 0 && col < cols;
    };

    int res = -1;

    std::queue<task> q;

    int const direction[4][2] {{0,1},{1,0},{0,-1},{-1,0}};
    std::vector<int> visited(rows*cols,0);

    q.push({sr, sc, 0});
    visited[sr*cols+sc] = 1;

    while(!q.empty())
    {
        task curr = q.front(); q.pop();
        if(curr.row == er && curr.col == ec)
        {
            res = curr.cnt;
            break;
        }
        else
        {
            #pragma unroll
            for(int i = 0; i < 4; ++i)
            {
                auto &dir = direction[i];
                int nr = curr.row + dir[0];
                int nc = curr.col + dir[1];
                int ncnt = curr.cnt + 1;

                if(is_within(nr,nc) && grid[nr*cols+nc] != 1 && !visited[nr*cols+nc])
                {
                    visited[nr*cols+nc] = 1;
                    q.push({nr,nc,ncnt});
                }
            }
        }
    }

    return res;
}

void fill(int *arr, int len)
{
    int grid[8][8] = 
    {
        {0,0,1,0,1,0,0,0},
        {1,0,1,0,1,0,1,0},
        {1,0,1,0,1,0,1,0},
        {0,0,0,0,0,0,0,0},
        {0,0,0,1,1,1,1,0},
        {0,0,0,1,1,1,1,0},
        {0,0,0,1,1,1,1,0},
        {0,0,0,1,1,1,1,0},
    };

    assert(len == 8*8);
    for(int i = 0; i < 8; ++i)
    {
        for(int j = 0; j < 8; ++j)
        {
            arr[i*8+j] = grid[i][j];
        }
    }
}

int main()
{
    int constexpr ROWS = 8;
    int constexpr COLS = 8;
    int constexpr start_row = 0, start_col = 0;
    int constexpr end_row = ROWS-1, end_col = COLS-1;

    std::vector<int> host_grid(ROWS*COLS);
    // randomizer(host_grid.data(), host_grid.size());
    fill(host_grid.data(), host_grid.size());
    int host_res = bfs_cpu(host_grid.data(), ROWS, COLS, start_row, start_col, end_row, end_col);

    int *gpu_grid;
    int *gpu_res;
    cudaMalloc(&gpu_grid, sizeof(int) * ROWS * COLS);
    cudaMalloc(&gpu_res, sizeof(int));

    cudaMemcpy(gpu_grid, host_grid.data(), sizeof(int) * ROWS * COLS, cudaMemcpyHostToDevice);
    solve(gpu_grid,gpu_res,ROWS,COLS,start_row,start_col,end_row,end_col);

    int host_gpu_res;
    cudaMemcpy(&host_gpu_res, gpu_res, sizeof(int), cudaMemcpyDeviceToHost);

    if(host_gpu_res != host_res)
    {
        std::printf("Error: device: %d, host: %d\n", host_gpu_res, host_res);
    }
    else
    {
        std::printf("bfs verified. device: %d, host: %d\n", host_gpu_res, host_res);
    }

    cudaFree(gpu_res);
    cudaFree(gpu_grid);

    return 0;
}