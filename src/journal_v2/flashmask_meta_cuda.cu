#include <cuda_runtime.h>
#include <stdint.h>

// DFS-preorder FlashMask index construction on GPU.
// For a rooted forest in DFS preorder (parents[r] < r for r > 0), the exclusive
// right boundary of node k's subtree is:
//   end_k = min({r > k : depths[r] <= depths[k]} U {N}).
//
// Outputs:
//   2-channel (causal=False, shared prefix P + tree N): shape [B, 1, P + N, 2] int32
//     prefix column j in [0, P):  (N, 0)  [no tree query rows masked]
//     tree column P + k in [P, P+N): (end_k, k)  [masks rows [k, end_k)? Wait: matches CPU dfs_order!]
//     Specifically matches `paper/clustercomputing_r3/scripts/bench_specialized_p512.py:_build_fm_2ch`:
//       arr[b, 0, :P, 0] = N; arr[b, 0, :P, 1] = 0;
//       arr[b, 0, P + k, 0] = subtree_end[k]; arr[b, 0, P + k, 1] = k;
//   1-channel (causal=True, tree-only N): shape [B, 1, N, 1] int32
//       arr[b, 0, k, 0] = subtree_end[k].
//
// Zero dynamic allocations, zero host synchronization, zero H2D/D2H transfers.

static constexpr int MAX_SMEM_N = 4096;

__global__ void fm_2ch_from_depths_kernel(
    const int* __restrict__ depths,
    int2* __restrict__ out_idx,
    int P,
    int N,
    int out_stride_seq
) {
    const int b = blockIdx.y;
    const int tid = threadIdx.x;
    const int block_start = blockIdx.x * blockDim.x;
    const int j = block_start + tid;
    const int seq = P + N;

    int2* row_out = out_idx + static_cast<size_t>(b) * out_stride_seq;

    // Fast path: entire block falls inside prefix columns [0, P).
    if (block_start + blockDim.x <= P) {
        if (j < P) {
            row_out[j] = make_int2(N, 0);
        }
        return;
    }

    const int* row_dep = depths + static_cast<size_t>(b) * N;
    extern __shared__ int s_dep[];
    const bool use_smem = (N <= MAX_SMEM_N);

    if (use_smem) {
        for (int idx = tid; idx < N; idx += blockDim.x) {
            s_dep[idx] = row_dep[idx];
        }
        __syncthreads();
    }

    if (j >= seq) return;
    if (j < P) {
        row_out[j] = make_int2(N, 0);
        return;
    }

    const int k = j - P;
    const int dk = use_smem ? s_dep[k] : row_dep[k];
    int end_k = N;
    if (use_smem) {
        for (int r = k + 1; r < N; ++r) {
            if (s_dep[r] <= dk) {
                end_k = r;
                break;
            }
        }
    } else {
        for (int r = k + 1; r < N; ++r) {
            if (row_dep[r] <= dk) {
                end_k = r;
                break;
            }
        }
    }
    row_out[j] = make_int2(end_k, k);
}

__global__ void fm_1ch_from_depths_kernel(
    const int* __restrict__ depths,
    int* __restrict__ out_idx,
    int N,
    int out_stride_seq
) {
    const int b = blockIdx.y;
    const int tid = threadIdx.x;
    const int k = blockIdx.x * blockDim.x + tid;

    const int* row_dep = depths + static_cast<size_t>(b) * N;
    int* row_out = out_idx + static_cast<size_t>(b) * out_stride_seq;
    extern __shared__ int s_dep[];
    const bool use_smem = (N <= MAX_SMEM_N);

    if (use_smem) {
        for (int idx = tid; idx < N; idx += blockDim.x) {
            s_dep[idx] = row_dep[idx];
        }
        __syncthreads();
    }

    if (k >= N) return;
    const int dk = use_smem ? s_dep[k] : row_dep[k];
    int end_k = N;
    if (use_smem) {
        for (int r = k + 1; r < N; ++r) {
            if (s_dep[r] <= dk) {
                end_k = r;
                break;
            }
        }
    } else {
        for (int r = k + 1; r < N; ++r) {
            if (row_dep[r] <= dk) {
                end_k = r;
                break;
            }
        }
    }
    row_out[k] = end_k;
}

// Single-launch variants reading ONLY parents[B, N] (DFS preorder: parents[r] < r for r > 0).
// Computes depths inside shared memory using warp-level / thread-0 scan (fast for typical N <= 1024;
// for N > MAX_SMEM_N writes depths on global scratch? Here we support N <= MAX_SMEM_N directly via
// shared memory, and for N > MAX_SMEM_N fall back to walking parent pointers per node).
__global__ void fm_2ch_from_parents_kernel(
    const int* __restrict__ parents,
    int2* __restrict__ out_idx,
    int P,
    int N,
    int out_stride_seq
) {
    const int b = blockIdx.y;
    const int tid = threadIdx.x;
    const int block_start = blockIdx.x * blockDim.x;
    const int j = block_start + tid;
    const int seq = P + N;

    int2* row_out = out_idx + static_cast<size_t>(b) * out_stride_seq;

    if (block_start + blockDim.x <= P) {
        if (j < P) {
            row_out[j] = make_int2(N, 0);
        }
        return;
    }

    const int* row_par = parents + static_cast<size_t>(b) * N;
    extern __shared__ int s_buf[];
    const bool use_smem = (N <= MAX_SMEM_N);

    if (use_smem) {
        // Compute depths in DFS preorder directly into s_buf[0..N-1].
        // Load parents into upper half if convenient, or read directly from L1.
        // Using s_buf[N..2N-1] for parents and s_buf[0..N-1] for depths requires 2*N*4 bytes (<=32 KB at N=4096).
        int* s_dep = s_buf;
        int* s_par = s_buf + N;
        for (int idx = tid; idx < N; idx += blockDim.x) {
            s_par[idx] = row_par[idx];
        }
        __syncthreads();
        if (tid == 0) {
            for (int r = 0; r < N; ++r) {
                int p = s_par[r];
                s_dep[r] = (r == 0 || p == r || p < 0) ? 0 : (s_dep[p] + 1);
            }
        }
        __syncthreads();

        if (j >= seq) return;
        if (j < P) {
            row_out[j] = make_int2(N, 0);
            return;
        }
        const int k = j - P;
        const int dk = s_dep[k];
        int end_k = N;
        for (int r = k + 1; r < N; ++r) {
            if (s_dep[r] <= dk) {
                end_k = r;
                break;
            }
        }
        row_out[j] = make_int2(end_k, k);
        return;
    }

    // Large-N fallback (N > MAX_SMEM_N): walk parent pointer to determine subtree membership.
    if (j >= seq) return;
    if (j < P) {
        row_out[j] = make_int2(N, 0);
        return;
    }
    const int k = j - P;
    // In DFS preorder, node r > k is in k's subtree iff some ancestor of r equals k
    // (stopping once ancestor < k).
    int end_k = N;
    for (int r = k + 1; r < N; ++r) {
        int cur = r;
        bool inside = false;
        while (cur > k) {
            int p = row_par[cur];
            if (p == cur || p < 0) break;
            cur = p;
            if (cur == k) {
                inside = true;
                break;
            }
        }
        if (!inside) {
            end_k = r;
            break;
        }
    }
    row_out[j] = make_int2(end_k, k);
}

__global__ void fm_1ch_from_parents_kernel(
    const int* __restrict__ parents,
    int* __restrict__ out_idx,
    int N,
    int out_stride_seq
) {
    const int b = blockIdx.y;
    const int tid = threadIdx.x;
    const int k = blockIdx.x * blockDim.x + tid;
    const int* row_par = parents + static_cast<size_t>(b) * N;
    int* row_out = out_idx + static_cast<size_t>(b) * out_stride_seq;

    extern __shared__ int s_buf[];
    const bool use_smem = (N <= MAX_SMEM_N);

    if (use_smem) {
        int* s_dep = s_buf;
        int* s_par = s_buf + N;
        for (int idx = tid; idx < N; idx += blockDim.x) {
            s_par[idx] = row_par[idx];
        }
        __syncthreads();
        if (tid == 0) {
            for (int r = 0; r < N; ++r) {
                int p = s_par[r];
                s_dep[r] = (r == 0 || p == r || p < 0) ? 0 : (s_dep[p] + 1);
            }
        }
        __syncthreads();
        if (k >= N) return;
        const int dk = s_dep[k];
        int end_k = N;
        for (int r = k + 1; r < N; ++r) {
            if (s_dep[r] <= dk) {
                end_k = r;
                break;
            }
        }
        row_out[k] = end_k;
        return;
    }

    if (k >= N) return;
    int end_k = N;
    for (int r = k + 1; r < N; ++r) {
        int cur = r;
        bool inside = false;
        while (cur > k) {
            int p = row_par[cur];
            if (p == cur || p < 0) break;
            cur = p;
            if (cur == k) {
                inside = true;
                break;
            }
        }
        if (!inside) {
            end_k = r;
            break;
        }
    }
    row_out[k] = end_k;
}

extern "C" {

void launch_flashmask_2ch_dfs(
    const void* depths,
    void* out_idx,
    int B,
    int P,
    int N,
    int out_stride_seq,
    void* stream_ptr
) {
    const int seq = P + N;
    if (B <= 0 || seq <= 0) return;
    const int threads = 256;
    dim3 grid((seq + threads - 1) / threads, B);
    const size_t smem = (N <= MAX_SMEM_N) ? static_cast<size_t>(N) * sizeof(int) : 0;
    cudaStream_t stream = static_cast<cudaStream_t>(stream_ptr);
    fm_2ch_from_depths_kernel<<<grid, threads, smem, stream>>>(
        static_cast<const int*>(depths),
        static_cast<int2*>(out_idx),
        P,
        N,
        out_stride_seq
    );
}

void launch_flashmask_1ch_dfs(
    const void* depths,
    void* out_idx,
    int B,
    int N,
    int out_stride_seq,
    void* stream_ptr
) {
    if (B <= 0 || N <= 0) return;
    const int threads = 256;
    dim3 grid((N + threads - 1) / threads, B);
    const size_t smem = (N <= MAX_SMEM_N) ? static_cast<size_t>(N) * sizeof(int) : 0;
    cudaStream_t stream = static_cast<cudaStream_t>(stream_ptr);
    fm_1ch_from_depths_kernel<<<grid, threads, smem, stream>>>(
        static_cast<const int*>(depths),
        static_cast<int*>(out_idx),
        N,
        out_stride_seq
    );
}

void launch_flashmask_2ch_dfs_from_parents(
    const void* parents,
    void* out_idx,
    int B,
    int P,
    int N,
    int out_stride_seq,
    void* stream_ptr
) {
    const int seq = P + N;
    if (B <= 0 || seq <= 0) return;
    const int threads = 256;
    dim3 grid((seq + threads - 1) / threads, B);
    const size_t smem = (N <= MAX_SMEM_N) ? static_cast<size_t>(2 * N) * sizeof(int) : 0;
    cudaStream_t stream = static_cast<cudaStream_t>(stream_ptr);
    fm_2ch_from_parents_kernel<<<grid, threads, smem, stream>>>(
        static_cast<const int*>(parents),
        static_cast<int2*>(out_idx),
        P,
        N,
        out_stride_seq
    );
}

void launch_flashmask_1ch_dfs_from_parents(
    const void* parents,
    void* out_idx,
    int B,
    int N,
    int out_stride_seq,
    void* stream_ptr
) {
    if (B <= 0 || N <= 0) return;
    const int threads = 256;
    dim3 grid((N + threads - 1) / threads, B);
    const size_t smem = (N <= MAX_SMEM_N) ? static_cast<size_t>(2 * N) * sizeof(int) : 0;
    cudaStream_t stream = static_cast<cudaStream_t>(stream_ptr);
    fm_1ch_from_parents_kernel<<<grid, threads, smem, stream>>>(
        static_cast<const int*>(parents),
        static_cast<int*>(out_idx),
        N,
        out_stride_seq
    );
}

} // extern "C"
