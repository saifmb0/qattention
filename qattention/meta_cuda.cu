// Zero-sync GPU-resident CUDA C++ metadata builders for QAttention (journal_v2).
// Compiles cleanly with nvcc 12.8 into libqattn_meta_v2.so (ctypes, current CUDA stream).
//
// Kernels:
//   1. build_orig_qattn_meta_dfs_cuda      : 1 warp/(b,g), exact DFS-ordered compacted bitmap
//   2. build_orig_qattn_meta_general_cuda  : 1 block/(b,g), 512-slot smem hash for arbitrary order
//   3. build_orig_qattn_nocomp_meta_cuda   : dense uncompacted control (same format)
//   4. build_anc_table_cuda                : 1 warp/(b,g), DFS strict-ancestor table [B,G,MAX_ANC]
//   5. build_sdpa_mask_cuda                : symmetric 1-launch bool mask [B,N,P+N]
//   6. build_spancast_bitmask_cuda         : symmetric 1-launch packed int32 bitmask [B,N,NW]

#include <cuda_runtime.h>
#include <stdint.h>
#include <limits.h>

__device__ __forceinline__ uint64_t replicate_gh(uint32_t m_bq, int bq, int gh) {
    uint64_t out = 0ULL;
    uint64_t base = (uint64_t)m_bq;
    for (int h = 0; h < gh; ++h) {
        out |= (base << (h * bq));
    }
    return out;
}

__global__ void _orig_qattn_meta_dfs_kernel(
    const int32_t* __restrict__ parents,   // [B, N]
    const int32_t* __restrict__ depths,    // [B, N]
    int32_t* __restrict__ keys,            // [B, G, CAP]
    int64_t* __restrict__ bits,            // [B, G, CAP]
    int32_t* __restrict__ lens,            // [B, G]
    int32_t* __restrict__ overflow_flag,   // [1]
    int B, int N, int G, int BQ, int GH, int CAP
) {
    int g = blockIdx.x;
    int b = blockIdx.y;
    int lane = threadIdx.x;  // 0..31
    int s = g * BQ;
    if (s >= N) {
        if (lane == 0) lens[b * G + g] = 0;
        return;
    }
    int n_in = N - s;
    if (n_in > BQ) n_in = BQ;

    __shared__ int32_t sh_d[32];
    int32_t d_q = INT_MAX;
    if (lane < n_in) {
        d_q = depths[b * N + s + lane];
        sh_d[lane] = d_q;
    }
    __syncwarp();

    // Warp prefix-min across lanes 0..n_in-1: a_q = min_{j <= lane} d[s + j]
    int32_t a_q = d_q;
    for (int off = 1; off < 32; off <<= 1) {
        int32_t up = __shfl_up_sync(0xffffffffu, a_q, off);
        if (lane >= off && up < a_q) a_q = up;
    }

    int32_t d_s = sh_d[0];
    int32_t total = d_s + n_in;
    int64_t base_out = ((int64_t)(b * G + g)) * (int64_t)CAP;

    if (total > CAP) {
        if (lane == 0) {
            atomicOr(overflow_flag, 1);
            lens[b * G + g] = CAP;
        }
        // Still fall through clamped writes so output stays well-defined
    } else {
        if (lane == 0) {
            lens[b * G + g] = total;
        }
    }

    // 1. Strict ancestors of group start `s` (depths 0..d_s-1): zero atomics via __ballot_sync!
    int32_t cur = (lane == 0) ? parents[b * N + s] : 0;
    for (int step = 0; step < d_s; ++step) {
        int32_t dep = d_s - 1 - step;
        uint32_t m_bq = __ballot_sync(0xffffffffu, (lane < n_in) && (a_q > dep));
        if (lane == 0) {
            if (step < CAP) {
                keys[base_out + step] = cur;
                bits[base_out + step] = (int64_t)replicate_gh(m_bq, BQ, GH);
            }
            cur = parents[b * N + cur];
        }
    }

    // 2. In-group DFS keys [s .. s + n_in - 1]
    if (lane < n_in) {
        int32_t dj = sh_d[lane];
        uint32_t m_bq = (1u << lane);
        for (int r = lane + 1; r < n_in; ++r) {
            if (sh_d[r] <= dj) break;
            m_bq |= (1u << r);
        }
        int32_t pos = d_s + lane;
        if (pos < CAP) {
            keys[base_out + pos] = s + lane;
            bits[base_out + pos] = (int64_t)replicate_gh(m_bq, BQ, GH);
        }
    }
}

__global__ void _orig_qattn_meta_general_kernel(
    const int32_t* __restrict__ parents,   // [B, N]
    int32_t* __restrict__ keys,            // [B, G, CAP]
    int64_t* __restrict__ bits,            // [B, G, CAP]
    int32_t* __restrict__ lens,            // [B, G]
    int32_t* __restrict__ overflow_flag,   // [1]
    int B, int N, int G, int BQ, int GH, int CAP
) {
    // 512-slot open-addressed shared-memory hash table (supports arbitrary tree ordering & depth)
    constexpr int HASH_SZ = 512;
    constexpr int HASH_MASK = HASH_SZ - 1;
    __shared__ int32_t sm_key[HASH_SZ];
    __shared__ uint32_t sm_bits[HASH_SZ];
    __shared__ int32_t sm_cnt;
    __shared__ int32_t sm_ov;

    int tid = threadIdx.x;  // 0..63
    int g = blockIdx.x;
    int b = blockIdx.y;
    int s = g * BQ;

    for (int i = tid; i < HASH_SZ; i += blockDim.x) {
        sm_key[i] = -1;
        sm_bits[i] = 0u;
    }
    if (tid == 0) {
        sm_cnt = 0;
        sm_ov = 0;
    }
    __syncthreads();

    if (tid < BQ) {
        int q = s + tid;
        if (q < N) {
            uint32_t qbit = (1u << tid);
            int32_t cur = q;
            int32_t prev = -1;
            const int32_t* par_row = parents + b * N;
            for (int step = 0; step < N; ++step) {
                uint32_t h = ((uint32_t)cur * 2654435761u) & HASH_MASK;
                bool inserted = false;
                for (int p = 0; p < HASH_SZ; ++p) {
                    int idx = (h + p) & HASH_MASK;
                    int32_t old = sm_key[idx];
                    if (old == cur) {
                        atomicOr(&sm_bits[idx], qbit);
                        inserted = true;
                        break;
                    }
                    if (old == -1) {
                        int32_t prev_k = atomicCAS(&sm_key[idx], -1, cur);
                        if (prev_k == -1 || prev_k == cur) {
                            atomicOr(&sm_bits[idx], qbit);
                            inserted = true;
                            break;
                        }
                    }
                }
                if (!inserted) {
                    atomicOr(&sm_ov, 1);
                    break;
                }
                prev = cur;
                cur = par_row[cur];
                if (cur == prev) break;
            }
        }
    }
    __syncthreads();

    int64_t base_out = ((int64_t)(b * G + g)) * (int64_t)CAP;
    for (int i = tid; i < HASH_SZ; i += blockDim.x) {
        int32_t k = sm_key[i];
        if (k >= 0) {
            int pos = atomicAdd(&sm_cnt, 1);
            if (pos < CAP) {
                keys[base_out + pos] = k;
                bits[base_out + pos] = (int64_t)replicate_gh(sm_bits[i], BQ, GH);
            } else {
                atomicOr(&sm_ov, 1);
            }
        }
    }
    __syncthreads();

    if (tid == 0) {
        int32_t c = sm_cnt;
        if (sm_ov || c > CAP) {
            atomicOr(overflow_flag, 1);
            lens[b * G + g] = (c > CAP) ? CAP : c;
        } else {
            lens[b * G + g] = c;
        }
    }
}

__global__ void _orig_qattn_nocomp_meta_kernel(
    const int32_t* __restrict__ parents,   // [B, N]
    int32_t* __restrict__ keys,            // [B, G, BK]
    int64_t* __restrict__ bits,            // [B, G, BK]
    int32_t* __restrict__ lens,            // [B, G]
    int B, int N, int G, int BQ, int GH, int BK
) {
    int g = blockIdx.x;
    int b = blockIdx.y;
    int tid = threadIdx.x;  // 0..127
    int s = g * BQ;
    int64_t base_out = ((int64_t)(b * G + g)) * (int64_t)BK;
    for (int k = tid; k < BK; k += blockDim.x) {
        keys[base_out + k] = (k < N) ? k : (N - 1);
        bits[base_out + k] = 0LL;
    }
    if (tid == 0) lens[b * G + g] = N;
    __syncthreads();

    if (tid < BQ) {
        int q = s + tid;
        if (q < N) {
            uint64_t qbit = replicate_gh(1u << tid, BQ, GH);
            int32_t cur = q;
            int32_t prev = -1;
            const int32_t* par_row = parents + b * N;
            for (int step = 0; step < N; ++step) {
                atomicOr((unsigned long long*)&bits[base_out + cur], (unsigned long long)qbit);
                prev = cur;
                cur = par_row[cur];
                if (cur == prev) break;
            }
        }
    }
}

__global__ void _anc_table_dfs_kernel(
    const int32_t* __restrict__ parents,   // [B, N]
    const int32_t* __restrict__ depths,    // [B, N]
    int32_t* __restrict__ anc_out,         // [B, G, MAX_ANC]
    int B, int N, int G, int BQ, int MAX_ANC
) {
    int g = blockIdx.x;
    int b = blockIdx.y;
    int tid = threadIdx.x;
    int s = g * BQ;
    int64_t base = ((int64_t)(b * G + g)) * (int64_t)MAX_ANC;
    for (int i = tid; i < MAX_ANC; i += blockDim.x) {
        anc_out[base + i] = 0;
    }
    if (tid == 0 && s < N) {
        int32_t d_s = depths[b * N + s];
        int32_t cur = parents[b * N + s];
        for (int step = 0; step < d_s; ++step) {
            int32_t slot = d_s - 1 - step;
            if (slot >= 0 && slot < MAX_ANC) {
                anc_out[base + slot] = cur;
            }
            cur = parents[b * N + cur];
        }
    }
}

__global__ void _sdpa_mask_kernel(
    const int32_t* __restrict__ parents,   // [B, N]
    uint8_t* __restrict__ mask_out,        // [B, N, P + N]
    int B, int N, int P
) {
    int q = blockIdx.x;
    int b = blockIdx.y;
    int tid = threadIdx.x;
    int stride = P + N;
    uint8_t* row = mask_out + ((int64_t)(b * N + q)) * (int64_t)stride;
    for (int k = tid; k < stride; k += blockDim.x) {
        row[k] = (k < P) ? 1 : 0;
    }
    __syncthreads();
    if (tid == 0) {
        int32_t cur = q;
        int32_t prev = -1;
        const int32_t* par_row = parents + b * N;
        for (int step = 0; step < N; ++step) {
            row[P + cur] = 1;
            prev = cur;
            cur = par_row[cur];
            if (cur == prev) break;
        }
    }
}

__global__ void _spancast_bitmask_kernel(
    const int32_t* __restrict__ parents,   // [B, N]
    int32_t* __restrict__ masks_out,       // [B, N, NW]
    int B, int N, int NW
) {
    int q = blockIdx.x;
    int b = blockIdx.y;
    int tid = threadIdx.x;
    int32_t* row = masks_out + ((int64_t)(b * N + q)) * (int64_t)NW;
    for (int w = tid; w < NW; w += blockDim.x) {
        row[w] = 0;
    }
    __syncthreads();
    if (tid == 0) {
        int32_t cur = q;
        int32_t prev = -1;
        const int32_t* par_row = parents + b * N;
        for (int step = 0; step < N; ++step) {
            row[cur >> 5] |= (1 << (cur & 31));
            prev = cur;
            cur = par_row[cur];
            if (cur == prev) break;
        }
    }
}

extern "C" {

void launch_orig_qattn_meta_dfs(
    const int32_t* parents, const int32_t* depths,
    int32_t* keys, int64_t* bits, int32_t* lens, int32_t* overflow_flag,
    int B, int N, int G, int BQ, int GH, int CAP, cudaStream_t stream
) {
    dim3 grid(G, B);
    _orig_qattn_meta_dfs_kernel<<<grid, 32, 0, stream>>>(
        parents, depths, keys, bits, lens, overflow_flag, B, N, G, BQ, GH, CAP
    );
}

void launch_orig_qattn_meta_general(
    const int32_t* parents,
    int32_t* keys, int64_t* bits, int32_t* lens, int32_t* overflow_flag,
    int B, int N, int G, int BQ, int GH, int CAP, cudaStream_t stream
) {
    dim3 grid(G, B);
    _orig_qattn_meta_general_kernel<<<grid, 64, 0, stream>>>(
        parents, keys, bits, lens, overflow_flag, B, N, G, BQ, GH, CAP
    );
}

void launch_orig_qattn_nocomp_meta(
    const int32_t* parents,
    int32_t* keys, int64_t* bits, int32_t* lens,
    int B, int N, int G, int BQ, int GH, int BK, cudaStream_t stream
) {
    dim3 grid(G, B);
    _orig_qattn_nocomp_meta_kernel<<<grid, 128, 0, stream>>>(
        parents, keys, bits, lens, B, N, G, BQ, GH, BK
    );
}

void launch_anc_table_dfs(
    const int32_t* parents, const int32_t* depths,
    int32_t* anc_out, int B, int N, int G, int BQ, int MAX_ANC, cudaStream_t stream
) {
    dim3 grid(G, B);
    _anc_table_dfs_kernel<<<grid, 32, 0, stream>>>(
        parents, depths, anc_out, B, N, G, BQ, MAX_ANC
    );
}

void launch_sdpa_mask(
    const int32_t* parents, uint8_t* mask_out,
    int B, int N, int P, cudaStream_t stream
) {
    dim3 grid(N, B);
    _sdpa_mask_kernel<<<grid, 128, 0, stream>>>(parents, mask_out, B, N, P);
}

void launch_spancast_bitmask(
    const int32_t* parents, int32_t* masks_out,
    int B, int N, int NW, cudaStream_t stream
) {
    dim3 grid(N, B);
    _spancast_bitmask_kernel<<<grid, 64, 0, stream>>>(parents, masks_out, B, N, NW);
}

}  // extern "C"
