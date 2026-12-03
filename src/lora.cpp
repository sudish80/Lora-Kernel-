// LoRA operations built on the multi-term GEMM engine, exposed as a C API.
#include "lora_kernels.h"

#include <algorithm>
#include <new>
#include <vector>

#include "gemm.h"
#include "simd.h"

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

using lora::GemmTerm;
using lora::gemm;

constexpr int64_t kMultiGemmRows = 16;  // segments with >= this many rows use GEMMs

thread_local std::vector<float> tl_T, tl_dT;

float* scratch(std::vector<float>& v, int64_t n) {
    if (static_cast<int64_t>(v.size()) < n) v.resize(static_cast<size_t>(n));
    return v.data();
}

bool linear_args_ok(int64_t M, int64_t K, int64_t N, int64_t R,
                    const void* X, const void* W, const void* A, const void* B, const void* Y) {
    if (M < 0 || K < 0 || N < 0 || R < 0) return false;
    if (M > 0 && N > 0 && !Y) return false;
    if (M > 0 && K > 0 && !X) return false;
    if (N > 0 && K > 0 && !W) return false;
    if (R > 0 && K > 0 && !A) return false;
    if (R > 0 && N > 0 && !B) return false;
    return true;
}

template <class F>
int guarded(F&& f) {
    try {
        return f();
    } catch (const std::bad_alloc&) {
        return LORA_ENOMEM;
    } catch (...) {
        return LORA_EINTERNAL;
    }
}

// T[M,R] = X[M,K] A[R,K]^T
void shrink(int64_t M, int64_t K, int64_t R, const float* X, const float* A, float* T) {
    const GemmTerm t{{X, K, false}, {A, K, true}, K, 1.f};
    gemm(M, R, &t, 1, T, R, nullptr, false);
}

void merge_impl(int64_t K, int64_t N, int64_t R, float alpha, float* W, const float* A, const float* B) {
    const GemmTerm t{{B, R, false}, {A, K, false}, R, alpha};
    gemm(N, K, &t, 1, W, K, nullptr, true);
}

}  // namespace

extern "C" {

int lora_forward(int64_t M, int64_t K, int64_t N, int64_t R, float scale,
                 const float* X, const float* W, const float* bias,
                 const float* A, const float* B, float* Y, float* T_out) {
    if (!linear_args_ok(M, K, N, R, X, W, A, B, Y)) return LORA_EINVAL;
    return guarded([&] {
        float* T = T_out ? T_out : scratch(tl_T, M * R);
        shrink(M, K, R, X, A, T);
        // Y = [X | scale*T] [W | B]^T + bias : one GEMM, one pass over Y.
        const GemmTerm t[2] = {
            {{X, K, false}, {W, K, true}, K, 1.f},
            {{T, R, false}, {B, R, true}, R, scale},
        };
        gemm(M, N, t, 2, Y, N, bias, false);
        return LORA_OK;
    });
}

int lora_forward_unfused(int64_t M, int64_t K, int64_t N, int64_t R, float scale,
                         const float* X, const float* W, const float* bias,
                         const float* A, const float* B, float* Y, float* T_out) {
    if (!linear_args_ok(M, K, N, R, X, W, A, B, Y)) return LORA_EINVAL;
    return guarded([&] {
        const GemmTerm base{{X, K, false}, {W, K, true}, K, 1.f};
        gemm(M, N, &base, 1, Y, N, bias, false);                  // Y  = X W^T + bias
        float* T = T_out ? T_out : scratch(tl_T, M * R);
        shrink(M, K, R, X, A, T);                                  // T  = X A^T
        const GemmTerm up{{T, R, false}, {B, R, true}, R, scale};
        gemm(M, N, &up, 1, Y, N, nullptr, true);                   // Y += s T B^T
        return LORA_OK;
    });
}

int lora_backward(int64_t M, int64_t K, int64_t N, int64_t R, float scale,
                  const float* X, const float* W, const float* A, const float* B,
                  const float* T, const float* dY,
                  float* dX, float* dA, float* dB, float* dbias,
                  int accumulate_param_grads) {
    if (!linear_args_ok(M, K, N, R, X, W, A, B, dY)) return LORA_EINVAL;
    if (R > 0 && K > 0 && !dA) return LORA_EINVAL;
    if (R > 0 && N > 0 && !dB) return LORA_EINVAL;
    if (M > 0 && N > 0 && !dY) return LORA_EINVAL;
    const bool acc = accumulate_param_grads != 0;
    return guarded([&] {
        if (!T) {
            float* Tr = scratch(tl_T, M * R);
            shrink(M, K, R, X, A, Tr);
            T = Tr;
        }
        float* dT = scratch(tl_dT, M * R);
        // dT = scale * dY B                         [M,R]
        const GemmTerm tdT{{dY, N, false}, {B, R, false}, N, scale};
        gemm(M, R, &tdT, 1, dT, R, nullptr, false);
        // dB (+)= scale * dY^T T                     [N,R]
        const GemmTerm tdB{{dY, N, true}, {T, R, false}, M, scale};
        gemm(N, R, &tdB, 1, dB, R, nullptr, acc);
        // dA (+)= dT^T X                             [R,K]
        const GemmTerm tdA{{dT, R, true}, {X, K, false}, M, 1.f};
        gemm(R, K, &tdA, 1, dA, K, nullptr, acc);
        // dX = dY W + dT A  (one GEMM over the concatenated N + R axis)
        if (dX) {
            const GemmTerm tdX[2] = {
                {{dY, N, false}, {W, K, false}, N, 1.f},
                {{dT, R, false}, {A, K, false}, R, 1.f},
            };
            gemm(M, K, tdX, 2, dX, K, nullptr, false);
        }
        // dbias (+)= column sums of dY
        if (dbias && N > 0) {
            constexpr int64_t CB = 256;
#pragma omp parallel for schedule(static) if (M * N >= (int64_t(1) << 16))
            for (int64_t j0 = 0; j0 < N; j0 += CB) {
                const int64_t je = std::min(N, j0 + CB);
                float s[CB];
                for (int64_t j = j0; j < je; ++j) s[j - j0] = acc ? dbias[j] : 0.f;
                for (int64_t i = 0; i < M; ++i) {
                    const float* row = dY + i * N;
                    for (int64_t j = j0; j < je; ++j) s[j - j0] += row[j];
                }
                for (int64_t j = j0; j < je; ++j) dbias[j] = s[j - j0];
            }
        }
        return LORA_OK;
    });
}

int lora_merge(int64_t K, int64_t N, int64_t R, float scale, float* W, const float* A, const float* B) {
    if (K < 0 || N < 0 || R < 0) return LORA_EINVAL;
    if (N > 0 && K > 0 && !W) return LORA_EINVAL;
    if (R > 0 && ((K > 0 && !A) || (N > 0 && !B))) return LORA_EINVAL;
    return guarded([&] { merge_impl(K, N, R, scale, W, A, B); return LORA_OK; });
}

int lora_unmerge(int64_t K, int64_t N, int64_t R, float scale, float* W, const float* A, const float* B) {
    return lora_merge(K, N, R, -scale, W, A, B);
}

int lora_forward_multi(int64_t M, int64_t K, int64_t N, int64_t R,
                       const float* X, const float* W, const float* bias,
                       int64_t num_segments, const int64_t* seg_offsets,
                       const int32_t* seg_adapter, int64_t num_adapters,
                       const float* A_stack, const float* B_stack,
                       const float* scales, float* Y) {
    if (M < 0 || K < 0 || N < 0 || R < 0) return LORA_EINVAL;
    if ((M > 0 && N > 0 && !Y) || (M > 0 && K > 0 && !X) || (N > 0 && K > 0 && !W)) return LORA_EINVAL;
    if (num_segments < 0 || num_adapters < 0 || !seg_offsets) return LORA_EINVAL;
    if (num_segments > 0 && !seg_adapter) return LORA_EINVAL;
    if (num_adapters > 0 && R > 0 && ((K > 0 && !A_stack) || (N > 0 && !B_stack) || !scales))
        return LORA_EINVAL;
    if (seg_offsets[0] != 0 || seg_offsets[num_segments] != M) return LORA_EINVAL;
    for (int64_t g = 0; g < num_segments; ++g) {
        if (seg_offsets[g + 1] < seg_offsets[g]) return LORA_EINVAL;
        if (seg_adapter[g] < -1 || seg_adapter[g] >= num_adapters) return LORA_EINVAL;
    }
    return guarded([&] {
        // Base model for every row.
        const GemmTerm base{{X, K, false}, {W, K, true}, K, 1.f};
        gemm(M, N, &base, 1, Y, N, bias, false);
        if (R == 0 || K == 0 || N == 0) return LORA_OK;

        // Large segments: shrink + expand GEMMs on the segment's rows.
        // Small segments: gathered into one list handled in a single pass.
        std::vector<int64_t> small_row;
        std::vector<int32_t> small_ad;
        int64_t max_big = 0;
        for (int64_t g = 0; g < num_segments; ++g) {
            const int64_t len = seg_offsets[g + 1] - seg_offsets[g];
            if (seg_adapter[g] < 0 || len == 0) continue;
            if (len >= kMultiGemmRows) {
                max_big = std::max(max_big, len);
            } else {
                for (int64_t m = seg_offsets[g]; m < seg_offsets[g + 1]; ++m) {
                    small_row.push_back(m);
                    small_ad.push_back(seg_adapter[g]);
                }
            }
        }

        if (max_big > 0) {
            float* T = scratch(tl_T, max_big * R);
            for (int64_t g = 0; g < num_segments; ++g) {
                const int64_t o = seg_offsets[g], len = seg_offsets[g + 1] - o;
                const int32_t a = seg_adapter[g];
                if (a < 0 || len < kMultiGemmRows) continue;
                const float* Aa = A_stack + static_cast<int64_t>(a) * R * K;
                const float* Ba = B_stack + static_cast<int64_t>(a) * N * R;
                shrink(len, K, R, X + o * K, Aa, T);
                const GemmTerm up{{T, R, false}, {Ba, R, true}, R, scales[a]};
                gemm(len, N, &up, 1, Y + o * N, N, nullptr, true);
            }
        }

        const int64_t ns = static_cast<int64_t>(small_row.size());
        if (ns > 0) {
            float* Ts = scratch(tl_dT, ns * R);
            constexpr int64_t NCH = 512;
            const int64_t nchunks = (N + NCH - 1) / NCH;
            const bool par = ns * (K + N) * R >= (int64_t(1) << 16);
#pragma omp parallel if (par)
            {
                // shrink: Ts[idx] = A_a x_m, four rank rows per x load
#pragma omp for schedule(static)
                for (int64_t idx = 0; idx < ns; ++idx) {
                    const float* x = X + small_row[idx] * K;
                    const float* Aa = A_stack + static_cast<int64_t>(small_ad[idx]) * R * K;
                    for (int64_t r = 0; r < R; r += 4) {
                        const int cnt = static_cast<int>(std::min<int64_t>(4, R - r));
                        const float* rows[4];
                        for (int q = 0; q < cnt; ++q) rows[q] = Aa + (r + q) * K;
                        lora::simd::dot_rows_n(cnt, rows, x, K, Ts + idx * R + r);
                    }
                }
                // expand: y_m += s_a * B_a t_m
#pragma omp for collapse(2) schedule(static)
                for (int64_t idx = 0; idx < ns; ++idx) {
                    for (int64_t c = 0; c < nchunks; ++c) {
                        const int32_t a = small_ad[idx];
                        const float s = scales[a];
                        const float* t = Ts + idx * R;
                        const float* Ba = B_stack + static_cast<int64_t>(a) * N * R;
                        float* y = Y + small_row[idx] * N;
                        const int64_t ne = std::min(N, (c + 1) * NCH);
                        for (int64_t n = c * NCH; n < ne; ++n) y[n] += s * lora::simd::dot(t, Ba + n * R, R);
                    }
                }
            }
        }
        return LORA_OK;
    });
}

int lora_sgemm(int transA, int transB, int64_t M, int64_t N, int64_t K, float alpha,
               const float* A, int64_t lda, const float* B, int64_t ldb,
               int accumulate, float* C, int64_t ldc) {
    if (M < 0 || N < 0 || K < 0) return LORA_EINVAL;
    if (M > 0 && N > 0 && (!C || ldc < N)) return LORA_EINVAL;
    if (M > 0 && K > 0 && (!A || lda < (transA ? M : K))) return LORA_EINVAL;
    if (N > 0 && K > 0 && (!B || ldb < (transB ? K : N))) return LORA_EINVAL;
    return guarded([&] {
        const GemmTerm t{{A, lda, transA != 0}, {B, ldb, transB != 0}, K, alpha};
        gemm(M, N, &t, 1, C, ldc, nullptr, accumulate != 0);
        return LORA_OK;
    });
}

void lora_set_num_threads(int n) {
#ifdef _OPENMP
    if (n > 0) omp_set_num_threads(n);
#else
    (void)n;
#endif
}

int lora_get_num_threads(void) {
#ifdef _OPENMP
    return omp_get_max_threads();
#else
    return 1;
#endif
}

const char* lora_isa(void) { return lora::isa_name(); }

}  // extern "C"
