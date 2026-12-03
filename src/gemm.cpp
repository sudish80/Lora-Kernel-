// Packed, cache-blocked SGEMM (BLIS-style) with a register-blocked
// micro-kernel, plus a dot-product path for very small M (LLM decode).
#include "gemm.h"

#include <algorithm>
#include <cstdlib>
#include <new>

#include "simd.h"

#ifdef _OPENMP
#include <omp.h>
#endif

namespace lora {
namespace {

using namespace simd;

// ---- blocking parameters ---------------------------------------------------
constexpr int NV = 2;            // vectors per micro-tile row
constexpr int NR = NV * W;       // micro-tile columns (32 avx512, 16 avx2/generic)
#if defined(__AVX512F__)
constexpr int MR = 12;           // 12x32 tile: 24 zmm accumulators
#else
constexpr int MR = 6;            // 6x16 tile: 12 ymm accumulators
#endif
#ifndef LORA_KC
#define LORA_KC 256
#endif
constexpr int64_t KC = LORA_KC;      // target depth of one packed block (L1-resident B panel)
#ifndef LORA_MC
#define LORA_MC MR * 8
#endif
constexpr int64_t MC = LORA_MC;   // rows per parallel work tile (L2-resident A block)
#ifndef LORA_NB
#define LORA_NB NR * 4
#endif
constexpr int64_t NB = LORA_NB;   // columns per parallel work tile
constexpr int64_t NC = 4096;     // columns per packed B block
constexpr int64_t MO = 4096;     // rows per packed A block (bounds scratch memory)
#ifndef LORA_DOT_MAX_M
#define LORA_DOT_MAX_M 8
#endif
constexpr int DOT_MAX_M = LORA_DOT_MAX_M;  // M at or below this uses the dot-product path
constexpr int64_t PAR_MIN_WORK = int64_t(1) << 16;  // MACs below which we stay serial

inline int64_t ceil_div(int64_t a, int64_t b) { return (a + b - 1) / b; }

// ---- per-calling-thread scratch, reused across calls ---------------------
struct AlignedBuf {
    float* p = nullptr;
    size_t cap = 0;
    float* get(size_t n) {
        if (n > cap) {
            std::free(p);
            p = nullptr;
            cap = 0;
            const size_t bytes = ((n * sizeof(float) + 63) / 64) * 64;
            p = static_cast<float*>(std::aligned_alloc(64, bytes));
            if (!p) throw std::bad_alloc();
            cap = n;
        }
        return p;
    }
    ~AlignedBuf() { std::free(p); }
};
thread_local AlignedBuf tl_apack, tl_bpack;

// ---- micro-kernel ----------------------------------------------------------
// C[0..MR, 0..NR) = (load_c ? C : 0) + bias + Ap(kc x MR)^T-panel * Bp(kc x NR)-panel
inline void ukernel_full(int64_t kc, const float* __restrict Ap, const float* __restrict Bp,
                         float* C, int64_t ldc, const float* bias, bool load_c) {
    V c[MR][NV];
#pragma GCC unroll 16
    for (int i = 0; i < MR; ++i)
#pragma GCC unroll 4
        for (int v = 0; v < NV; ++v) c[i][v] = load_c ? loadu(C + i * ldc + v * W) : zero();
    if (bias) {
        V bb[NV];
#pragma GCC unroll 4
        for (int v = 0; v < NV; ++v) bb[v] = loadu(bias + v * W);
#pragma GCC unroll 16
        for (int i = 0; i < MR; ++i)
#pragma GCC unroll 4
            for (int v = 0; v < NV; ++v) c[i][v] = add(c[i][v], bb[v]);
    }
    for (int64_t k = 0; k < kc; ++k) {
        V b[NV];
#pragma GCC unroll 4
        for (int v = 0; v < NV; ++v) b[v] = load(Bp + v * W);
#pragma GCC unroll 16
        for (int i = 0; i < MR; ++i) {
            const V a = set1(Ap[i]);
#pragma GCC unroll 4
            for (int v = 0; v < NV; ++v) c[i][v] = fmadd(a, b[v], c[i][v]);
        }
        Ap += MR;
        Bp += NR;
    }
#pragma GCC unroll 16
    for (int i = 0; i < MR; ++i)
#pragma GCC unroll 4
        for (int v = 0; v < NV; ++v) storeu(C + i * ldc + v * W, c[i][v]);
}

// Partial tile (rows < MR or cols < NR): run the full kernel on a stack tile.
void ukernel_edge(int64_t kc, const float* Ap, const float* Bp, float* C, int64_t ldc,
                  int rows, int cols, const float* bias, bool load_c) {
    alignas(64) float tmp[MR * NR];
    alignas(64) float tb[NR];
    for (int i = 0; i < MR; ++i)
        for (int j = 0; j < NR; ++j)
            tmp[i * NR + j] = (load_c && i < rows && j < cols) ? C[i * ldc + j] : 0.f;
    const float* bp = nullptr;
    if (bias) {
        for (int j = 0; j < NR; ++j) tb[j] = j < cols ? bias[j] : 0.f;
        bp = tb;
    }
    ukernel_full(kc, Ap, Bp, tmp, NR, bp, true);
    for (int i = 0; i < rows; ++i)
        for (int j = 0; j < cols; ++j) C[i * ldc + j] = tmp[i * NR + j];
}

#if defined(__AVX2__)
// dst[c * ldd + r] = src[r * lds + c] for an 8 x 8 block.
inline void transpose8x8(const float* src, int64_t lds, float* dst, int64_t ldd) {
    __m256 r0 = _mm256_loadu_ps(src + 0 * lds), r1 = _mm256_loadu_ps(src + 1 * lds);
    __m256 r2 = _mm256_loadu_ps(src + 2 * lds), r3 = _mm256_loadu_ps(src + 3 * lds);
    __m256 r4 = _mm256_loadu_ps(src + 4 * lds), r5 = _mm256_loadu_ps(src + 5 * lds);
    __m256 r6 = _mm256_loadu_ps(src + 6 * lds), r7 = _mm256_loadu_ps(src + 7 * lds);
    const __m256 t0 = _mm256_unpacklo_ps(r0, r1), t1 = _mm256_unpackhi_ps(r0, r1);
    const __m256 t2 = _mm256_unpacklo_ps(r2, r3), t3 = _mm256_unpackhi_ps(r2, r3);
    const __m256 t4 = _mm256_unpacklo_ps(r4, r5), t5 = _mm256_unpackhi_ps(r4, r5);
    const __m256 t6 = _mm256_unpacklo_ps(r6, r7), t7 = _mm256_unpackhi_ps(r6, r7);
    const __m256 u0 = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(1, 0, 1, 0));
    const __m256 u1 = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(3, 2, 3, 2));
    const __m256 u2 = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(1, 0, 1, 0));
    const __m256 u3 = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(3, 2, 3, 2));
    const __m256 u4 = _mm256_shuffle_ps(t4, t6, _MM_SHUFFLE(1, 0, 1, 0));
    const __m256 u5 = _mm256_shuffle_ps(t4, t6, _MM_SHUFFLE(3, 2, 3, 2));
    const __m256 u6 = _mm256_shuffle_ps(t5, t7, _MM_SHUFFLE(1, 0, 1, 0));
    const __m256 u7 = _mm256_shuffle_ps(t5, t7, _MM_SHUFFLE(3, 2, 3, 2));
    _mm256_storeu_ps(dst + 0 * ldd, _mm256_permute2f128_ps(u0, u4, 0x20));
    _mm256_storeu_ps(dst + 1 * ldd, _mm256_permute2f128_ps(u1, u5, 0x20));
    _mm256_storeu_ps(dst + 2 * ldd, _mm256_permute2f128_ps(u2, u6, 0x20));
    _mm256_storeu_ps(dst + 3 * ldd, _mm256_permute2f128_ps(u3, u7, 0x20));
    _mm256_storeu_ps(dst + 4 * ldd, _mm256_permute2f128_ps(u0, u4, 0x31));
    _mm256_storeu_ps(dst + 5 * ldd, _mm256_permute2f128_ps(u1, u5, 0x31));
    _mm256_storeu_ps(dst + 6 * ldd, _mm256_permute2f128_ps(u2, u6, 0x31));
    _mm256_storeu_ps(dst + 7 * ldd, _mm256_permute2f128_ps(u3, u7, 0x31));
}
#endif

// ---- the concatenated reduction dimension ----------------------------------
struct KTerms {
    GemmTerm t[kMaxGemmTerms];
    int64_t off[kMaxGemmTerms];  // start of term s in the virtual k axis
    int n = 0;
    int64_t total = 0;
};

// Calls f(term, local_k0, len, dst_k0) for each term overlapping [p0, p0 + kc).
template <class F>
inline void for_each_chunk(const KTerms& kt, int64_t p0, int64_t kc, F&& f) {
    for (int s = 0; s < kt.n; ++s) {
        const int64_t lo = std::max(p0, kt.off[s]);
        const int64_t hi = std::min(p0 + kc, kt.off[s] + kt.t[s].k);
        if (lo < hi) f(kt.t[s], lo - kt.off[s], hi - lo, lo - p0);
    }
}

// Pack rows [i0, i0+rows) x virtual k [p0, p0+kc) of the A operands into a
// kc x MR panel (k-major), scaling by alpha and zero-padding rows to MR.
void pack_A(float* dst, const KTerms& kt, int64_t i0, int rows, int64_t p0, int64_t kc) {
    for_each_chunk(kt, p0, kc, [&](const GemmTerm& g, int64_t lk, int64_t len, int64_t dk) {
        float* d = dst + dk * MR;
        const float al = g.alpha;
        if (!g.a.trans) {
            for (int i = 0; i < rows; ++i) {
                const float* s = g.a.ptr + (i0 + i) * g.a.ld + lk;
                for (int64_t k = 0; k < len; ++k) d[k * MR + i] = al * s[k];
            }
        } else {
            for (int64_t k = 0; k < len; ++k) {
                const float* s = g.a.ptr + (lk + k) * g.a.ld + i0;
                for (int i = 0; i < rows; ++i) d[k * MR + i] = al * s[i];
            }
        }
        if (rows < MR)
            for (int64_t k = 0; k < len; ++k)
                for (int i = rows; i < MR; ++i) d[k * MR + i] = 0.f;
    });
}

// Pack virtual k [p0, p0+kc) x columns [j0, j0+cols) of the B operands into a
// kc x NR panel (k-major), zero-padding columns to NR.
void pack_B(float* dst, const KTerms& kt, int64_t j0, int cols, int64_t p0, int64_t kc) {
    for_each_chunk(kt, p0, kc, [&](const GemmTerm& g, int64_t lk, int64_t len, int64_t dk) {
        float* d = dst + dk * NR;
        if (!g.b.trans) {
            for (int64_t k = 0; k < len; ++k) {
                const float* s = g.b.ptr + (lk + k) * g.b.ld + j0;
                float* dd = d + k * NR;
                int j = 0;
                for (; j < cols; ++j) dd[j] = s[j];
                for (; j < NR; ++j) dd[j] = 0.f;
            }
        } else {
            // B stored N x K (e.g. a weight matrix): transpose while packing.
#if defined(__AVX2__)
            if (cols == NR) {
                for (int j = 0; j < NR; j += 8) {
                    const float* s = g.b.ptr + (j0 + j) * g.b.ld + lk;
                    int64_t k = 0;
                    for (; k + 8 <= len; k += 8) transpose8x8(s + k, g.b.ld, d + k * NR + j, NR);
                    for (; k < len; ++k)
                        for (int jj = 0; jj < 8; ++jj) d[k * NR + j + jj] = s[jj * g.b.ld + k];
                }
                return;
            }
#endif
            // Walk k in short strips so the NR source rows stay in L1.
            constexpr int64_t KS = 16;
            for (int64_t k0 = 0; k0 < len; k0 += KS) {
                const int64_t ke = std::min(len, k0 + KS);
                for (int j = 0; j < cols; ++j) {
                    const float* s = g.b.ptr + (j0 + j) * g.b.ld + lk;
                    for (int64_t k = k0; k < ke; ++k) d[k * NR + j] = s[k];
                }
                if (cols < NR)
                    for (int64_t k = k0; k < ke; ++k)
                        for (int j = cols; j < NR; ++j) d[k * NR + j] = 0.f;
            }
        }
    });
}

// ---- small-M path: one dot product per output, no packing -----------------
// Used when every term has A rows and B "rows" contiguous along k
// (X W^T layout). For decode (M = 1..4) this streams each weight row once.
void gemm_dot(int64_t M, int64_t N, const KTerms& kt, float* C, int64_t ldc,
              const float* bias, bool accumulate) {
    const int rows = static_cast<int>(M);
    const bool par = M * N * kt.total >= PAR_MIN_WORK / 2;
#pragma omp parallel for schedule(static) if (par)
    for (int64_t j = 0; j < N; ++j) {
        float acc[DOT_MAX_M];
        for (int i = 0; i < rows; ++i)
            acc[i] = (accumulate ? C[i * ldc + j] : 0.f) + (bias ? bias[j] : 0.f);
        for (int s = 0; s < kt.n; ++s) {
            const GemmTerm& g = kt.t[s];
            const float* brow = g.b.ptr + j * g.b.ld;  // stays in L1 across row groups
            for (int i0 = 0; i0 < rows; i0 += 4) {
                const int cnt = std::min(4, rows - i0);
                const float* arow[4];
                for (int q = 0; q < cnt; ++q) arow[q] = g.a.ptr + (i0 + q) * g.a.ld;
                float out[4];
                dot_rows_n(cnt, arow, brow, g.k, out);
                for (int q = 0; q < cnt; ++q) acc[i0 + q] += g.alpha * out[q];
            }
        }
        for (int i = 0; i < rows; ++i) C[i * ldc + j] = acc[i];
    }
}

// ---- small-M path for B stored K x N (e.g. dX = dY W in the backward) ------
// C rows are built as sums of scaled B rows, so B streams once, unpacked.
template <int ROWS>
void axpy_rows(const KTerms& kt, int64_t i0, int64_t j0, int cols, float* C, int64_t ldc,
               const float* bias, bool accumulate) {
    constexpr int NVJ = 4;  // vectors per column chunk
    int n_v[NVJ];
    for (int v = 0; v < NVJ; ++v) n_v[v] = std::max(0, std::min(W, cols - v * W));
    auto ld = [&](const float* p, int v) { return n_v[v] == W ? loadu(p) : n_v[v] > 0 ? loadu_n(p, n_v[v]) : zero(); };
    V acc[ROWS][NVJ];
    for (int r = 0; r < ROWS; ++r)
        for (int v = 0; v < NVJ; ++v) {
            acc[r][v] = accumulate ? ld(C + (i0 + r) * ldc + j0 + v * W, v) : zero();
            if (bias) acc[r][v] = add(acc[r][v], ld(bias + j0 + v * W, v));
        }
    for (int s = 0; s < kt.n; ++s) {
        const GemmTerm& g = kt.t[s];
        const float* arow[ROWS];
        for (int r = 0; r < ROWS; ++r) arow[r] = g.a.ptr + (i0 + r) * g.a.ld;
        for (int64_t k = 0; k < g.k; ++k) {
            const float* brow = g.b.ptr + k * g.b.ld + j0;
            V b[NVJ];
            for (int v = 0; v < NVJ; ++v) b[v] = ld(brow + v * W, v);
            for (int r = 0; r < ROWS; ++r) {
                const V a = set1(g.alpha * arow[r][k]);
                for (int v = 0; v < NVJ; ++v) acc[r][v] = fmadd(a, b[v], acc[r][v]);
            }
        }
    }
    for (int r = 0; r < ROWS; ++r)
        for (int v = 0; v < NVJ; ++v) {
            float* c = C + (i0 + r) * ldc + j0 + v * W;
            if (n_v[v] == W) storeu(c, acc[r][v]);
            else if (n_v[v] > 0) storeu_n(c, acc[r][v], n_v[v]);
        }
}

void gemm_axpy(int64_t M, int64_t N, const KTerms& kt, float* C, int64_t ldc,
               const float* bias, bool accumulate) {
    constexpr int64_t JB = 4 * W;
    const int64_t nch = ceil_div(N, JB);
    const bool par = M * N * kt.total >= PAR_MIN_WORK / 2;
#pragma omp parallel for schedule(static) if (par)
    for (int64_t c = 0; c < nch; ++c) {
        const int64_t j0 = c * JB;
        const int cols = static_cast<int>(std::min(JB, N - j0));
        for (int64_t i0 = 0; i0 < M; i0 += 4) {
            switch (std::min<int64_t>(4, M - i0)) {
                case 1: axpy_rows<1>(kt, i0, j0, cols, C, ldc, bias, accumulate); break;
                case 2: axpy_rows<2>(kt, i0, j0, cols, C, ldc, bias, accumulate); break;
                case 3: axpy_rows<3>(kt, i0, j0, cols, C, ldc, bias, accumulate); break;
                default: axpy_rows<4>(kt, i0, j0, cols, C, ldc, bias, accumulate); break;
            }
        }
    }
}

// ---- general path -----------------------------------------------------------
void gemm_packed(int64_t M, int64_t N, const KTerms& kt, float* C, int64_t ldc,
                 const float* bias, bool accumulate) {
    const int64_t Kt = kt.total;
    // Split the virtual k axis into nkb near-equal blocks. A small tail
    // (e.g. the R LoRA columns after K) is merged into the previous block,
    // so the LoRA term never costs an extra pass over C.
    int64_t nkb = ceil_div(Kt, KC);
    if (nkb > 1 && Kt - (nkb - 1) * KC < KC / 4) --nkb;
    const int64_t kcb = ceil_div(Kt, nkb);

    const int64_t mo_max = std::min(M, MO);
    const int64_t nc_max = std::min(N, NC);
    float* Ap = tl_apack.get(static_cast<size_t>(ceil_div(mo_max, MR) * MR * kcb));
    float* Bp = tl_bpack.get(static_cast<size_t>(ceil_div(nc_max, NR) * NR * kcb));

    const bool par = M * N * Kt >= PAR_MIN_WORK;
#pragma omp parallel if (par)
    {
        for (int64_t i0 = 0; i0 < M; i0 += MO) {
            const int64_t mo = std::min(MO, M - i0);
            const int64_t mpan = ceil_div(mo, MR);
            for (int64_t b = 0; b < nkb; ++b) {
                const int64_t p0 = b * kcb;
                const int64_t kc = std::min(kcb, Kt - p0);
                const bool load_c = accumulate || b > 0;
                const float* bias_b = (b == 0) ? bias : nullptr;

#pragma omp for schedule(static)
                for (int64_t ip = 0; ip < mpan; ++ip) {
                    const int rows = static_cast<int>(std::min<int64_t>(MR, mo - ip * MR));
                    pack_A(Ap + ip * MR * kc, kt, i0 + ip * MR, rows, p0, kc);
                }

                for (int64_t j0 = 0; j0 < N; j0 += NC) {
                    const int64_t nc = std::min(NC, N - j0);
                    const int64_t npan = ceil_div(nc, NR);

#pragma omp for schedule(static)
                    for (int64_t jp = 0; jp < npan; ++jp) {
                        const int cols = static_cast<int>(std::min<int64_t>(NR, nc - jp * NR));
                        pack_B(Bp + jp * NR * kc, kt, j0 + jp * NR, cols, p0, kc);
                    }

                    const int64_t mt = ceil_div(mo, MC);
                    const int64_t nt = ceil_div(nc, NB);
#pragma omp for collapse(2) schedule(dynamic, 1)
                    for (int64_t ti = 0; ti < mt; ++ti) {
                        for (int64_t tj = 0; tj < nt; ++tj) {
                            const int64_t ip_lo = ti * (MC / MR), ip_hi = std::min(mpan, ip_lo + MC / MR);
                            const int64_t jp_lo = tj * (NB / NR), jp_hi = std::min(npan, jp_lo + NB / NR);
                            for (int64_t jp = jp_lo; jp < jp_hi; ++jp) {
                                const int cols = static_cast<int>(std::min<int64_t>(NR, nc - jp * NR));
                                const float* bpan = Bp + jp * NR * kc;
                                const int64_t j = j0 + jp * NR;
                                const float* bb = bias_b ? bias_b + j : nullptr;
                                for (int64_t ip = ip_lo; ip < ip_hi; ++ip) {
                                    const int rows = static_cast<int>(std::min<int64_t>(MR, mo - ip * MR));
                                    float* c = C + (i0 + ip * MR) * ldc + j;
                                    const float* apan = Ap + ip * MR * kc;
                                    if (rows == MR && cols == NR)
                                        ukernel_full(kc, apan, bpan, c, ldc, bb, load_c);
                                    else
                                        ukernel_edge(kc, apan, bpan, c, ldc, rows, cols, bb, load_c);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

}  // namespace

void gemm(int64_t M, int64_t N, const GemmTerm* terms, int nterms,
          float* C, int64_t ldc, const float* bias, bool accumulate) {
    if (M <= 0 || N <= 0) return;
    KTerms kt;
    for (int s = 0; s < nterms && s < kMaxGemmTerms; ++s) {
        if (terms[s].k <= 0) continue;
        kt.t[kt.n] = terms[s];
        kt.off[kt.n] = kt.total;
        kt.total += terms[s].k;
        ++kt.n;
    }
    if (kt.total == 0) {  // no reduction: C = (accumulate ? C : 0) + bias
        for (int64_t i = 0; i < M; ++i)
            for (int64_t j = 0; j < N; ++j)
                C[i * ldc + j] = (accumulate ? C[i * ldc + j] : 0.f) + (bias ? bias[j] : 0.f);
        return;
    }
    bool dot_ok = M <= DOT_MAX_M, axpy_ok = M <= DOT_MAX_M;
    for (int s = 0; s < kt.n; ++s) {
        dot_ok = dot_ok && !kt.t[s].a.trans && kt.t[s].b.trans;    // C = A B^T, B is N x K
        axpy_ok = axpy_ok && !kt.t[s].a.trans && !kt.t[s].b.trans; // C = A B,   B is K x N
    }
    if (dot_ok)
        gemm_dot(M, N, kt, C, ldc, bias, accumulate);
    else if (axpy_ok)
        gemm_axpy(M, N, kt, C, ldc, bias, accumulate);
    else
        gemm_packed(M, N, kt, C, ldc, bias, accumulate);
}

const char* isa_name() { return LORA_ISA_NAME; }
int kernel_mr() { return MR; }
int kernel_nr() { return NR; }

}  // namespace lora
