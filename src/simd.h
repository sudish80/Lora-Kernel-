// Thin SIMD abstraction: one vector type V of W floats per ISA.
// The ISA is chosen at compile time from the compiler's target flags.
#pragma once

#include <cstdint>

#if defined(__AVX512F__)
#include <immintrin.h>
#define LORA_ISA_NAME "avx512"
namespace lora {
namespace simd {
constexpr int W = 16;
using V = __m512;
static inline V zero() { return _mm512_setzero_ps(); }
static inline V load(const float* p) { return _mm512_load_ps(p); }
static inline V loadu(const float* p) { return _mm512_loadu_ps(p); }
// Load n (1..W-1) floats, zero the rest. Masked lanes are never touched.
static inline V loadu_n(const float* p, int n) {
    return _mm512_maskz_loadu_ps(static_cast<__mmask16>((1u << n) - 1u), p);
}
static inline void storeu(float* p, V v) { _mm512_storeu_ps(p, v); }
static inline void storeu_n(float* p, V v, int n) {
    _mm512_mask_storeu_ps(p, static_cast<__mmask16>((1u << n) - 1u), v);
}
static inline V set1(float x) { return _mm512_set1_ps(x); }
static inline V add(V a, V b) { return _mm512_add_ps(a, b); }
static inline V fmadd(V a, V b, V c) { return _mm512_fmadd_ps(a, b, c); }
static inline float hsum(V v) { return _mm512_reduce_add_ps(v); }
}  // namespace simd
}  // namespace lora

#elif defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#define LORA_ISA_NAME "avx2"
namespace lora {
namespace simd {
constexpr int W = 8;
using V = __m256;
static inline V zero() { return _mm256_setzero_ps(); }
static inline V load(const float* p) { return _mm256_load_ps(p); }
static inline V loadu(const float* p) { return _mm256_loadu_ps(p); }
static inline V loadu_n(const float* p, int n) {
    alignas(32) static const int32_t mask[16] = {-1, -1, -1, -1, -1, -1, -1, -1,
                                                 0,  0,  0,  0,  0,  0,  0,  0};
    return _mm256_maskload_ps(p, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(mask + 8 - n)));
}
static inline void storeu(float* p, V v) { _mm256_storeu_ps(p, v); }
static inline void storeu_n(float* p, V v, int n) {
    alignas(32) static const int32_t mask[16] = {-1, -1, -1, -1, -1, -1, -1, -1,
                                                 0,  0,  0,  0,  0,  0,  0,  0};
    _mm256_maskstore_ps(p, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(mask + 8 - n)), v);
}
static inline V set1(float x) { return _mm256_set1_ps(x); }
static inline V add(V a, V b) { return _mm256_add_ps(a, b); }
static inline V fmadd(V a, V b, V c) { return _mm256_fmadd_ps(a, b, c); }
static inline float hsum(V v) {
    __m128 lo = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    __m128 sh = _mm_movehdup_ps(lo);
    __m128 s = _mm_add_ps(lo, sh);
    sh = _mm_movehl_ps(sh, s);
    return _mm_cvtss_f32(_mm_add_ss(s, sh));
}
}  // namespace simd
}  // namespace lora

#else
// Portable fallback (any CPU). The compiler auto-vectorises these loops.
#define LORA_ISA_NAME "generic"
namespace lora {
namespace simd {
constexpr int W = 8;
struct V {
    float v[W];
};
static inline V zero() { V r; for (int i = 0; i < W; ++i) r.v[i] = 0.f; return r; }
static inline V loadu(const float* p) { V r; for (int i = 0; i < W; ++i) r.v[i] = p[i]; return r; }
static inline V load(const float* p) { return loadu(p); }
static inline V loadu_n(const float* p, int n) {
    V r; for (int i = 0; i < W; ++i) r.v[i] = i < n ? p[i] : 0.f; return r;
}
static inline void storeu(float* p, V a) { for (int i = 0; i < W; ++i) p[i] = a.v[i]; }
static inline void storeu_n(float* p, V a, int n) { for (int i = 0; i < n; ++i) p[i] = a.v[i]; }
static inline V set1(float x) { V r; for (int i = 0; i < W; ++i) r.v[i] = x; return r; }
static inline V add(V a, V b) { V r; for (int i = 0; i < W; ++i) r.v[i] = a.v[i] + b.v[i]; return r; }
static inline V fmadd(V a, V b, V c) {
    V r; for (int i = 0; i < W; ++i) r.v[i] = a.v[i] * b.v[i] + c.v[i]; return r;
}
static inline float hsum(V a) { float s = 0.f; for (int i = 0; i < W; ++i) s += a.v[i]; return s; }
}  // namespace simd
}  // namespace lora
#endif

namespace lora {
namespace simd {

// out[r] = dot(a[r][0..n), b[0..n)) for ROWS rows sharing one b vector.
// Each b element is loaded once and reused across the rows.
template <int ROWS>
static inline void dot_rows(const float* const* a, const float* b, int64_t n, float* out) {
    V acc0[ROWS], acc1[ROWS];
    for (int r = 0; r < ROWS; ++r) { acc0[r] = zero(); acc1[r] = zero(); }
    int64_t k = 0;
    for (; k + 2 * W <= n; k += 2 * W) {
        const V b0 = loadu(b + k), b1 = loadu(b + k + W);
        for (int r = 0; r < ROWS; ++r) {
            acc0[r] = fmadd(loadu(a[r] + k), b0, acc0[r]);
            acc1[r] = fmadd(loadu(a[r] + k + W), b1, acc1[r]);
        }
    }
    if (k + W <= n) {
        const V b0 = loadu(b + k);
        for (int r = 0; r < ROWS; ++r) acc0[r] = fmadd(loadu(a[r] + k), b0, acc0[r]);
        k += W;
    }
    if (k < n) {
        const int rem = static_cast<int>(n - k);
        const V b0 = loadu_n(b + k, rem);
        for (int r = 0; r < ROWS; ++r) acc1[r] = fmadd(loadu_n(a[r] + k, rem), b0, acc1[r]);
    }
    for (int r = 0; r < ROWS; ++r) out[r] = hsum(add(acc0[r], acc1[r]));
}

// rows in 1..4
static inline void dot_rows_n(int rows, const float* const* a, const float* b, int64_t n, float* out) {
    switch (rows) {
        case 1: dot_rows<1>(a, b, n, out); break;
        case 2: dot_rows<2>(a, b, n, out); break;
        case 3: dot_rows<3>(a, b, n, out); break;
        default: dot_rows<4>(a, b, n, out); break;
    }
}

static inline float dot(const float* a, const float* b, int64_t n) {
    float r;
    dot_rows<1>(&a, b, n, &r);
    return r;
}

}  // namespace simd
}  // namespace lora
