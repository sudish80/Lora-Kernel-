// Internal multi-term GEMM engine.
//
//   C[M,N] = (accumulate ? C : 0) + bias[N] (broadcast over rows, optional)
//            + sum_t alpha_t * opA_t[M, k_t] * opB_t[k_t, N]
//
// The terms share one output and are reduced as one GEMM whose inner
// dimension is the concatenation k_0 + k_1 + ... . That is what lets the
// LoRA forward fold X W^T and (s*T) B^T into a single pass over C.
//
//   opA(i,k) = a.trans ? a.ptr[k*a.ld + i] : a.ptr[i*a.ld + k]
//   opB(k,j) = b.trans ? b.ptr[j*b.ld + k] : b.ptr[k*b.ld + j]
#pragma once

#include <cstdint>

namespace lora {

struct MatRef {
    const float* ptr;
    int64_t ld;
    bool trans;
};

struct GemmTerm {
    MatRef a;
    MatRef b;
    int64_t k;
    float alpha;
};

constexpr int kMaxGemmTerms = 4;

// nterms <= kMaxGemmTerms. Throws std::bad_alloc if scratch cannot be allocated.
void gemm(int64_t M, int64_t N, const GemmTerm* terms, int nterms,
          float* C, int64_t ldc, const float* bias, bool accumulate);

const char* isa_name();
int kernel_mr();
int kernel_nr();

}  // namespace lora
