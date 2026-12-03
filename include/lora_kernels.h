/*
 * lora_kernels — CPU compute kernels for LoRA (Low-Rank Adaptation) layers.
 *
 * Layout conventions (row-major, contiguous, float32), identical to PyTorch
 * nn.Linear / Hugging Face PEFT, so tensors can be passed without copies:
 *
 *   X    [M, K]   input activations   (M = tokens = batch * seq_len, K = in_features)
 *   W    [N, K]   frozen base weight  (N = out_features)
 *   bias [N]      optional base bias  (may be NULL)
 *   A    [R, K]   LoRA down-projection, PEFT "lora_A.weight"
 *   B    [N, R]   LoRA up-projection,   PEFT "lora_B.weight"
 *   Y    [M, N]   output
 *   scale         lora_alpha / R  (or lora_alpha / sqrt(R) for rsLoRA)
 *
 *   Y = X W^T + bias + scale * (X A^T) B^T
 *
 * All functions return LORA_OK (0) on success or a negative error code.
 * Work is parallelised with OpenMP; set the thread count with
 * lora_set_num_threads() or OMP_NUM_THREADS.
 */
#ifndef LORA_KERNELS_H
#define LORA_KERNELS_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum {
    LORA_OK = 0,
    LORA_EINVAL = -1,   /* bad dimension, NULL pointer or bad segment table */
    LORA_ENOMEM = -2,   /* scratch allocation failed                        */
    LORA_EINTERNAL = -3 /* unexpected internal error                        */
};

/* ------------------------------------------------------------------------ */
/* Forward                                                                   */
/* ------------------------------------------------------------------------ */

/* Fused forward: one pass over Y.
 * The LoRA path is folded into the base GEMM by extending its reduction
 * dimension: Y = [X | scale*T] [W | B]^T with T = X A^T.
 * T_out [M, R] (optional) receives T = X A^T (unscaled) to be reused by
 * lora_backward(); pass NULL if not training. */
int lora_forward(int64_t M, int64_t K, int64_t N, int64_t R, float scale,
                 const float* X, const float* W, const float* bias,
                 const float* A, const float* B,
                 float* Y, float* T_out);

/* Reference "three separate kernels" forward (base GEMM, shrink, expand with
 * a second pass over Y). Same result as lora_forward; kept for benchmarking. */
int lora_forward_unfused(int64_t M, int64_t K, int64_t N, int64_t R, float scale,
                         const float* X, const float* W, const float* bias,
                         const float* A, const float* B,
                         float* Y, float* T_out);

/* ------------------------------------------------------------------------ */
/* Backward (training): W and bias frozen, gradients for A, B and X          */
/* ------------------------------------------------------------------------ */

/* Given dY [M, N]:
 *   dT = scale * dY B             [M, R]
 *   dB = scale * dY^T T           [N, R]
 *   dA = dT^T X                   [R, K]
 *   dX = dY W + dT A              [M, K]   (skipped if dX == NULL)
 *   dbias = sum over rows of dY   [N]      (skipped if dbias == NULL)
 * T = X A^T as saved by lora_forward(T_out); pass NULL to recompute it.
 * accumulate_param_grads != 0 adds into dA, dB, dbias (gradient accumulation);
 * otherwise they are overwritten. dX is always overwritten. */
int lora_backward(int64_t M, int64_t K, int64_t N, int64_t R, float scale,
                  const float* X, const float* W, const float* A, const float* B,
                  const float* T, const float* dY,
                  float* dX, float* dA, float* dB, float* dbias,
                  int accumulate_param_grads);

/* ------------------------------------------------------------------------ */
/* Deployment                                                                */
/* ------------------------------------------------------------------------ */

/* W += scale * B A   (merge adapter into the base weight for zero-overhead inference) */
int lora_merge(int64_t K, int64_t N, int64_t R, float scale,
               float* W, const float* A, const float* B);

/* W -= scale * B A   (undo lora_merge; exact up to float rounding) */
int lora_unmerge(int64_t K, int64_t N, int64_t R, float scale,
                 float* W, const float* A, const float* B);

/* ------------------------------------------------------------------------ */
/* Multi-adapter serving (one base model, many LoRAs in one batch)          */
/* ------------------------------------------------------------------------ */

/* Rows are grouped into segments: rows [seg_offsets[g], seg_offsets[g+1])
 * use adapter seg_adapter[g] (-1 = base model only).
 * seg_offsets has num_segments + 1 entries, starts at 0, ends at M, non-decreasing.
 * A_stack [num_adapters, R, K], B_stack [num_adapters, N, R], scales [num_adapters].
 * Adapters with a smaller rank are zero-padded to R.
 * Large segments run as GEMMs; small ones (decode-style, 1-15 rows) are
 * batched into a single gather kernel pass. */
int lora_forward_multi(int64_t M, int64_t K, int64_t N, int64_t R,
                       const float* X, const float* W, const float* bias,
                       int64_t num_segments, const int64_t* seg_offsets,
                       const int32_t* seg_adapter, int64_t num_adapters,
                       const float* A_stack, const float* B_stack,
                       const float* scales, float* Y);

/* ------------------------------------------------------------------------ */
/* Utilities                                                                 */
/* ------------------------------------------------------------------------ */

/* Row-major SGEMM used internally, exposed for convenience:
 *   C[M,N] = alpha * op(A)[M,K] * op(B)[K,N] + (accumulate ? C : 0)
 * op(A) = A if transA == 0 (A stored M x K), A^T if transA != 0 (A stored K x M).
 * op(B) = B if transB == 0 (B stored K x N), B^T if transB != 0 (B stored N x K). */
int lora_sgemm(int transA, int transB, int64_t M, int64_t N, int64_t K, float alpha,
               const float* A, int64_t lda, const float* B, int64_t ldb,
               int accumulate, float* C, int64_t ldc);

void lora_set_num_threads(int n);
int lora_get_num_threads(void);

/* "avx512", "avx2" or "generic": the micro-kernel compiled in. */
const char* lora_isa(void);

#ifdef __cplusplus
}
#endif

#endif /* LORA_KERNELS_H */
