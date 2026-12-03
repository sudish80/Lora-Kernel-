# lora_kernels

CPU compute kernels for **LoRA (Low-Rank Adaptation)** layers in C++17, with a C API, NumPy bindings, tests and benchmarks.
No dependencies beyond a C++ compiler and OpenMP.

**Full documentation:** `docs/lora_kernels_documentation.pdf`. It includes real terminal screenshots of every run and the before/after comparisons. The screenshots are also in `docs/screenshots/`.

| Operation | Function |
|---|---|
| Fused forward (training and inference) | `lora_forward` |
| Backward: dA, dB, dX, dbias (W frozen) | `lora_backward` |
| Merge / unmerge the adapter into W | `lora_merge`, `lora_unmerge` |
| Many adapters in one batch (S-LoRA / Punica style serving) | `lora_forward_multi` |
| General row-major SGEMM used underneath | `lora_sgemm` |

## The maths and the memory layout

Layouts match PyTorch `nn.Linear` and Hugging Face PEFT, so tensors pass through without copies:

```
X [M,K]  activations (M = batch*seq tokens)      A [R,K]  PEFT lora_A.weight
W [N,K]  frozen base weight                       B [N,R]  PEFT lora_B.weight
bias [N] optional                                 scale = lora_alpha / R   (alpha/sqrt(R) for rsLoRA)

forward:   T  = X A^T                    Y  = X W^T + bias + scale * T B^T
backward:  dT = scale * dY B             dB = scale * dY^T T
           dA = dT^T X                   dX = dY W + dT A          dbias = colsum(dY)
```

## Build, test, benchmark

```bash
cmake -S . -B build -DLORA_ISA=native
```

```bash
cmake --build build -j
```

```bash
./build/test_lora
```

```bash
./build/bench_lora
```

```bash
python3 python/check_numpy.py
```

Before/after comparison (textbook C++ vs these kernels), the fine-tuning demo and mutation testing:

```bash
./build/before_after naive
```

```bash
./build/before_after optimized
```

```bash
./build/finetune_demo
```

```bash
tests/mutation_test.sh
```

`LORA_ISA` selects the micro-kernel: `native` (default), `avx512`, `avx2`, or `generic` (portable C++, works on any CPU including ARM).
Outputs: `build/liblora_kernels.a`, `build/liblora_kernels.so`, header `include/lora_kernels.h`.

## Usage

C / C++:

```c
#include "lora_kernels.h"
// forward; keep T for the backward pass (pass NULL at inference)
lora_forward(M, K, N, R, alpha / R, X, W, bias, A, B, Y, T);
// backward; pass T = NULL to recompute it instead of storing it
lora_backward(M, K, N, R, alpha / R, X, W, A, B, T, dY, dX, dA, dB, NULL, /*accumulate=*/0);
// deploy: fold the adapter into W, run a plain layer, undo later
lora_merge(K, N, R, alpha / R, W, A, B);
```

Python (ctypes, no compile step):

```python
import lora_kernels as lk                     # python/lora_kernels.py
Y, T = lk.forward(X, W, A, B, scale=alpha / r, bias=b, return_T=True)
g = lk.backward(X, W, A, B, alpha / r, dY, T=T)   # g["dA"], g["dB"], g["dX"]
```

Every function returns `LORA_OK` (0) or a negative error code (`LORA_EINVAL`, `LORA_ENOMEM`).
Threads: `lora_set_num_threads(n)` or `OMP_NUM_THREADS`.

## How it works

**1. The fused forward is a single GEMM.** The LoRA term is folded into the base GEMM by extending its reduction dimension:

```
Y = [ X | scale*T ] · [ W | B ]^T        (inner dimension K + R)
```

So the output is written once, with no second pass to add the adapter. The engine (`src/gemm.cpp`) takes a list of terms that share one output and treats them as one concatenated k-axis while packing. The R extra columns are merged into the last k-block, so they never cost an extra pass over Y.

**2. Blocked GEMM with a register micro-kernel.** The design is BLIS-style: operand panels are packed so the B panel sits in L1 and the A block in L2. The micro-kernel keeps the whole output tile in registers:

| ISA | Tile | Accumulator registers |
|---|---|---|
| AVX-512 | 12×32 | 24 zmm |
| AVX2 | 6×16 | 12 ymm |

The disassembly was checked: there are no stack spills in the inner loop. Packing W, which needs a transpose, uses 8×8 SIMD transposes. Work is split across threads with OpenMP over a 2-D grid of output tiles.

**3. Small-M paths for decode.** When M ≤ 8, packing costs more than it saves, so two other paths skip it:

| Path | Computes | Used by |
|---|---|---|
| Dot-product | `X W^T` layout | forward |
| Row-axpy | `dY W` layout | backward dX |

Both stream each weight row exactly once. That makes decode (M = 1–4) memory-bound, which is the right bound for it.

**4. Multi-adapter serving.** Rows are grouped into segments, and each segment names an adapter (or −1 for none). The base layer runs once for the whole batch. Large segments then run shrink and expand GEMMs. Small ones, such as one token per request in decode, are gathered into a single parallel pass instead of many tiny GEMMs.

**5. Deterministic.** Results are bit-identical for any thread count, because every output tile is reduced in a fixed order. The tests check this.

## Verification

| Check | Result |
|---|---|
| `test_lora` (721 checks) | Pass on all three ISA builds (avx512, avx2, generic) |
| Error criterion | Each float result is compared with a float64 reference against a forward-error bound `depth · u · Σ|terms|`. Worst case seen: 0.17 of the bound. |
| Gradient formulas | Confirmed by finite differences in float64 (max diff 2e-10) |
| Mutation test (`tests/mutation_test.sh`) | 9 bugs planted one at a time (missing bias, ignored scale, off-by-one k-tail, dropped SIMD tail, wrong adapter, …). 8 are caught. The 9th changes padding values that are discarded, so it has no observable effect. |
| `check_numpy.py` | Independent cross-check against NumPy float64: worst relative error 2.4e-6 |

## Performance

The test machine is a shared VM: 4 vCPUs, Intel Xeon with AVX-512, float32, 4 threads.
Run-to-run noise on this VM is about ±10%, so treat differences under 10% as noise.
Times are medians in milliseconds. Overheads are medians of paired per-round ratios.
"merged" is the plain layer with the adapter folded into W, the floor for any LoRA forward.
The table below is from one development run. Section 8 of `docs/lora_kernels_documentation.pdf` has the run behind the screenshots.

| M | K | N | R | merged | fused | unfused | fused overhead | fwd GF/s | backward | bwd GF/s |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 4096 | 4096 | 16 | 0.98 | 0.96 | 1.00 | +0.5% | 35 | 1.9 | 18 |
| 4 | 4096 | 4096 | 16 | 1.56 | 1.56 | 1.57 | +0.1% | 87 | 3.2 | 42 |
| 64 | 4096 | 4096 | 16 | 10.9 | 11.1 | 11.1 | +5.6% | 195 | 15.7 | 139 |
| 512 | 4096 | 4096 | 16 | 53.6 | 54.4 | 53.6 | −3.4% | 318 | 59.9 | 291 |
| 512 | 4096 | 4096 | 64 | 47.6 | 50.7 | 51.9 | +6.4% | 349 | 57.8 | 316 |
| 2048 | 4096 | 4096 | 16 | 181 | 189 | 185 | +3.7% | 367 | 207 | 337 |

Same LoRA layer against NumPy on OpenBLAS 0.3.34 on the same machine (`check_numpy.py`, the run shown in the PDF). Ratio = OpenBLAS time / lora_kernels time; above 1 means lora_kernels is faster. Ratios moved by about ±0.1 between runs.

| Workload | lora_kernels (ms) | OpenBLAS (ms) | Ratio |
|---|---:|---:|---:|
| Forward, M=1 | 1.20 | 1.13 | 0.93× |
| Forward, M=4 | 1.66 | 3.51 | 2.12× |
| Forward, M=64 | 12.99 | 11.11 | 0.86× |
| Forward, M=512 | 46.99 | 46.58 | 0.99× |
| Backward, M=512 | 56.94 | 41.76 | 0.73× |

Bottom line: lora_kernels wins clearly only at M=4. From M=64 up OpenBLAS is level or faster, by up to about 37% on the backward pass.

Multi-adapter batches with 4–8 different adapters cost 6–9% more than the base layer alone.

What the numbers say:

- **The adapter costs about 0–6% on top of the base layer**, and decode costs effectively nothing extra. That is close to the theoretical R/K plus the shrink cost.
- **Fused vs unfused is within noise on CPU.** The pass over Y that fusion saves is small next to the GEMM at these shapes. Fusion matters more on GPUs and for shapes with small K and large N.
- **Weak spot: M of 16–64 on the forward pass.** Transposing W into panels on every call is a large share of the time there. The standard fix is to pre-pack W once and keep it, as inference engines do (see next steps).

Tuning knobs (compile-time):

| Macro | Default | Meaning |
|---|---|---|
| `LORA_KC` | 256 | Depth of a packed block |
| `LORA_MC` | 8·MR | Rows per tile |
| `LORA_NB` | 4·NR | Columns per tile |
| `LORA_DOT_MAX_M` | 8 | Largest M that uses the small-M paths |

## Layout of the code

```
include/lora_kernels.h   C API (the only public header)
src/simd.h               one vector type per ISA (AVX-512 / AVX2 / portable)
src/gemm.{h,cpp}         multi-term packed GEMM, micro-kernel, small-M paths
src/lora.cpp             forward, backward, merge, multi-adapter, C API
tests/test_lora.cpp      reference implementations and the test suite
tests/mutation_test.sh   plants known bugs and checks the tests catch them
bench/bench_lora.cpp     benchmark harness
bench/before_after.cpp   textbook C++ vs lora_kernels, same workloads and data
examples/finetune_demo.cpp  end-to-end LoRA fine-tuning with these kernels
python/                  ctypes bindings and the NumPy cross-check
docs/                    PDF documentation, screenshots, the logs behind them, and the scripts that make them
```

## Limitations and next steps

- float32 only. BF16 (AVX512-BF16 / AMX) or INT8 base weights would roughly double throughput, and the hardware supports both.
- Weight pre-packing (`lora_pack_weight`) would remove the per-call transpose and fix the M = 16–64 forward.
- LoRA dropout is not applied inside the kernel. Apply it to X before the A path if you need it.
- CPU only. A CUDA version would reuse the same concatenated-K idea inside a tensor-core GEMM.
- A PyTorch `torch.autograd.Function` wrapper is a thin layer over `lora_forward` / `lora_backward`.
