"""Cross-check lora_kernels against NumPy (float64) and time it against
NumPy/OpenBLAS doing the same LoRA layer. Run from the repo root after building:

    python3 python/check_numpy.py
"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lora_kernels as lk  # noqa: E402

rng = np.random.default_rng(0)


def rand(*shape, s=1.0):
    return (rng.standard_normal(shape) * s).astype(np.float32)


def rel_err(got, ref):
    return float(np.max(np.abs(got - ref)) / (np.max(np.abs(ref)) + 1e-30))


def check_correctness():
    worst = 0.0
    for M, K, N, R in [(1, 4096, 4096, 16), (7, 333, 190, 8), (64, 1024, 768, 32), (300, 512, 1000, 4)]:
        s = 2.0
        X, W, A, B, b = rand(M, K), rand(N, K, s=0.02), rand(R, K, s=0.02), rand(N, R, s=0.02), rand(N)
        Xd, Wd, Ad, Bd = (a.astype(np.float64) for a in (X, W, A, B))
        Td = Xd @ Ad.T
        Yd = Xd @ Wd.T + b + s * Td @ Bd.T
        Y, T = lk.forward(X, W, A, B, s, bias=b, return_T=True)
        dY = rand(M, N)
        dYd = dY.astype(np.float64)
        g = lk.backward(X, W, A, B, s, dY, T=T, need_dbias=True)
        dTd = s * dYd @ Bd
        ref = {"dB": s * dYd.T @ Td, "dA": dTd.T @ Xd, "dX": dYd @ Wd + dTd @ Ad, "dbias": dYd.sum(0)}
        errs = {"Y": rel_err(Y, Yd), "T": rel_err(T, Td), **{k: rel_err(g[k], v) for k, v in ref.items()}}
        worst = max(worst, *errs.values())
        print(f"  M={M:4d} K={K:5d} N={N:5d} R={R:3d}  " + "  ".join(f"{k} {v:.1e}" for k, v in errs.items()))
    # merge round trip
    W, A, B = rand(256, 512), rand(16, 512), rand(256, 16)
    W0 = W.copy()
    lk.merge(W, A, B, 0.5)
    e_merge = rel_err(W, W0 + 0.5 * B.astype(np.float64) @ A)
    lk.unmerge(W, A, B, 0.5)
    e_unmerge = rel_err(W, W0)
    # multi-adapter
    M, K, N, R, nad = 40, 256, 300, 8, 3
    X, W = rand(M, K), rand(N, K)
    As, Bs, sc = rand(nad, R, K), rand(nad, N, R), np.array([0.5, 1.0, 2.0], np.float32)
    off, ad = [0, 2, 20, 21, 40], [1, 0, -1, 2]
    Y = lk.forward_multi(X, W, As, Bs, sc, off, ad)
    Yd = X.astype(np.float64) @ W.T
    for g in range(len(ad)):
        if ad[g] >= 0:
            rows = slice(off[g], off[g + 1])
            Yd[rows] += sc[ad[g]] * (X[rows].astype(np.float64) @ As[ad[g]].T) @ Bs[ad[g]].T
    e_multi = rel_err(Y, Yd)
    print(f"  merge {e_merge:.1e}  unmerge {e_unmerge:.1e}  multi-adapter {e_multi:.1e}")
    worst = max(worst, e_merge, e_unmerge, e_multi)
    assert worst < 1e-5, worst
    print(f"  OK: worst relative error vs float64 NumPy = {worst:.1e}")


def bench(fn, reps):
    fn()
    fn()
    t = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        t.append(time.perf_counter() - t0)
    t.sort()
    return t[len(t) // 2] * 1e3


def compare_speed():
    print("\n  same LoRA layer, median ms     lora_kernels   NumPy/OpenBLAS   speed-up")
    for M, K, N, R in [(1, 4096, 4096, 16), (4, 4096, 4096, 16), (64, 4096, 4096, 16), (512, 4096, 4096, 16)]:
        s = 2.0
        X, W, A, B, b = rand(M, K), rand(N, K, s=0.02), rand(R, K, s=0.02), rand(N, R, s=0.02), rand(N)
        reps = 31 if M < 64 else 11
        t_lk = bench(lambda: lk.forward(X, W, A, B, s, bias=b), reps)
        t_np = bench(lambda: X @ W.T + b + s * ((X @ A.T) @ B.T), reps)
        print(f"  forward  M={M:4d} K={K} N={N} R={R}  {t_lk:10.3f}   {t_np:14.3f}   {t_np / t_lk:6.2f}x")
    for M, K, N, R in [(512, 4096, 4096, 16)]:
        s = 2.0
        X, W, A, B, dY = rand(M, K), rand(N, K, s=0.02), rand(R, K, s=0.02), rand(N, R, s=0.02), rand(M, N)
        _, T = lk.forward(X, W, A, B, s, return_T=True)

        def np_bwd():
            dT = s * dY @ B
            return s * dY.T @ T, dT.T @ X, dY @ W + dT @ A

        t_lk = bench(lambda: lk.backward(X, W, A, B, s, dY, T=T), 11)
        t_np = bench(np_bwd, 11)
        print(f"  backward M={M:4d} K={K} N={N} R={R}  {t_lk:10.3f}   {t_np:14.3f}   {t_np / t_lk:6.2f}x")


if __name__ == "__main__":
    print(f"lora_kernels via ctypes  [isa={lk.isa()}]")
    check_correctness()
    compare_speed()
