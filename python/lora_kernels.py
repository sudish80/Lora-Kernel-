"""NumPy bindings for liblora_kernels (ctypes, no build step).

    import numpy as np, lora_kernels as lk
    Y, T = lk.forward(X, W, A, B, scale=alpha / r, bias=b, return_T=True)
    g = lk.backward(X, W, A, B, scale, dY, T=T)      # dict: dX, dA, dB (and dbias)

Arrays are float32, row-major; shapes follow PyTorch nn.Linear / PEFT:
X [M,K], W [N,K], bias [N], A [R,K] (lora_A.weight), B [N,R] (lora_B.weight).
The library is found via $LORA_KERNELS_LIB or ../build/liblora_kernels.so.
"""
import ctypes
import os

import numpy as np

_here = os.path.dirname(os.path.abspath(__file__))
_path = os.environ.get("LORA_KERNELS_LIB", os.path.join(_here, "..", "build", "liblora_kernels.so"))
_lib = ctypes.CDLL(_path)

_i64, _f32, _p, _int = ctypes.c_int64, ctypes.c_float, ctypes.c_void_p, ctypes.c_int
_lib.lora_forward.argtypes = [_i64] * 4 + [_f32] + [_p] * 7
_lib.lora_forward_unfused.argtypes = [_i64] * 4 + [_f32] + [_p] * 7
_lib.lora_backward.argtypes = [_i64] * 4 + [_f32] + [_p] * 10 + [_int]
_lib.lora_merge.argtypes = [_i64] * 3 + [_f32] + [_p] * 3
_lib.lora_unmerge.argtypes = [_i64] * 3 + [_f32] + [_p] * 3
_lib.lora_forward_multi.argtypes = [_i64] * 4 + [_p] * 3 + [_i64, _p, _p, _i64] + [_p] * 4
_lib.lora_isa.restype = ctypes.c_char_p
_lib.lora_get_num_threads.restype = _int
_lib.lora_set_num_threads.argtypes = [_int]

_ERRORS = {-1: "invalid argument", -2: "out of memory", -3: "internal error"}


def _check(rc):
    if rc != 0:
        raise RuntimeError(f"lora_kernels: {_ERRORS.get(rc, rc)}")


def _arr(a, dtype=np.float32):
    return np.ascontiguousarray(a, dtype=dtype)


def _ptr(a):
    return None if a is None else a.ctypes.data


def isa():
    return _lib.lora_isa().decode()


def set_num_threads(n):
    _lib.lora_set_num_threads(int(n))


def _dims(X, W, A, B):
    M, K = X.shape
    N, K2 = W.shape
    R, K3 = A.shape
    N2, R2 = B.shape
    if not (K == K2 == K3 and N == N2 and R == R2):
        raise ValueError(f"shape mismatch: X{X.shape} W{W.shape} A{A.shape} B{B.shape}")
    return M, K, N, R


def forward(X, W, A, B, scale, bias=None, return_T=False, fused=True):
    """Y = X W^T + bias + scale * (X A^T) B^T. With return_T, also T = X A^T."""
    X, W, A, B = _arr(X), _arr(W), _arr(A), _arr(B)
    bias = None if bias is None else _arr(bias)
    M, K, N, R = _dims(X, W, A, B)
    Y = np.empty((M, N), np.float32)
    T = np.empty((M, R), np.float32) if return_T else None
    fn = _lib.lora_forward if fused else _lib.lora_forward_unfused
    _check(fn(M, K, N, R, scale, _ptr(X), _ptr(W), _ptr(bias), _ptr(A), _ptr(B), _ptr(Y), _ptr(T)))
    return (Y, T) if return_T else Y


def backward(X, W, A, B, scale, dY, T=None, need_dX=True, need_dbias=False):
    """Gradients of a LoRA layer w.r.t. A, B, X (and bias). W is frozen."""
    X, W, A, B, dY = _arr(X), _arr(W), _arr(A), _arr(B), _arr(dY)
    T = None if T is None else _arr(T)
    M, K, N, R = _dims(X, W, A, B)
    out = {"dA": np.empty((R, K), np.float32), "dB": np.empty((N, R), np.float32)}
    if need_dX:
        out["dX"] = np.empty((M, K), np.float32)
    if need_dbias:
        out["dbias"] = np.empty((N,), np.float32)
    _check(_lib.lora_backward(M, K, N, R, scale, _ptr(X), _ptr(W), _ptr(A), _ptr(B), _ptr(T), _ptr(dY),
                              _ptr(out.get("dX")), _ptr(out["dA"]), _ptr(out["dB"]), _ptr(out.get("dbias")), 0))
    return out


def merge(W, A, B, scale):
    """In place: W += scale * B @ A. W must be a float32 C-contiguous array."""
    if W.dtype != np.float32 or not W.flags.c_contiguous:
        raise ValueError("merge() works in place: W must be float32 and C-contiguous")
    A, B = _arr(A), _arr(B)
    N, K = W.shape
    _check(_lib.lora_merge(K, N, A.shape[0], scale, _ptr(W), _ptr(A), _ptr(B)))


def unmerge(W, A, B, scale):
    merge(W, A, B, -scale)


def forward_multi(X, W, A_stack, B_stack, scales, seg_offsets, seg_adapter, bias=None):
    """Batched multi-adapter forward. Rows seg_offsets[g]:seg_offsets[g+1] use adapter seg_adapter[g] (-1 = none)."""
    X, W, A_stack, B_stack = _arr(X), _arr(W), _arr(A_stack), _arr(B_stack)
    scales = _arr(scales)
    off, ad = _arr(seg_offsets, np.int64), _arr(seg_adapter, np.int32)
    bias = None if bias is None else _arr(bias)
    M, K = X.shape
    N = W.shape[0]
    nad, R = A_stack.shape[0], A_stack.shape[1]
    Y = np.empty((M, N), np.float32)
    _check(_lib.lora_forward_multi(M, K, N, R, _ptr(X), _ptr(W), _ptr(bias), len(ad), _ptr(off), _ptr(ad),
                                   nad, _ptr(A_stack), _ptr(B_stack), _ptr(scales), _ptr(Y)))
    return Y
