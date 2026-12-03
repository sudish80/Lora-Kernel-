// Correctness tests for lora_kernels.
//
// Every float result is compared with a double-precision reference using a
// forward-error bound: |got - ref| <= depth * u * sum(|terms|), where u is the
// float unit roundoff and depth the length of the longest summation chain.
// An indexing or formula bug produces errors of order sum(|terms|) itself,
// so it fails this bound by several orders of magnitude.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "gemm.h"
#include "lora_kernels.h"

namespace {

int g_fail = 0, g_checks = 0;
double g_worst = 0.0;  // worst err/bound ratio seen in a passing check

constexpr double U = 1.2e-7;  // float unit roundoff (2^-23 = 1.19e-7)

using vf = std::vector<float>;
using vd = std::vector<double>;

struct Rng {
    std::mt19937 g;
    explicit Rng(unsigned s) : g(s) {}
    vf vec(size_t n) {
        std::uniform_real_distribution<float> u(-1.f, 1.f);
        vf v(n);
        for (auto& x : v) x = u(g);
        return v;
    }
    int pick(int lo, int hi) { return std::uniform_int_distribution<int>(lo, hi)(g); }
};

vd to_d(const vf& v) { return vd(v.begin(), v.end()); }
vd absd(const vf& v) { vd r(v.size()); for (size_t i = 0; i < v.size(); ++i) r[i] = std::fabs(v[i]); return r; }

void expect(bool cond, const char* what) {
    ++g_checks;
    if (!cond) { ++g_fail; std::printf("FAIL %s\n", what); }
}

void check(const char* name, const float* got, const vd& ref, const vd& refabs, double depth) {
    ++g_checks;
    double worst = 0.0;
    size_t wi = 0;
    bool finite = true;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (!std::isfinite(got[i])) { finite = false; wi = i; break; }
        const double tol = depth * U * refabs[i] + 1e-30;
        const double r = std::fabs(got[i] - ref[i]) / tol;
        if (r > worst) { worst = r; wi = i; }
    }
    if (!finite || worst > 1.0) {
        ++g_fail;
        std::printf("FAIL %-34s idx %zu got %.9g ref %.9g |terms| %.3g err/bound %.3g\n", name, wi,
                    double(got[wi]), ref[wi], refabs[wi], worst);
    } else if (worst > g_worst) {
        g_worst = worst;
    }
}

// ---------------------------------------------------------------- references
struct Lin {  // one LoRA layer's tensors in double
    int64_t M, K, N, R;
    double s;
    vd X, W, bias, A, B;
};

// T = X A^T,  Y = X W^T + bias + s T B^T
void ref_forward(const Lin& L, vd& T, vd& Y) {
    T.assign(L.M * L.R, 0.0);
    Y.assign(L.M * L.N, 0.0);
    for (int64_t m = 0; m < L.M; ++m)
        for (int64_t r = 0; r < L.R; ++r) {
            double acc = 0;
            for (int64_t k = 0; k < L.K; ++k) acc += L.X[m * L.K + k] * L.A[r * L.K + k];
            T[m * L.R + r] = acc;
        }
    for (int64_t m = 0; m < L.M; ++m)
        for (int64_t n = 0; n < L.N; ++n) {
            double acc = L.bias.empty() ? 0.0 : L.bias[n];
            for (int64_t k = 0; k < L.K; ++k) acc += L.X[m * L.K + k] * L.W[n * L.K + k];
            double lo = 0;
            for (int64_t r = 0; r < L.R; ++r) lo += T[m * L.R + r] * L.B[n * L.R + r];
            Y[m * L.N + n] = acc + L.s * lo;
        }
}

struct Grads { vd dX, dA, dB, dbias, dT; };

void ref_backward(const Lin& L, const vd& T, const vd& G, Grads& g) {
    const int64_t M = L.M, K = L.K, N = L.N, R = L.R;
    g.dT.assign(M * R, 0); g.dB.assign(N * R, 0); g.dA.assign(R * K, 0);
    g.dX.assign(M * K, 0); g.dbias.assign(N, 0);
    for (int64_t m = 0; m < M; ++m)
        for (int64_t r = 0; r < R; ++r) {
            double a = 0;
            for (int64_t n = 0; n < N; ++n) a += G[m * N + n] * L.B[n * R + r];
            g.dT[m * R + r] = L.s * a;
        }
    for (int64_t n = 0; n < N; ++n)
        for (int64_t r = 0; r < R; ++r) {
            double a = 0;
            for (int64_t m = 0; m < M; ++m) a += G[m * N + n] * T[m * R + r];
            g.dB[n * R + r] = L.s * a;
        }
    for (int64_t r = 0; r < R; ++r)
        for (int64_t k = 0; k < K; ++k) {
            double a = 0;
            for (int64_t m = 0; m < M; ++m) a += g.dT[m * R + r] * L.X[m * K + k];
            g.dA[r * K + k] = a;
        }
    for (int64_t m = 0; m < M; ++m)
        for (int64_t k = 0; k < K; ++k) {
            double a = 0;
            for (int64_t n = 0; n < N; ++n) a += G[m * N + n] * L.W[n * K + k];
            for (int64_t r = 0; r < R; ++r) a += g.dT[m * R + r] * L.A[r * K + k];
            g.dX[m * K + k] = a;
        }
    for (int64_t n = 0; n < N; ++n) {
        double a = 0;
        for (int64_t m = 0; m < M; ++m) a += G[m * N + n];
        g.dbias[n] = a;
    }
}

Lin make_lin(int64_t M, int64_t K, int64_t N, int64_t R, double s, const vf& X, const vf& W,
             const vf& bias, const vf& A, const vf& B, bool absval) {
    Lin L{M, K, N, R, absval ? std::fabs(s) : s, {}, {}, {}, {}, {}};
    auto cv = [&](const vf& v) { return absval ? absd(v) : to_d(v); };
    L.X = cv(X); L.W = cv(W); L.bias = cv(bias); L.A = cv(A); L.B = cv(B);
    return L;
}

// ------------------------------------------------- 0. math check (double FD)
void test_gradient_formulas() {
    Rng rng(7);
    const int64_t M = 3, K = 5, N = 4, R = 2;
    auto d = [&](size_t n) { return to_d(rng.vec(n)); };
    Lin L{M, K, N, R, 0.7, d(M * K), d(N * K), d(N), d(R * K), d(N * R)};
    const vd G = d(M * N);
    auto loss = [&](const Lin& P) {
        vd T, Y;
        ref_forward(P, T, Y);
        double l = 0;
        for (size_t i = 0; i < Y.size(); ++i) l += Y[i] * G[i];
        return l;
    };
    vd T, Y;
    ref_forward(L, T, Y);
    Grads g;
    ref_backward(L, T, G, g);
    const double h = 1e-6;
    double worst = 0;
    auto fd = [&](vd& param, const vd& analytic) {
        for (size_t i = 0; i < param.size(); ++i) {
            const double keep = param[i];
            param[i] = keep + h; const double lp = loss(L);
            param[i] = keep - h; const double lm = loss(L);
            param[i] = keep;
            worst = std::max(worst, std::fabs((lp - lm) / (2 * h) - analytic[i]));
        }
    };
    fd(L.A, g.dA); fd(L.B, g.dB); fd(L.X, g.dX); fd(L.bias, g.dbias);
    expect(worst < 1e-7, "finite-difference check of gradient formulas");
    std::printf("  gradient formulas vs finite differences: max |diff| = %.2e\n", worst);
}

// ------------------------------------------------------------ 1. GEMM engine
struct Op { vf buf; lora::MatRef ref; };

Op make_op(Rng& rng, int64_t rows, int64_t cols, int pad, bool trans_storage) {
    // logical rows x cols; stored transposed when trans_storage
    const int64_t sr = trans_storage ? cols : rows, sc = trans_storage ? rows : cols;
    Op o;
    o.buf = rng.vec(static_cast<size_t>(sr * (sc + pad) + 1));
    o.ref = {o.buf.data(), sc + pad, trans_storage};
    return o;
}

double opA(const lora::MatRef& a, int64_t i, int64_t k) { return a.trans ? a.ptr[k * a.ld + i] : a.ptr[i * a.ld + k]; }
double opB(const lora::MatRef& b, int64_t k, int64_t j) { return b.trans ? b.ptr[j * b.ld + k] : b.ptr[k * b.ld + j]; }

void run_gemm_case(Rng& rng, int64_t M, int64_t N, int64_t K1, int64_t K2, bool ta1, bool tb1, bool ta2,
                   bool tb2, bool use_bias, bool accumulate, int pad) {
    const int nt = K2 > 0 ? 2 : 1;
    // B with trans: logical K x N stored as N x K (a weight-matrix layout)
    Op a1 = make_op(rng, M, K1, pad, ta1), b1 = make_op(rng, K1, N, pad, tb1);
    Op a2, b2;
    if (nt == 2) { a2 = make_op(rng, M, K2, pad, ta2); b2 = make_op(rng, K2, N, pad, tb2); }
    const float al1 = 1.0f, al2 = -0.375f;
    lora::GemmTerm t[2] = {{a1.ref, b1.ref, K1, al1}, {a2.ref, b2.ref, K2, al2}};
    const int64_t ldc = N + pad;
    vf C = rng.vec(static_cast<size_t>(M * ldc));
    const vf C0 = C;
    vf bias = use_bias ? rng.vec(N) : vf();
    lora::gemm(M, N, t, nt, C.data(), ldc, use_bias ? bias.data() : nullptr, accumulate);

    vd ref(M * N), refabs(M * N);
    vf got(M * N);
    bool pad_ok = true;
    for (int64_t i = 0; i < M; ++i) {
        for (int64_t j = 0; j < N; ++j) {
            double r = 0, ra = 0;
            if (accumulate) { r += C0[i * ldc + j]; ra += std::fabs(C0[i * ldc + j]); }
            if (use_bias) { r += bias[j]; ra += std::fabs(bias[j]); }
            for (int s = 0; s < nt; ++s)
                for (int64_t k = 0; k < t[s].k; ++k) {
                    const double p = opA(t[s].a, i, k) * opB(t[s].b, k, j);
                    r += t[s].alpha * p;
                    ra += std::fabs(t[s].alpha * p);
                }
            ref[i * N + j] = r;
            refabs[i * N + j] = ra;
            got[i * N + j] = C[i * ldc + j];
        }
        for (int64_t j = N; j < ldc; ++j) pad_ok = pad_ok && C[i * ldc + j] == C0[i * ldc + j];
    }
    char name[160];
    std::snprintf(name, sizeof name, "gemm M%lld N%lld K%lld+%lld t%d%d%d%d b%d acc%d",
                  (long long)M, (long long)N, (long long)K1, (long long)K2, ta1, tb1, ta2, tb2,
                  use_bias, accumulate);
    check(name, got.data(), ref, refabs, double(K1 + K2 + 4));
    expect(pad_ok, "gemm leaves C padding untouched");
}

void test_gemm() {
    Rng rng(1);
    const int Ms[] = {1, 2, 3, 4, 5, 7, 12, 13, 31, 33, 64, 97, 130};
    const int Ns[] = {1, 3, 16, 17, 32, 33, 100, 130};
    const int Ks[] = {1, 7, 64, 257, 300};
    int cases = 0;
    for (int c = 0; c < 260; ++c, ++cases) {
        const int64_t M = Ms[rng.pick(0, 12)], N = Ns[rng.pick(0, 7)], K1 = Ks[rng.pick(0, 4)];
        const int64_t K2 = rng.pick(0, 2) ? rng.pick(1, 40) : 0;
        run_gemm_case(rng, M, N, K1, K2, rng.pick(0, 1), rng.pick(0, 1), rng.pick(0, 1), rng.pick(0, 1),
                      rng.pick(0, 1), rng.pick(0, 1), rng.pick(0, 3));
    }
    // dot-product path (M <= 8, X W^T layout) with two terms and odd K
    for (int64_t M = 1; M <= 9; ++M, ++cases)
        run_gemm_case(rng, M, 77, 301, 9, false, true, false, true, true, M % 2, 1);
    // small-M path for B stored K x N (dX = dY W + dT A shape), full and partial column chunks
    for (int64_t M = 1; M <= 9; ++M, ++cases)
        run_gemm_case(rng, M, M * 37 + 5, 129, 16, false, false, false, false, M % 3 == 0, M % 2, 2);
    // k tail merged into the previous block (4096 + 16 -> 16 blocks of 257)
    run_gemm_case(rng, 13, 40, 4096, 16, false, true, false, true, true, false, 0); ++cases;
    // rows beyond one packed A block (MO = 4096) and columns beyond NC = 4096
    run_gemm_case(rng, 4200, 20, 10, 0, false, true, false, false, false, true, 0); ++cases;
    run_gemm_case(rng, 7, 4200, 9, 0, true, false, false, false, true, false, 0); ++cases;
    // K = 0: C = bias (+C)
    run_gemm_case(rng, 5, 9, 0, 0, false, true, false, false, true, true, 0); ++cases;
    std::printf("  gemm engine: %d randomised cases (shapes, transposes, 1-2 terms, bias, accumulate, strides)\n", cases);
}

// ------------------------------------------------------------- 2. LoRA layer
void test_forward_case(Rng& rng, int64_t M, int64_t K, int64_t N, int64_t R, float s, bool use_bias) {
    vf X = rng.vec(M * K), W = rng.vec(N * K), A = rng.vec(R * K), B = rng.vec(N * R);
    vf bias = use_bias ? rng.vec(N) : vf();
    vf Y(M * N, 1e30f), Yu(M * N, 1e30f), T(M * R);
    const float* bp = use_bias ? bias.data() : nullptr;
    expect(lora_forward(M, K, N, R, s, X.data(), W.data(), bp, A.data(), B.data(), Y.data(), T.data()) == LORA_OK, "lora_forward returns OK");
    expect(lora_forward_unfused(M, K, N, R, s, X.data(), W.data(), bp, A.data(), B.data(), Yu.data(), nullptr) == LORA_OK, "lora_forward_unfused returns OK");

    vd Tr, Yr, Ta, Ya;
    ref_forward(make_lin(M, K, N, R, s, X, W, bias, A, B, false), Tr, Yr);
    ref_forward(make_lin(M, K, N, R, s, X, W, bias, A, B, true), Ta, Ya);
    char name[128];
    std::snprintf(name, sizeof name, "forward M%lld K%lld N%lld R%lld", (long long)M, (long long)K, (long long)N, (long long)R);
    check(name, Y.data(), Yr, Ya, double(2 * K + R + 8));
    check("forward_unfused", Yu.data(), Yr, Ya, double(2 * K + R + 8));
    check("forward T = X A^T", T.data(), Tr, Ta, double(K + 4));
}

void test_forward() {
    Rng rng(2);
    const int64_t cases[][4] = {
        {1, 1, 1, 1},    {1, 64, 48, 8},     {2, 300, 77, 16},   {3, 100, 77, 5},  {4, 257, 130, 16},
        {5, 64, 33, 4},  {13, 300, 97, 16},  {64, 512, 256, 32}, {97, 333, 190, 7}, {130, 1024, 515, 64},
        {37, 4096, 40, 16}, {6, 50, 40, 0},  {1, 4096, 300, 16}, {200, 96, 1100, 1},
    };
    for (auto& c : cases) test_forward_case(rng, c[0], c[1], c[2], c[3], 2.0f, (c[0] + c[2]) % 2 == 0);
    test_forward_case(rng, 9, 70, 50, 8, -0.25f, true);
    std::printf("  forward (fused + unfused): %zu shapes incl. decode (M<=4), rank 0..64, K tail blocks\n",
                sizeof cases / sizeof cases[0] + 1);
}

void test_backward_case(Rng& rng, int64_t M, int64_t K, int64_t N, int64_t R, float s) {
    vf X = rng.vec(M * K), W = rng.vec(N * K), A = rng.vec(R * K), B = rng.vec(N * R), G = rng.vec(M * N);
    vf Y(M * N), T(M * R);
    lora_forward(M, K, N, R, s, X.data(), W.data(), nullptr, A.data(), B.data(), Y.data(), T.data());
    vf dX(M * K), dA(R * K), dB(N * R), db(N);
    expect(lora_backward(M, K, N, R, s, X.data(), W.data(), A.data(), B.data(), T.data(), G.data(),
                         dX.data(), dA.data(), dB.data(), db.data(), 0) == LORA_OK, "lora_backward returns OK");

    vd Tr, Yr, Ta, Ya;
    const Lin L = make_lin(M, K, N, R, s, X, W, vf(), A, B, false);
    const Lin La = make_lin(M, K, N, R, s, X, W, vf(), A, B, true);
    ref_forward(L, Tr, Yr);
    ref_forward(La, Ta, Ya);
    Grads g, ga;
    ref_backward(L, Tr, to_d(G), g);
    ref_backward(La, Ta, absd(G), ga);
    const double depth = double(M + N + K + R + 8);
    char name[128];
    std::snprintf(name, sizeof name, "backward dA M%lld K%lld N%lld R%lld", (long long)M, (long long)K, (long long)N, (long long)R);
    check(name, dA.data(), g.dA, ga.dA, depth);
    check("backward dB", dB.data(), g.dB, ga.dB, depth);
    check("backward dX", dX.data(), g.dX, ga.dX, depth);
    check("backward dbias", db.data(), g.dbias, ga.dbias, depth);

    // T = NULL recomputes T with the same kernel: bitwise-identical grads.
    vf dX2(M * K), dA2(R * K), dB2(N * R);
    lora_backward(M, K, N, R, s, X.data(), W.data(), A.data(), B.data(), nullptr, G.data(),
                  dX2.data(), dA2.data(), dB2.data(), nullptr, 0);
    expect(dX2 == dX && dA2 == dA && dB2 == dB, "backward with T=NULL matches saved-T run bit for bit");

    // Gradient accumulation: a second call with accumulate=1 doubles dA, dB, dbias.
    lora_backward(M, K, N, R, s, X.data(), W.data(), A.data(), B.data(), T.data(), G.data(),
                  nullptr, dA.data(), dB.data(), db.data(), 1);
    auto twice = [](vd v) { for (auto& x : v) x *= 2; return v; };
    check("backward accumulate dA", dA.data(), twice(g.dA), twice(ga.dA), depth + 2);
    check("backward accumulate dB", dB.data(), twice(g.dB), twice(ga.dB), depth + 2);
    check("backward accumulate dbias", db.data(), twice(g.dbias), twice(ga.dbias), depth + 2);
}

void test_backward() {
    Rng rng(3);
    const int64_t cases[][4] = {
        {1, 16, 8, 2}, {3, 100, 77, 5}, {4, 257, 130, 16}, {33, 64, 48, 8}, {64, 300, 97, 16}, {150, 200, 260, 32},
    };
    for (auto& c : cases) test_backward_case(rng, c[0], c[1], c[2], c[3], 1.5f);
    std::printf("  backward (dX, dA, dB, dbias, recompute, accumulate): %zu shapes\n", sizeof cases / sizeof cases[0]);
}

void test_merge() {
    Rng rng(4);
    const int64_t K = 300, N = 130, R = 16;
    const float s = 0.75f;
    vf W = rng.vec(N * K), A = rng.vec(R * K), B = rng.vec(N * R), X = rng.vec(5 * K);
    const vf W0 = W;
    expect(lora_merge(K, N, R, s, W.data(), A.data(), B.data()) == LORA_OK, "lora_merge returns OK");
    vd ref(N * K), refabs(N * K);
    for (int64_t n = 0; n < N; ++n)
        for (int64_t k = 0; k < K; ++k) {
            double a = 0, aa = 0;
            for (int64_t r = 0; r < R; ++r) { const double p = double(B[n * R + r]) * A[r * K + k]; a += p; aa += std::fabs(p); }
            ref[n * K + k] = W0[n * K + k] + s * a;
            refabs[n * K + k] = std::fabs(W0[n * K + k]) + std::fabs(s) * aa;
        }
    check("merge W + s B A", W.data(), ref, refabs, double(R + 4));
    // merged base layer == LoRA layer
    vf Ym(5 * N), Yl(5 * N);
    lora_forward(5, K, N, 0, 0.f, X.data(), W.data(), nullptr, nullptr, nullptr, Ym.data(), nullptr);
    lora_forward(5, K, N, R, s, X.data(), W0.data(), nullptr, A.data(), B.data(), Yl.data(), nullptr);
    double maxdiff = 0, maxy = 0;
    for (size_t i = 0; i < Ym.size(); ++i) { maxdiff = std::max(maxdiff, double(std::fabs(Ym[i] - Yl[i]))); maxy = std::max(maxy, double(std::fabs(Yl[i]))); }
    expect(maxdiff <= 1e-4 * (1 + maxy), "merged forward matches LoRA forward");
    expect(lora_unmerge(K, N, R, s, W.data(), A.data(), B.data()) == LORA_OK, "lora_unmerge returns OK");
    vd w0 = to_d(W0);
    check("unmerge restores W", W.data(), w0, refabs, double(2 * R + 8));
    std::printf("  merge / unmerge: merged-vs-LoRA forward max diff %.2e\n", maxdiff);
}

void test_multi_case(Rng& rng, int64_t M, int64_t K, int64_t N, int64_t R, const std::vector<int64_t>& off,
                     const std::vector<int32_t>& ad, int64_t nad) {
    vf X = rng.vec(M * K), W = rng.vec(N * K), bias = rng.vec(N);
    vf As = rng.vec(nad * R * K), Bs = rng.vec(nad * N * R);
    vf sc(nad);
    for (int64_t a = 0; a < nad; ++a) sc[a] = 0.5f + 0.75f * float(a);
    vf Y(M * N);
    const int rc = lora_forward_multi(M, K, N, R, X.data(), W.data(), bias.data(), int64_t(ad.size()), off.data(),
                                      ad.data(), nad, As.data(), Bs.data(), sc.data(), Y.data());
    expect(rc == LORA_OK, "lora_forward_multi returns OK");
    vd ref(M * N), refabs(M * N);
    for (size_t g = 0; g < ad.size(); ++g)
        for (int64_t m = off[g]; m < off[g + 1]; ++m)
            for (int64_t n = 0; n < N; ++n) {
                double y = bias[n], ya = std::fabs(bias[n]);
                for (int64_t k = 0; k < K; ++k) { const double p = double(X[m * K + k]) * W[n * K + k]; y += p; ya += std::fabs(p); }
                if (ad[g] >= 0) {
                    const float* Aa = As.data() + ad[g] * R * K;
                    const float* Ba = Bs.data() + ad[g] * N * R;
                    double lo = 0, loa = 0;
                    for (int64_t r = 0; r < R; ++r) {
                        double t = 0, ta = 0;
                        for (int64_t k = 0; k < K; ++k) { const double p = double(X[m * K + k]) * Aa[r * K + k]; t += p; ta += std::fabs(p); }
                        lo += t * Ba[n * R + r];
                        loa += ta * std::fabs(Ba[n * R + r]);
                    }
                    y += sc[ad[g]] * lo;
                    ya += sc[ad[g]] * loa;
                }
                ref[m * N + n] = y;
                refabs[m * N + n] = ya;
            }
    char name[96];
    std::snprintf(name, sizeof name, "multi-adapter M%lld segs%zu", (long long)M, ad.size());
    check(name, Y.data(), ref, refabs, double(2 * K + R + 8));
}

void test_multi() {
    Rng rng(5);
    // mixed: small (3, 1, 5 rows) and GEMM-sized (37, 19, 34 rows) segments, one base-only segment
    test_multi_case(rng, 100, 96, 70, 8, {0, 3, 40, 41, 60, 61, 66, 100}, {2, 0, -1, 1, 0, 1, 2}, 3);
    // decode batch: every row its own adapter, K with a tail
    test_multi_case(rng, 8, 300, 513, 16, {0, 1, 2, 3, 4, 5, 6, 7, 8}, {0, 1, 2, -1, 0, 1, 2, 0}, 3);
    // empty segments are allowed
    test_multi_case(rng, 20, 33, 17, 4, {0, 0, 20, 20}, {1, 0, 1}, 2);
    std::printf("  multi-adapter: GEMM segments, gathered small segments, base-only rows, empty segments\n");
}

void test_api_errors() {
    float x = 0;
    expect(lora_forward(-1, 1, 1, 1, 1.f, &x, &x, nullptr, &x, &x, &x, nullptr) == LORA_EINVAL, "negative M rejected");
    expect(lora_forward(1, 1, 1, 1, 1.f, &x, &x, nullptr, &x, &x, nullptr, nullptr) == LORA_EINVAL, "NULL Y rejected");
    expect(lora_forward(1, 1, 1, 1, 1.f, &x, &x, nullptr, nullptr, &x, &x, nullptr) == LORA_EINVAL, "NULL A rejected");
    expect(lora_forward(0, 8, 8, 4, 1.f, nullptr, &x, nullptr, &x, &x, nullptr, nullptr) == LORA_OK, "M = 0 is a no-op");
    const int64_t bad_off[] = {0, 3, 2};
    const int32_t ad[] = {0, 0};
    float buf[64] = {};
    expect(lora_forward_multi(2, 2, 2, 1, buf, buf, nullptr, 2, bad_off, ad, 1, buf, buf, buf, buf) == LORA_EINVAL,
           "decreasing segment offsets rejected");
    const int64_t off[] = {0, 1, 2};
    const int32_t bad_ad[] = {0, 5};
    expect(lora_forward_multi(2, 2, 2, 1, buf, buf, nullptr, 2, off, bad_ad, 1, buf, buf, buf, buf) == LORA_EINVAL,
           "out-of-range adapter id rejected");
    expect(lora_sgemm(0, 0, 2, 2, 2, 1.f, buf, 1, buf, 2, 0, buf, 2) == LORA_EINVAL, "lda < K rejected");
    std::printf("  API argument validation\n");
}

void test_sgemm_api() {
    Rng rng(6);
    for (int ta = 0; ta < 2; ++ta)
        for (int tb = 0; tb < 2; ++tb) {
            const int64_t M = 19, N = 45, K = 70;
            vf A = rng.vec(M * K), B = rng.vec(K * N), C(M * N);
            const int64_t lda = ta ? M : K, ldb = tb ? K : N;
            expect(lora_sgemm(ta, tb, M, N, K, 0.5f, A.data(), lda, B.data(), ldb, 0, C.data(), N) == LORA_OK, "lora_sgemm OK");
            vd ref(M * N), ra(M * N);
            for (int64_t i = 0; i < M; ++i)
                for (int64_t j = 0; j < N; ++j) {
                    double r = 0, a = 0;
                    for (int64_t k = 0; k < K; ++k) {
                        const double p = double(ta ? A[k * lda + i] : A[i * lda + k]) * (tb ? B[j * ldb + k] : B[k * ldb + j]);
                        r += p; a += std::fabs(p);
                    }
                    ref[i * N + j] = 0.5 * r; ra[i * N + j] = 0.5 * a;
                }
            check("lora_sgemm transposes", C.data(), ref, ra, double(K + 4));
        }
    std::printf("  lora_sgemm: all four transpose combinations\n");
}

// Results must not depend on the thread count (no races, fixed reduction order).
void test_determinism() {
    Rng rng(8);
    const int64_t M = 70, K = 600, N = 333, R = 16;
    vf X = rng.vec(M * K), W = rng.vec(N * K), A = rng.vec(R * K), B = rng.vec(N * R), G = rng.vec(M * N);
    const int saved = lora_get_num_threads();
    std::vector<vf> outs;
    for (int th : {1, 3, saved}) {
        lora_set_num_threads(th);
        vf Y(M * N), dX(M * K), dA(R * K), dB(N * R);
        lora_forward(M, K, N, R, 2.f, X.data(), W.data(), nullptr, A.data(), B.data(), Y.data(), nullptr);
        lora_backward(M, K, N, R, 2.f, X.data(), W.data(), A.data(), B.data(), nullptr, G.data(), dX.data(), dA.data(), dB.data(), nullptr, 0);
        vf all = Y;
        all.insert(all.end(), dX.begin(), dX.end());
        all.insert(all.end(), dA.begin(), dA.end());
        all.insert(all.end(), dB.begin(), dB.end());
        outs.push_back(all);
    }
    lora_set_num_threads(saved);
    expect(outs[0] == outs[1] && outs[0] == outs[2], "bitwise identical results for 1, 3 and all threads");
    std::printf("  determinism across thread counts (1, 3, %d)\n", saved);
}

}  // namespace

int main() {
    std::printf("lora_kernels tests  [isa=%s, micro-tile %dx%d, threads=%d]\n", lora_isa(), lora::kernel_mr(),
                lora::kernel_nr(), lora_get_num_threads());
    test_gradient_formulas();
    test_gemm();
    test_forward();
    test_backward();
    test_merge();
    test_multi();
    test_sgemm_api();
    test_api_errors();
    test_determinism();
    std::printf("%d checks, %d failed; worst passing error = %.3f of its bound\n", g_checks, g_fail, g_worst);
    std::printf(g_fail ? "FAILED\n" : "ALL TESTS PASSED\n");
    return g_fail ? 1 : 0;
}
