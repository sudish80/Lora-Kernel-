// Before / after: a textbook C++ LoRA layer versus lora_kernels.
//
//   before_after naive      [--csv FILE]   textbook loops: one thread, formula order
//   before_after optimized  [--csv FILE]   lora_kernels: packed SIMD GEMM + OpenMP
//
// Both modes run the same workloads on the same seeded data and print a
// checksum of every result, so the two outputs can be compared line by line.
// Both are compiled with the same compiler and flags (-O2 + library build flags).
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <vector>

#include "lora_kernels.h"

namespace {

using vf = std::vector<float>;

vf rnd(size_t n, unsigned seed) {
    std::mt19937 g(seed);
    std::uniform_real_distribution<float> u(-0.05f, 0.05f);
    vf v(n);
    for (auto& x : v) x = u(g);
    return v;
}

double checksum(const vf& v) {
    double s = 0;
    for (float x : v) s += x;
    return s;
}

// ---------------------------------------------------------------- "before"
// The direct translation of the formulas: summation index innermost.

void naive_forward(int64_t M, int64_t K, int64_t N, int64_t R, float s, const float* X, const float* W,
                   const float* bias, const float* A, const float* B, float* Y) {
    std::vector<float> T(M * R);
    for (int64_t m = 0; m < M; ++m)
        for (int64_t r = 0; r < R; ++r) {
            float acc = 0;
            for (int64_t k = 0; k < K; ++k) acc += X[m * K + k] * A[r * K + k];
            T[m * R + r] = acc;
        }
    for (int64_t m = 0; m < M; ++m)
        for (int64_t n = 0; n < N; ++n) {
            float acc = bias[n];
            for (int64_t k = 0; k < K; ++k) acc += X[m * K + k] * W[n * K + k];
            float lo = 0;
            for (int64_t r = 0; r < R; ++r) lo += T[m * R + r] * B[n * R + r];
            Y[m * N + n] = acc + s * lo;
        }
}

void naive_backward(int64_t M, int64_t K, int64_t N, int64_t R, float s, const float* X, const float* W,
                    const float* A, const float* B, const float* T, const float* G, float* dX, float* dA,
                    float* dB) {
    std::vector<float> dT(M * R);
    for (int64_t m = 0; m < M; ++m)
        for (int64_t r = 0; r < R; ++r) {
            float a = 0;
            for (int64_t n = 0; n < N; ++n) a += G[m * N + n] * B[n * R + r];
            dT[m * R + r] = s * a;
        }
    for (int64_t n = 0; n < N; ++n)
        for (int64_t r = 0; r < R; ++r) {
            float a = 0;
            for (int64_t m = 0; m < M; ++m) a += G[m * N + n] * T[m * R + r];
            dB[n * R + r] = s * a;
        }
    for (int64_t r = 0; r < R; ++r)
        for (int64_t k = 0; k < K; ++k) {
            float a = 0;
            for (int64_t m = 0; m < M; ++m) a += dT[m * R + r] * X[m * K + k];
            dA[r * K + k] = a;
        }
    for (int64_t m = 0; m < M; ++m)
        for (int64_t k = 0; k < K; ++k) {
            float a = 0;
            for (int64_t n = 0; n < N; ++n) a += G[m * N + n] * W[n * K + k];
            for (int64_t r = 0; r < R; ++r) a += dT[m * R + r] * A[r * K + k];
            dX[m * K + k] = a;
        }
}

void naive_merge(int64_t K, int64_t N, int64_t R, float s, float* W, const float* A, const float* B) {
    for (int64_t n = 0; n < N; ++n)
        for (int64_t k = 0; k < K; ++k) {
            float a = 0;
            for (int64_t r = 0; r < R; ++r) a += B[n * R + r] * A[r * K + k];
            W[n * K + k] += s * a;
        }
}

// ---------------------------------------------------------------- harness
struct Result {
    std::string name;
    int64_t M, K, N, R;
    double ms, gflop, sum;
};

double time_ms(const std::function<void()>& f, int reps) {
    std::vector<double> t;
    for (int i = 0; i < reps; ++i) {
        const auto t0 = std::chrono::steady_clock::now();
        f();
        t.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    }
    std::sort(t.begin(), t.end());
    return t[t.size() / 2];
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2 || (std::strcmp(argv[1], "naive") && std::strcmp(argv[1], "optimized"))) {
        std::fprintf(stderr, "usage: %s naive|optimized [--csv FILE]\n", argv[0]);
        return 2;
    }
    const bool naive = std::strcmp(argv[1], "naive") == 0;
    const char* csv = (argc >= 4 && std::strcmp(argv[2], "--csv") == 0) ? argv[3] : nullptr;
    const int reps = naive ? 1 : 7;
    const float s = 2.0f;

    if (naive)
        std::printf("BEFORE  textbook C++ LoRA layer: plain loops, 1 thread, no SIMD blocking\n");
    else
        std::printf("AFTER   lora_kernels [isa=%s, %d threads]: packed SIMD GEMM, fused LoRA path\n", lora_isa(),
                    lora_get_num_threads());
    std::printf("        timing: %s\n\n", naive ? "single run" : "median of 7 runs after warm-up");
    std::printf("%-22s %5s %5s %5s %3s | %10s %9s | %16s\n", "workload", "M", "K", "N", "R", "time (ms)", "GFLOP/s",
                "checksum");
    std::printf("%s\n", std::string(88, '-').c_str());

    std::vector<Result> res;
    auto report = [&](const Result& r) {
        std::printf("%-22s %5lld %5lld %5lld %3lld | %10.2f %9.2f | %16.6e\n", r.name.c_str(), (long long)r.M,
                    (long long)r.K, (long long)r.N, (long long)r.R, r.ms, r.gflop / (r.ms * 1e6), r.sum);
        std::fflush(stdout);
        res.push_back(r);
    };

    const int64_t fwd[][4] = {{1, 4096, 4096, 16}, {64, 2048, 2048, 16}, {256, 2048, 2048, 16}};
    const char* fwd_name[] = {"forward (decode, 1 tok)", "forward (batch 64)", "forward (batch 256)"};
    for (int i = 0; i < 3; ++i) {
        const int64_t M = fwd[i][0], K = fwd[i][1], N = fwd[i][2], R = fwd[i][3];
        vf X = rnd(M * K, 1), W = rnd(N * K, 2), A = rnd(R * K, 3), B = rnd(N * R, 4), b = rnd(N, 5), Y(M * N);
        std::function<void()> f;
        if (naive)
            f = [&] { naive_forward(M, K, N, R, s, X.data(), W.data(), b.data(), A.data(), B.data(), Y.data()); };
        else
            f = [&] { lora_forward(M, K, N, R, s, X.data(), W.data(), b.data(), A.data(), B.data(), Y.data(), nullptr); };
        if (!naive) { f(); f(); }
        const double ms = time_ms(f, reps);
        report({fwd_name[i], M, K, N, R, ms, 2.0 * M * K * N + 2.0 * M * R * (K + N), checksum(Y)});
    }
    {
        const int64_t M = 256, K = 2048, N = 2048, R = 16;
        vf X = rnd(M * K, 1), W = rnd(N * K, 2), A = rnd(R * K, 3), B = rnd(N * R, 4), G = rnd(M * N, 6);
        vf T(M * R), Y(M * N), dX(M * K), dA(R * K), dB(N * R);
        lora_forward(M, K, N, R, s, X.data(), W.data(), nullptr, A.data(), B.data(), Y.data(), T.data());
        std::function<void()> f;
        if (naive)
            f = [&] { naive_backward(M, K, N, R, s, X.data(), W.data(), A.data(), B.data(), T.data(), G.data(),
                                     dX.data(), dA.data(), dB.data()); };
        else
            f = [&] { lora_backward(M, K, N, R, s, X.data(), W.data(), A.data(), B.data(), T.data(), G.data(),
                                    dX.data(), dA.data(), dB.data(), nullptr, 0); };
        if (!naive) { f(); f(); }
        const double ms = time_ms(f, reps);
        report({"backward (batch 256)", M, K, N, R, ms, 2.0 * M * N * K + 8.0 * M * R * (K + N) / 2,
                checksum(dX) + checksum(dA) + checksum(dB)});
    }
    {
        const int64_t K = 4096, N = 4096, R = 16;
        vf W = rnd(N * K, 2), A = rnd(R * K, 3), B = rnd(N * R, 4);
        const vf W0 = W;
        std::function<void()> f;
        if (naive)
            f = [&] { naive_merge(K, N, R, s, W.data(), A.data(), B.data()); };
        else
            f = [&] { lora_merge(K, N, R, s, W.data(), A.data(), B.data()); };
        std::vector<double> t;  // reset W before each run, time only the merge
        for (int i = 0; i < reps; ++i) {
            W = W0;
            const auto t0 = std::chrono::steady_clock::now();
            f();
            t.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        }
        std::sort(t.begin(), t.end());
        report({"merge adapter into W", 0, K, N, R, t[t.size() / 2], 2.0 * N * K * R, checksum(W)});
    }

    if (csv) {
        if (FILE* fp = std::fopen(csv, "w")) {
            std::fprintf(fp, "workload,M,K,N,R,ms,gflops,checksum\n");
            for (auto& r : res)
                std::fprintf(fp, "\"%s\",%lld,%lld,%lld,%lld,%.4f,%.4f,%.9e\n", r.name.c_str(), (long long)r.M,
                             (long long)r.K, (long long)r.N, (long long)r.R, r.ms, r.gflop / (r.ms * 1e6), r.sum);
            std::fclose(fp);
        }
    }
    return 0;
}
