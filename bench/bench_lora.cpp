// Benchmarks: fused LoRA forward vs the unfused 3-kernel version vs a merged
// base layer (the lower bound), plus backward and multi-adapter serving.
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <random>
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

// Runs the methods round-robin (so clock and noisy-neighbour drift on a
// shared machine hits all of them equally) and returns each one's median.
struct Timing {
    std::vector<double> ms;     // median time per method
    std::vector<double> ratio;  // median over rounds of t[i] / t[0] (paired, drift-free)
};

Timing median_ms(const std::vector<std::function<void()>>& fs, int reps) {
    for (auto& f : fs) { f(); f(); }  // warm-up: scratch allocation, page faults, caches
    std::vector<std::vector<double>> t(fs.size());
    for (int r = 0; r < reps; ++r)
        for (size_t q = 0; q < fs.size(); ++q) {
            const size_t i = (q + static_cast<size_t>(r)) % fs.size();  // rotate who goes first
            const auto t0 = std::chrono::steady_clock::now();
            fs[i]();
            t[i].push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        }
    auto median = [](std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; };
    Timing out;
    for (size_t i = 0; i < fs.size(); ++i) {
        std::vector<double> r;
        for (int k = 0; k < reps; ++k) r.push_back(t[i][k] / t[0][k]);
        out.ms.push_back(median(t[i]));
        out.ratio.push_back(median(r));
    }
    return out;
}

int reps_for(double flops) { return flops > 5e9 ? 9 : flops > 5e8 ? 21 : 61; }

void bench_layer(int64_t M, int64_t K, int64_t N, int64_t R) {
    const float s = 2.0f;
    vf X = rnd(M * K, 1), W = rnd(N * K, 2), A = rnd(R * K, 3), B = rnd(N * R, 4), bias = rnd(N, 5);
    // The merged layer's cost does not depend on the weight values, so it is
    // timed on W itself: every method then sees the same cache state.
    vf Y(M * N), T(M * R), G = rnd(M * N, 6), dX(M * K), dA(R * K), dB(N * R), db(N);

    const double fl_base = 2.0 * M * K * N, fl_lora = 2.0 * M * R * (K + N);
    const int reps = reps_for(fl_base);
    const auto t = median_ms({
        [&] { lora_forward(M, K, N, 0, 0.f, X.data(), W.data(), bias.data(), nullptr, nullptr, Y.data(), nullptr); },
        [&] { lora_forward(M, K, N, R, s, X.data(), W.data(), bias.data(), A.data(), B.data(), Y.data(), T.data()); },
        [&] { lora_forward_unfused(M, K, N, R, s, X.data(), W.data(), bias.data(), A.data(), B.data(), Y.data(), T.data()); },
        [&] { lora_backward(M, K, N, R, s, X.data(), W.data(), A.data(), B.data(), T.data(), G.data(), dX.data(),
                            dA.data(), dB.data(), db.data(), 0); },
    }, reps);
    const double t_merged = t.ms[0], t_fused = t.ms[1], t_unfused = t.ms[2], t_bwd = t.ms[3];
    const double fl_bwd = 2.0 * M * N * R * 2 + 2.0 * M * R * K * 2 + 2.0 * M * N * K;
    std::printf("%5lld %5lld %5lld %3lld | %8.3f %8.3f %8.3f | %+6.1f%% %+6.1f%% | %7.1f | %8.3f %7.1f\n",
                (long long)M, (long long)K, (long long)N, (long long)R, t_merged, t_fused, t_unfused,
                100.0 * (t.ratio[1] - 1), 100.0 * (t.ratio[2] - 1),
                (fl_base + fl_lora) / (t_fused * 1e6), t_bwd, fl_bwd / (t_bwd * 1e6));
}

void bench_multi(int64_t M, int64_t K, int64_t N, int64_t R, int64_t nad, int64_t rows_per_seg) {
    vf X = rnd(M * K, 1), W = rnd(N * K, 2), As = rnd(nad * R * K, 3), Bs = rnd(nad * N * R, 4);
    vf sc(nad, 2.0f), Y(M * N);
    std::vector<int64_t> off;
    std::vector<int32_t> ad;
    for (int64_t m = 0, g = 0; m < M; m += rows_per_seg, ++g) {
        off.push_back(m);
        ad.push_back(static_cast<int32_t>(g % nad));
    }
    off.push_back(M);
    const int reps = reps_for(2.0 * M * K * N);
    const auto t = median_ms({
        [&] { lora_forward(M, K, N, 0, 0.f, X.data(), W.data(), nullptr, nullptr, nullptr, Y.data(), nullptr); },
        [&] { lora_forward_multi(M, K, N, R, X.data(), W.data(), nullptr, int64_t(ad.size()), off.data(), ad.data(),
                                 nad, As.data(), Bs.data(), sc.data(), Y.data()); },
    }, reps);
    const double t_base = t.ms[0], t_multi = t.ms[1];
    std::printf("%5lld %5lld %5lld %3lld %4lld %6lld | %8.3f %8.3f | %+6.1f%%\n", (long long)M, (long long)K,
                (long long)N, (long long)R, (long long)nad, (long long)rows_per_seg, t_base, t_multi,
                100.0 * (t.ratio[1] - 1));
}

}  // namespace

int main() {
    std::printf("lora_kernels benchmark  [isa=%s, threads=%d]  times are medians in ms\n\n", lora_isa(),
                lora_get_num_threads());
    std::printf("Single adapter. merged = plain layer, i.e. LoRA merged into W (the floor for any LoRA forward).\n");
    std::printf("Overheads are medians of per-round paired ratios against merged.\n");
    std::printf("    M     K     N   R |   merged    fused  unfused | fused  unfused | fwd GF/s |      bwd  bwd GF/s\n");
    std::printf("                      |                           |  vs merged     |          |\n");
    const int64_t layers[][4] = {
        {1, 4096, 4096, 16},   {4, 4096, 4096, 16},   {16, 4096, 4096, 16}, {64, 4096, 4096, 16},
        {256, 4096, 4096, 16}, {512, 4096, 4096, 16}, {512, 4096, 4096, 64}, {512, 4096, 11008, 16},
        {2048, 4096, 4096, 16},
    };
    for (auto& l : layers) bench_layer(l[0], l[1], l[2], l[3]);

    std::printf("\nMulti-adapter serving (S-LoRA / Punica style): one batch, segments cycling through adapters.\n");
    std::printf("    M     K     N   R  ads  rows/seg |  base only   multi | overhead\n");
    bench_multi(32, 4096, 4096, 16, 8, 1);     // decode: 32 requests, 8 different adapters
    bench_multi(256, 4096, 4096, 16, 8, 1);
    bench_multi(512, 4096, 4096, 16, 4, 128);  // prefill: 4 requests x 128 tokens
    return 0;
}
