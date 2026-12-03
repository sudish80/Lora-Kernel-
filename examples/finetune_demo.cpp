// LoRA fine-tuning demo built only on lora_kernels.
//
// A frozen "pre-trained" layer W scores 1024-dim inputs over 512 classes.
// The new task is defined by a reference fine-tuned layer: W plus a hidden
// rank-4 change. We train only a rank-8 LoRA adapter (A, B) with Adam to match
// the reference outputs (distillation, mean squared error), using
// lora_forward / lora_backward, then merge it into W and check that the merged
// layer gives the same answers.
//
//   finetune_demo             evaluate, train, evaluate again ("after")
//   finetune_demo --steps 0   evaluate the untrained model only ("before")
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "lora_kernels.h"

namespace {

using vf = std::vector<float>;
constexpr int64_t K = 1024, N = 512, R = 8, RANK_SHIFT = 4;
constexpr int64_t NTRAIN = 8192, NTEST = 2048, BATCH = 256;
constexpr float ALPHA = 16.f, SCALE = ALPHA / R;

vf gaussian(std::mt19937& g, size_t n, float sd) {
    std::normal_distribution<float> d(0.f, sd);
    vf v(n);
    for (auto& x : v) x = d(g);
    return v;
}

int64_t argmax(const float* row, int64_t n) { return std::max_element(row, row + n) - row; }

// mean squared error against the reference outputs; writes dLoss/dY
double mse(const float* y, const float* target, int64_t m, float* dy) {
    double loss = 0;
    const double inv = 1.0 / double(m * N);
    for (int64_t i = 0; i < m * N; ++i) {
        const double d = double(y[i]) - target[i];
        loss += d * d;
        if (dy) dy[i] = float(2.0 * d * inv);
    }
    return loss * inv;
}

struct Eval { double loss, acc; };

Eval evaluate(const vf& X, const vf& Z, const std::vector<int32_t>& y, const vf& W, const vf& A, const vf& B,
              vf& logits) {
    const int64_t m = int64_t(y.size());
    lora_forward(m, K, N, R, SCALE, X.data(), W.data(), nullptr, A.data(), B.data(), logits.data(), nullptr);
    int64_t ok = 0;
    for (int64_t i = 0; i < m; ++i) ok += argmax(&logits[i * N], N) == y[i];
    return {mse(logits.data(), Z.data(), m, nullptr), double(ok) / m};
}

struct Adam {
    vf m, v;
    int t = 0;
    explicit Adam(size_t n) : m(n, 0.f), v(n, 0.f) {}
    void step(vf& p, const vf& g, float lr) {
        const float b1 = 0.9f, b2 = 0.999f;
        const float c1 = 1.f - std::pow(b1, float(t)), c2 = 1.f - std::pow(b2, float(t));
        for (size_t i = 0; i < p.size(); ++i) {
            m[i] = b1 * m[i] + (1 - b1) * g[i];
            v[i] = b2 * v[i] + (1 - b2) * g[i] * g[i];
            p[i] -= lr * (m[i] / c1) / (std::sqrt(v[i] / c2) + 1e-8f);
        }
    }
};

}  // namespace

int main(int argc, char** argv) {
    int steps = 300;
    for (int i = 1; i + 1 < argc; ++i)
        if (!std::strcmp(argv[i], "--steps")) steps = std::atoi(argv[i + 1]);

    std::mt19937 g(2026);
    // Frozen base layer and the hidden low-rank change that defines the new task.
    const vf W = gaussian(g, N * K, 1.f / std::sqrt(float(K)));
    const vf U = gaussian(g, N * RANK_SHIFT, 1.f), V = gaussian(g, RANK_SHIFT * K, 1.f / std::sqrt(float(K)));
    vf Wtask = W;
    for (int64_t n = 0; n < N; ++n)
        for (int64_t k = 0; k < K; ++k) {
            float d = 0;
            for (int64_t r = 0; r < RANK_SHIFT; ++r) d += U[n * RANK_SHIFT + r] * V[r * K + k];
            Wtask[n * K + k] += 0.9f * d;
        }
    // Reference outputs Z = X Wtask^T and their top-1 class labels.
    auto make_set = [&](int64_t m, vf& X, vf& Z, std::vector<int32_t>& y) {
        X = gaussian(g, m * K, 1.f);
        Z.assign(m * N, 0.f);
        lora_sgemm(0, 1, m, N, K, 1.f, X.data(), K, Wtask.data(), K, 0, Z.data(), N);
        y.resize(m);
        for (int64_t i = 0; i < m; ++i) y[i] = int32_t(argmax(&Z[i * N], N));
    };
    vf Xtr, Xte, Ztr, Zte;
    std::vector<int32_t> ytr, yte;
    make_set(NTRAIN, Xtr, Ztr, ytr);
    make_set(NTEST, Xte, Zte, yte);

    // LoRA init as in PEFT: A random, B zero -> the adapted model starts identical to the base model.
    vf A = gaussian(g, R * K, 1.f / std::sqrt(float(K))), B(N * R, 0.f);

    std::printf("LoRA fine-tuning demo  [lora_kernels, isa=%s, %d threads]\n", lora_isa(), lora_get_num_threads());
    std::printf("task    : %lld-dim inputs -> %lld class scores. Match a reference layer = frozen W + hidden rank-%lld change\n",
                (long long)K, (long long)N, (long long)RANK_SHIFT);
    std::printf("adapter : rank %lld, alpha %.0f (scale %.1f); trainable %lld params = %.2f%% of W's %lld\n",
                (long long)R, ALPHA, SCALE, (long long)(R * (K + N)), 100.0 * R * (K + N) / double(N * K),
                (long long)(N * K));
    std::printf("training: %lld train / %lld test samples, batch %lld, MSE loss, Adam lr 1e-2 (cosine), %d steps\n\n",
                (long long)NTRAIN, (long long)NTEST, (long long)BATCH, steps);

    vf logits(NTEST * N);
    const Eval before = evaluate(Xte, Zte, yte, W, A, B, logits);
    std::vector<int64_t> pred_before(8);
    for (int i = 0; i < 8; ++i) pred_before[i] = argmax(&logits[i * N], N);
    std::printf("BEFORE fine-tuning (base model)   top-1 accuracy %6.2f%%   test MSE %.3e\n", 100 * before.acc,
                before.loss);

    if (steps <= 0) {
        std::printf("\nfirst 8 test samples   true label | prediction\n");
        for (int i = 0; i < 8; ++i)
            std::printf("  sample %d            %10d | %10lld  %s\n", i, yte[i], (long long)pred_before[i],
                        pred_before[i] == yte[i] ? "correct" : "WRONG");
        return 0;
    }

    std::printf("\n  step    train MSE   test accuracy\n");
    vf Y(BATCH * N), T(BATCH * R), dY(BATCH * N), dA(R * K), dB(N * R), xb(BATCH * K), zb(BATCH * N);
    std::vector<int32_t> yb(BATCH);
    std::vector<int64_t> order(NTRAIN);
    for (int64_t i = 0; i < NTRAIN; ++i) order[i] = i;
    Adam optA(A.size()), optB(B.size());
    double kernel_ms = 0;
    const auto t_start = std::chrono::steady_clock::now();
    int64_t cursor = NTRAIN;
    for (int step = 1; step <= steps; ++step) {
        if (cursor + BATCH > NTRAIN) { std::shuffle(order.begin(), order.end(), g); cursor = 0; }
        for (int64_t i = 0; i < BATCH; ++i) {
            const int64_t src = order[cursor + i];
            std::copy(&Xtr[src * K], &Xtr[src * K] + K, &xb[i * K]);
            std::copy(&Ztr[src * N], &Ztr[src * N] + N, &zb[i * N]);
            yb[i] = ytr[src];
        }
        cursor += BATCH;
        const auto k0 = std::chrono::steady_clock::now();
        lora_forward(BATCH, K, N, R, SCALE, xb.data(), W.data(), nullptr, A.data(), B.data(), Y.data(), T.data());
        const auto k1 = std::chrono::steady_clock::now();
        const double loss = mse(Y.data(), zb.data(), BATCH, dY.data());
        const auto k2 = std::chrono::steady_clock::now();
        lora_backward(BATCH, K, N, R, SCALE, xb.data(), W.data(), A.data(), B.data(), T.data(), dY.data(), nullptr,
                      dA.data(), dB.data(), nullptr, 0);
        const auto k3 = std::chrono::steady_clock::now();
        kernel_ms += std::chrono::duration<double, std::milli>((k1 - k0) + (k3 - k2)).count();
        ++optA.t; ++optB.t;
        const float lr = 1e-2f * 0.5f * (1.f + std::cos(3.14159265f * float(step - 1) / float(steps)));
        optA.step(A, dA, lr);
        optB.step(B, dB, lr);
        if (step == 1 || step % 100 == 0) {
            const Eval e = evaluate(Xte, Zte, yte, W, A, B, logits);
            std::printf("  %4d   %10.3e   %10.2f%%\n", step, loss, 100 * e.acc);
        }
    }
    const double total_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count();

    const Eval after = evaluate(Xte, Zte, yte, W, A, B, logits);
    std::printf("\nAFTER fine-tuning (LoRA adapter)  top-1 accuracy %6.2f%%   test MSE %.3e\n", 100 * after.acc,
                after.loss);

    std::printf("\nfirst 8 test samples   true label | before         | after\n");
    for (int i = 0; i < 8; ++i) {
        const int64_t pa = argmax(&logits[i * N], N);
        std::printf("  sample %d            %10d | %5lld %-9s | %5lld %s\n", i, yte[i], (long long)pred_before[i],
                    pred_before[i] == yte[i] ? "correct" : "WRONG", (long long)pa, pa == yte[i] ? "correct" : "WRONG");
    }

    // Deploy: merge the adapter into W and run a plain layer (rank 0).
    vf Wm = W, ym(NTEST * N);
    lora_merge(K, N, R, SCALE, Wm.data(), A.data(), B.data());
    lora_forward(NTEST, K, N, 0, 0.f, Xte.data(), Wm.data(), nullptr, nullptr, nullptr, ym.data(), nullptr);
    double maxdiff = 0;
    int64_t same = 0;
    for (int64_t i = 0; i < NTEST; ++i) {
        same += argmax(&ym[i * N], N) == argmax(&logits[i * N], N);
        for (int64_t j = 0; j < N; ++j) maxdiff = std::max(maxdiff, double(std::fabs(ym[i * N + j] - logits[i * N + j])));
    }
    std::printf("\nmerged into W  : same prediction on %lld / %lld test samples, max |logit diff| %.2e\n",
                (long long)same, (long long)NTEST, maxdiff);
    std::printf("training time  : %.2f s total, of which lora_forward + lora_backward %.2f s (%.2f ms per step)\n",
                total_ms / 1e3, kernel_ms / 1e3, kernel_ms / steps);
    return 0;
}
