#include "llama-lora.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

// Deterministic helper to fill tensors with simple patterns.
static std::vector<float> make_linear(size_t count, float offset) {
    std::vector<float> data(count);
    for (size_t i = 0; i < count; ++i) {
        data[i] = offset + 0.01f * static_cast<float>(i);
    }
    return data;
}

static bool vectors_close(const std::vector<float> & a, const std::vector<float> & b,
                          float atol = 1e-6f, float rtol = 1e-5f) {
    if (a.size() != b.size()) {
        return false;
    }
    for (size_t i = 0; i < a.size(); ++i) {
        float diff = std::fabs(a[i] - b[i]);
        float thresh = atol + rtol * std::fabs(b[i]);
        if (diff > thresh) {
            std::fprintf(stderr, "Mismatch at index %zu: got=%f ref=%f diff=%f thresh=%f\n",
                         i, a[i], b[i], diff, thresh);
            return false;
        }
    }
    return true;
}

static void reference_forward_matmul(const std::vector<float> & input,
                                     const std::vector<float> & A,
                                     const std::vector<float> & B,
                                     const std::vector<float> & base_out,
                                     std::vector<float> & out,
                                     int M, int K, int R, float scale) {
    std::vector<float> Z(M * R, 0.0f);
    for (int i = 0; i < M; ++i) {
        for (int r = 0; r < R; ++r) {
            float acc = 0.0f;
            for (int k = 0; k < K; ++k) {
                acc += input[i * K + k] * A[r * K + k];
            }
            Z[i * R + r] = acc;
        }
    }

    std::vector<float> T(M * K, 0.0f);
    for (int i = 0; i < M; ++i) {
        for (int k = 0; k < K; ++k) {
            float acc = 0.0f;
            for (int r = 0; r < R; ++r) {
                acc += Z[i * R + r] * B[k * R + r];
            }
            T[i * K + k] = acc;
        }
    }

    out = base_out;
    for (int idx = 0; idx < M * K; ++idx) {
        out[idx] += scale * T[idx];
    }
}

static void reference_forward_head(const std::vector<float> & input,
                                   const std::vector<float> & A_head,
                                   const std::vector<float> & B_head,
                                   const std::vector<float> & base_logits,
                                   std::vector<float> & out,
                                   int M, int K, int R, int V, float scale) {
    std::vector<float> Z(M * R, 0.0f);
    for (int i = 0; i < M; ++i) {
        for (int r = 0; r < R; ++r) {
            float acc = 0.0f;
            for (int k = 0; k < K; ++k) {
                acc += input[i * K + k] * A_head[r * K + k];
            }
            Z[i * R + r] = acc;
        }
    }

    out = base_logits;
    for (int i = 0; i < M; ++i) {
        for (int v = 0; v < V; ++v) {
            float acc = 0.0f;
            for (int r = 0; r < R; ++r) {
                acc += Z[i * R + r] * B_head[v * R + r];
            }
            out[i * V + v] += scale * acc;
        }
    }
}

static bool test_forward_matmul_case() {
    const int M = 2;
    const int K = 4;
    const int R = 3;
    const float scale = 0.7f;

    const std::vector<float> input = make_linear(M * K, 0.1f);
    const std::vector<float> A = make_linear(R * K, 1.0f);
    const std::vector<float> B = make_linear(K * R, -0.3f);
    const std::vector<float> base_out = make_linear(M * K, 2.0f);

    std::vector<float> expected(M * K, 0.0f);
    reference_forward_matmul(input, A, B, base_out, expected, M, K, R, scale);

    std::vector<float> output(M * K, -42.0f);
    llama_lora_forward_matmul(input.data(), A.data(), B.data(), base_out.data(), output.data(),
                              M, K, R, scale, nullptr);

    if (!vectors_close(output, expected)) {
        std::fprintf(stderr, "test_forward_matmul_case failed\n");
        return false;
    }
    return true;
}

static bool test_forward_head_case() {
    const int M = 2;
    const int K = 4;
    const int R = 3;
    const int V = 5;
    const float scale = 0.5f;

    const std::vector<float> input = make_linear(M * K, -0.5f);
    const std::vector<float> A_head = make_linear(R * K, 0.25f);
    const std::vector<float> B_head = make_linear(V * R, -1.0f);
    const std::vector<float> base_logits = make_linear(M * V, 0.75f);

    std::vector<float> expected(M * V, 0.0f);
    reference_forward_head(input, A_head, B_head, base_logits, expected, M, K, R, V, scale);

    std::vector<float> logits(M * V, 123.0f);
    llama_lora_forward_head(input.data(), A_head.data(), B_head.data(), base_logits.data(),
                            logits.data(), M, K, R, V, scale, nullptr);

    if (!vectors_close(logits, expected)) {
        std::fprintf(stderr, "test_forward_head_case failed\n");
        return false;
    }
    return true;
}

static bool test_forward_layer_case() {
    const int batch = 1;
    const int seq = 2;
    const int M = batch * seq;
    const int K = 4;
    const int R = 3;
    const float alpha = 1.4f;
    const float scale = alpha / (float) R;

    const std::vector<float> input = make_linear(M * K, 0.05f);
    const std::vector<float> base_q = make_linear(M * K, 0.10f);
    const std::vector<float> base_k = make_linear(M * K, 0.20f);
    const std::vector<float> base_v = make_linear(M * K, 0.30f);
    const std::vector<float> base_o = make_linear(M * K, 0.40f);

    // Same A/B for all projections to keep the test small.
    std::vector<float> A = make_linear(R * K, -0.2f);
    std::vector<float> B = make_linear(K * R, 0.6f);

    std::vector<float> exp_q(M * K), exp_k(M * K), exp_v(M * K), exp_o(M * K);
    reference_forward_matmul(input, A, B, base_q, exp_q, M, K, R, scale);
    reference_forward_matmul(input, A, B, base_k, exp_k, M, K, R, scale);
    reference_forward_matmul(input, A, B, base_v, exp_v, M, K, R, scale);
    reference_forward_matmul(input, A, B, base_o, exp_o, M, K, R, scale);

    llama_lora_layer layer = {};
    layer.A_q = A.data(); layer.B_q = B.data();
    layer.A_k = A.data(); layer.B_k = B.data();
    layer.A_v = A.data(); layer.B_v = B.data();
    layer.A_o = A.data(); layer.B_o = B.data();
    layer.d_model = K;
    layer.rank = R;
    layer.alpha = alpha;

    std::vector<float> out_q(M * K, -1.0f);
    std::vector<float> out_k(M * K, -1.0f);
    std::vector<float> out_v(M * K, -1.0f);
    std::vector<float> out_o(M * K, -1.0f);

    llama_lora_forward_layer(
        &layer,
        base_q.data(), base_k.data(), base_v.data(), base_o.data(),
        out_q.data(), out_k.data(), out_v.data(), out_o.data(),
        input.data(),
        batch, seq,
        nullptr
    );

    if (!vectors_close(out_q, exp_q) || !vectors_close(out_k, exp_k) ||
        !vectors_close(out_v, exp_v) || !vectors_close(out_o, exp_o)) {
        std::fprintf(stderr, "test_forward_layer_case failed\n");
        return false;
    }
    return true;
}

int main() {
    bool ok = true;
    ok &= test_forward_matmul_case();
    ok &= test_forward_head_case();
    ok &= test_forward_layer_case();
    std::printf("test-lora-cpu: %s\n", ok ? "PASSED" : "FAILED");
    return ok ? 0 : 1;
}
