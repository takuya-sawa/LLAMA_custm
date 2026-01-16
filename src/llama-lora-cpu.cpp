#include "llama-lora.h"
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <math.h>

// Simple, portable CPU implementations for LoRA primitives.
// These are intentionally naive (for clarity and portability).

extern "C" void llama_lora_forward_matmul(
    const float* input,
    const float* A,
    const float* B,
    const float* base_out,
    float* output,
    int M, int K, int R,
    float scale,
    cudaStream_t /*stream*/
) {
    // input: M x K (row-major)
    // A: R x K (row-major)
    // B: K x R (row-major)
    // Compute Z = input * A^T  -> Z: M x R
    // Then output = base_out + scale * Z * B^T

    // Allocate temporary Z
    float* Z = (float*)malloc((size_t)M * R * sizeof(float));
    if (!Z) {
        fprintf(stderr, "Error: failed to allocate Z in CPU forward_matmul\n");
        return;
    }

    // A^T: treat A (R x K) with opT -> K x R, we need input (M x K) * A^T (K x R)
    // So use cpu_gemm_row_major(input, A_transposed, Z) but compute explicitly
    // We'll compute: Z_{i,r} = sum_k input_{i,k} * A_{r,k}
    for (int i = 0; i < M; ++i) {
        for (int r = 0; r < R; ++r) {
            float acc = 0.0f;
            for (int k = 0; k < K; ++k) {
                acc += input[i * K + k] * A[r * K + k];
            }
            Z[i * R + r] = acc;
        }
    }

    // Copy base_out -> output
    memcpy(output, base_out, (size_t)M * K * sizeof(float));

    // Now output += scale * Z * B^T  where B^T is R x K (since B is K x R)
    // Compute temp T = Z * B^T  (M x R) * (R x K) = M x K
    float* T = (float*)malloc((size_t)M * K * sizeof(float));
    if (!T) { free(Z); fprintf(stderr, "Error: failed to allocate T in CPU forward_matmul\n"); return; }

    // T[i,k] = sum_r Z[i,r] * B[k,r]
    for (int i = 0; i < M; ++i) {
        for (int k = 0; k < K; ++k) {
            float acc = 0.0f;
            for (int r = 0; r < R; ++r) {
                acc += Z[i * R + r] * B[k * R + r];
            }
            T[i * K + k] = acc;
        }
    }

    // output += scale * T
    for (int i = 0; i < M * K; ++i) {
        output[i] += scale * T[i];
    }

    free(Z);
    free(T);
}

extern "C" void llama_lora_backward_matmul(
    const float* grad_output,
    const float* input,
    const float* A,
    const float* B,
    float* grad_A,
    float* grad_B,
    float* grad_input,
    int M, int K, int R,
    float scale,
    cudaStream_t /*stream*/
) {
    // Naive CPU backward mirroring the CUDA logic
    // Compute Z = input * A^T  (M x R)
    float* Z = (float*)malloc((size_t)M * R * sizeof(float));
    if (!Z) { fprintf(stderr, "Error: alloc Z in backward\n"); return; }
    for (int i = 0; i < M; ++i) for (int r = 0; r < R; ++r) {
        float acc = 0.0f;
        for (int k = 0; k < K; ++k) acc += input[i * K + k] * A[r * K + k];
        Z[i * R + r] = acc;
    }

    // grad_B += scale * Z^T * grad_output  => grad_B (K x R)
    // We'll compute: for k in [0,K), r in [0,R): grad_B[k,r] += scale * sum_i Z[i,r] * grad_output[i,k]
    for (int k = 0; k < K; ++k) for (int r = 0; r < R; ++r) {
        float acc = 0.0f;
        for (int i = 0; i < M; ++i) acc += Z[i * R + r] * grad_output[i * K + k];
        grad_B[k * R + r] += scale * acc;
    }

    // u = grad_output * B  (M x R)
    float* U = (float*)malloc((size_t)M * R * sizeof(float));
    if (!U) { free(Z); fprintf(stderr, "Error: alloc U\n"); return; }
    for (int i = 0; i < M; ++i) for (int r = 0; r < R; ++r) {
        float acc = 0.0f;
        for (int k = 0; k < K; ++k) acc += grad_output[i * K + k] * B[k * R + r];
        U[i * R + r] = acc;
    }

    // grad_A += scale * input^T * U  => grad_A (R x K) stored row-major as R x K
    for (int r = 0; r < R; ++r) for (int k = 0; k < K; ++k) {
        float acc = 0.0f;
        for (int i = 0; i < M; ++i) acc += input[i * K + k] * U[i * R + r];
        grad_A[r * K + k] += scale * acc;
    }

    // grad_input += scale * U * A  (M x R) * (R x K) = M x K
    if (grad_input != NULL) {
        for (int i = 0; i < M; ++i) for (int k = 0; k < K; ++k) {
            float acc = 0.0f;
            for (int r = 0; r < R; ++r) acc += U[i * R + r] * A[r * K + k];
            grad_input[i * K + k] += scale * acc;
        }
    }

    free(Z);
    free(U);
}

extern "C" void llama_lora_forward_head(
    const float* input_x,
    const float* A_head,
    const float* B_head,
    const float* base_logits,
    float* logits_out,
    int M, int K, int R, int V,
    float scale,
    cudaStream_t /*stream*/
) {
    // Z = X * A^T  (M x R)
    float* Z = (float*)malloc((size_t)M * R * sizeof(float));
    if (!Z) { fprintf(stderr, "Error: alloc Z head\n"); return; }
    for (int i = 0; i < M; ++i) for (int r = 0; r < R; ++r) {
        float acc = 0.0f;
        for (int k = 0; k < K; ++k) acc += input_x[i * K + k] * A_head[r * K + k];
        Z[i * R + r] = acc;
    }

    // copy base_logits
    memcpy(logits_out, base_logits, (size_t)M * V * sizeof(float));

    // logits_out += scale * Z * B^T  (M x R) * (R x V) = M x V (note B_head is V x R row-major)
    for (int i = 0; i < M; ++i) for (int v = 0; v < V; ++v) {
        float acc = 0.0f;
        for (int r = 0; r < R; ++r) acc += Z[i * R + r] * B_head[v * R + r];
        logits_out[i * V + v] += scale * acc;
    }

    free(Z);
}

extern "C" void llama_lora_backward_head(
    const float* grad_logits,
    const float* input_x,
    const float* A_head,
    const float* B_head,
    float* grad_A,
    float* grad_B,
    float* grad_input_hidden,
    int M, int K, int R, int V,
    float scale,
    cudaStream_t /*stream*/
) {
    // Z = X * A^T  (M x R)
    float* Z = (float*)malloc((size_t)M * R * sizeof(float));
    if (!Z) { fprintf(stderr, "Error: alloc Z bhead\n"); return; }
    for (int i = 0; i < M; ++i) for (int r = 0; r < R; ++r) {
        float acc = 0.0f;
        for (int k = 0; k < K; ++k) acc += input_x[i * K + k] * A_head[r * K + k];
        Z[i * R + r] = acc;
    }

    // grad_B += scale * grad_logits^T * Z  (V x R)
    for (int v = 0; v < V; ++v) for (int r = 0; r < R; ++r) {
        float acc = 0.0f;
        for (int i = 0; i < M; ++i) acc += grad_logits[i * V + v] * Z[i * R + r];
        grad_B[v * R + r] += scale * acc;
    }

    // grad_A += scale * X^T * U  where U = grad_logits * B  (M x R)
    float* U = (float*)malloc((size_t)M * R * sizeof(float));
    if (!U) { free(Z); fprintf(stderr, "Error: alloc U bhead\n"); return; }
    for (int i = 0; i < M; ++i) for (int r = 0; r < R; ++r) {
        float acc = 0.0f;
        for (int v = 0; v < V; ++v) acc += grad_logits[i * V + v] * B_head[v * R + r];
        U[i * R + r] = acc;
    }

    for (int r = 0; r < R; ++r) for (int k = 0; k < K; ++k) {
        float acc = 0.0f;
        for (int i = 0; i < M; ++i) acc += input_x[i * K + k] * U[i * R + r];
        grad_A[r * K + k] += scale * acc;
    }

    if (grad_input_hidden != NULL) {
        for (int i = 0; i < M; ++i) for (int k = 0; k < K; ++k) {
            float acc = 0.0f;
            for (int r = 0; r < R; ++r) acc += U[i * R + r] * A_head[r * K + k];
            grad_input_hidden[i * K + k] += scale * acc;
        }
    }

    free(Z);
    free(U);
}

extern "C" void llama_lora_forward_layer(
    const struct llama_lora_layer * lora,
    const float * base_q,
    const float * base_k,
    const float * base_v,
    const float * base_o,
    float * lora_q,
    float * lora_k,
    float * lora_v,
    float * lora_o,
    const float * input,
    int batch_size,
    int seq_len,
    cudaStream_t /*stream*/
) {
    if (!lora || !input || batch_size <= 0 || seq_len <= 0) {
        return;
    }

    const int M = batch_size * seq_len;
    const int K = lora->d_model;
    const int R = lora->rank;
    const float scale = (R > 0) ? (lora->alpha / (float) R) : 0.0f;

    llama_lora_forward_matmul(input, lora->A_q, lora->B_q, base_q, lora_q, M, K, R, scale, nullptr);
    llama_lora_forward_matmul(input, lora->A_k, lora->B_k, base_k, lora_k, M, K, R, scale, nullptr);
    llama_lora_forward_matmul(input, lora->A_v, lora->B_v, base_v, lora_v, M, K, R, scale, nullptr);
    llama_lora_forward_matmul(input, lora->A_o, lora->B_o, base_o, lora_o, M, K, R, scale, nullptr);
}

extern "C" void llama_lora_backward_layer(
    struct llama_lora_layer * lora,
    const float * grad_q,
    const float * grad_k,
    const float * grad_v,
    const float * grad_o,
    float * grad_input,
    const float * input,
    int batch_size,
    int seq_len,
    cudaStream_t /*stream*/
) {
    if (!lora || !input || batch_size <= 0 || seq_len <= 0) {
        return;
    }

    const int M = batch_size * seq_len;
    const int K = lora->d_model;
    const int R = lora->rank;
    const float scale = (R > 0) ? (lora->alpha / (float) R) : 0.0f;

    // Accumulate into grad_input if provided.
    llama_lora_backward_matmul(grad_q, input, lora->A_q, lora->B_q, lora->grad_A_q, lora->grad_B_q, grad_input, M, K, R, scale, nullptr);
    llama_lora_backward_matmul(grad_k, input, lora->A_k, lora->B_k, lora->grad_A_k, lora->grad_B_k, grad_input, M, K, R, scale, nullptr);
    llama_lora_backward_matmul(grad_v, input, lora->A_v, lora->B_v, lora->grad_A_v, lora->grad_B_v, grad_input, M, K, R, scale, nullptr);
    llama_lora_backward_matmul(grad_o, input, lora->A_o, lora->B_o, lora->grad_A_o, lora->grad_B_o, grad_input, M, K, R, scale, nullptr);
}

extern "C" void llama_lora_init_weights(struct llama_lora_model* model, unsigned long long seed) {
    // simple RNG init: fill A with normal-ish values and B with zeros
    // NOTE: srand() is global and not thread-safe, but is sufficient for this simple CPU fallback.
    srand((unsigned int) seed);
    for (int i = 0; i < model->n_layers; ++i) {
        struct llama_lora_layer* L = &model->lora_layers[i];
        int d_model = L->d_model;
        int rank = L->rank;
        size_t nA = (size_t)rank * d_model;
        size_t nB = (size_t)d_model * rank;
        for (size_t t = 0; t < nA; ++t) {
            // small random values
            ((float*)L->A_q)[t] = ((float)rand() / RAND_MAX - 0.5f) * 0.02f;
            ((float*)L->A_k)[t] = ((float)rand() / RAND_MAX - 0.5f) * 0.02f;
            ((float*)L->A_v)[t] = ((float)rand() / RAND_MAX - 0.5f) * 0.02f;
            ((float*)L->A_o)[t] = ((float)rand() / RAND_MAX - 0.5f) * 0.02f;
        }
        for (size_t t = 0; t < nB; ++t) {
            ((float*)L->B_q)[t] = 0.0f;
            ((float*)L->B_k)[t] = 0.0f;
            ((float*)L->B_v)[t] = 0.0f;
            ((float*)L->B_o)[t] = 0.0f;
        }
    }
    if (model->head_A && model->head_B) {
        int d_model = model->lora_layers[0].d_model;
        int rank = model->lora_layers[0].rank;
        int vocab_size = model->vocab_size;
        size_t nA_head = (size_t)rank * d_model;
        size_t nB_head = (size_t)vocab_size * rank;
        for (size_t t = 0; t < nA_head; ++t) ((float*)model->head_A)[t] = ((float)rand() / RAND_MAX - 0.5f) * 0.02f;
        for (size_t t = 0; t < nB_head; ++t) ((float*)model->head_B)[t] = 0.0f;
    }
}

extern "C" void llama_lora_zero_grads(struct llama_lora_model* model) {
    if (!model) return;
    for (int i = 0; i < model->n_layers; ++i) {
        struct llama_lora_layer* L = &model->lora_layers[i];
        size_t size_A = (size_t)L->rank * L->d_model;
        size_t size_B = (size_t)L->d_model * L->rank;
        memset(L->grad_A_q, 0, size_A * sizeof(float));
        memset(L->grad_B_q, 0, size_B * sizeof(float));
        memset(L->grad_A_k, 0, size_A * sizeof(float));
        memset(L->grad_B_k, 0, size_B * sizeof(float));
        memset(L->grad_A_v, 0, size_A * sizeof(float));
        memset(L->grad_B_v, 0, size_B * sizeof(float));
        memset(L->grad_A_o, 0, size_A * sizeof(float));
        memset(L->grad_B_o, 0, size_B * sizeof(float));
    }
    if (model->head_grad_A && model->head_grad_B) {
        int d_model = model->lora_layers[0].d_model;
        int rank = model->lora_layers[0].rank;
        size_t head_size_A = (size_t)rank * d_model;
        size_t head_size_B = (size_t)model->vocab_size * rank;
        memset(model->head_grad_A, 0, head_size_A * sizeof(float));
        memset(model->head_grad_B, 0, head_size_B * sizeof(float));
    }
}

extern "C" bool llama_lora_step_adamw(struct llama_lora_model* model, cudaStream_t /*stream*/) {
    // Simple CPU AdamW update (in-place loops)
    model->step += 1;
    float inv_bias1 = 1.0f / (1.0f - powf(model->beta1, (float)model->step));
    float inv_bias2 = 1.0f / (1.0f - powf(model->beta2, (float)model->step));
    const int threads = 1; (void)threads;

    for (int i = 0; i < model->n_layers; ++i) {
        struct llama_lora_layer* L = &model->lora_layers[i];
        int size_A = L->rank * L->d_model;
        int size_B = L->d_model * L->rank;
        // update A_q
        for (int idx = 0; idx < size_A; ++idx) {
            float g = L->grad_A_q[idx];
            float m_new = model->beta1 * L->m_A_q[idx] + (1.0f - model->beta1) * g;
            L->m_A_q[idx] = m_new;
            float v_new = model->beta2 * L->v_A_q[idx] + (1.0f - model->beta2) * g * g;
            L->v_A_q[idx] = v_new;
            float m_hat = m_new * inv_bias1;
            float v_hat = v_new * inv_bias2;
            float adaptive_lr = model->learning_rate / (sqrtf(v_hat) + model->eps);
            L->A_q[idx] = L->A_q[idx] - adaptive_lr * m_hat - model->learning_rate * model->weight_decay * L->A_q[idx];
        }
        // update B_q
        for (int idx = 0; idx < size_B; ++idx) {
            float g = L->grad_B_q[idx];
            float m_new = model->beta1 * L->m_B_q[idx] + (1.0f - model->beta1) * g;
            L->m_B_q[idx] = m_new;
            float v_new = model->beta2 * L->v_B_q[idx] + (1.0f - model->beta2) * g * g;
            L->v_B_q[idx] = v_new;
            float m_hat = m_new * inv_bias1;
            float v_hat = v_new * inv_bias2;
            float adaptive_lr = model->learning_rate / (sqrtf(v_hat) + model->eps);
            L->B_q[idx] = L->B_q[idx] - adaptive_lr * m_hat - model->learning_rate * model->weight_decay * L->B_q[idx];
        }
        // repeat for k, v, o
        for (int idx = 0; idx < size_A; ++idx) {
            float g = L->grad_A_k[idx];
            float m_new = model->beta1 * L->m_A_k[idx] + (1.0f - model->beta1) * g;
            L->m_A_k[idx] = m_new;
            float v_new = model->beta2 * L->v_A_k[idx] + (1.0f - model->beta2) * g * g;
            L->v_A_k[idx] = v_new;
            float m_hat = m_new * inv_bias1;
            float v_hat = v_new * inv_bias2;
            float adaptive_lr = model->learning_rate / (sqrtf(v_hat) + model->eps);
            L->A_k[idx] = L->A_k[idx] - adaptive_lr * m_hat - model->learning_rate * model->weight_decay * L->A_k[idx];
        }
        for (int idx = 0; idx < size_B; ++idx) {
            float g = L->grad_B_k[idx];
            float m_new = model->beta1 * L->m_B_k[idx] + (1.0f - model->beta1) * g;
            L->m_B_k[idx] = m_new;
            float v_new = model->beta2 * L->v_B_k[idx] + (1.0f - model->beta2) * g * g;
            L->v_B_k[idx] = v_new;
            float m_hat = m_new * inv_bias1;
            float v_hat = v_new * inv_bias2;
            float adaptive_lr = model->learning_rate / (sqrtf(v_hat) + model->eps);
            L->B_k[idx] = L->B_k[idx] - adaptive_lr * m_hat - model->learning_rate * model->weight_decay * L->B_k[idx];
        }
        for (int idx = 0; idx < size_A; ++idx) {
            float g = L->grad_A_v[idx];
            float m_new = model->beta1 * L->m_A_v[idx] + (1.0f - model->beta1) * g;
            L->m_A_v[idx] = m_new;
            float v_new = model->beta2 * L->v_A_v[idx] + (1.0f - model->beta2) * g * g;
            L->v_A_v[idx] = v_new;
            float m_hat = m_new * inv_bias1;
            float v_hat = v_new * inv_bias2;
            float adaptive_lr = model->learning_rate / (sqrtf(v_hat) + model->eps);
            L->A_v[idx] = L->A_v[idx] - adaptive_lr * m_hat - model->learning_rate * model->weight_decay * L->A_v[idx];
        }
        for (int idx = 0; idx < size_B; ++idx) {
            float g = L->grad_B_v[idx];
            float m_new = model->beta1 * L->m_B_v[idx] + (1.0f - model->beta1) * g;
            L->m_B_v[idx] = m_new;
            float v_new = model->beta2 * L->v_B_v[idx] + (1.0f - model->beta2) * g * g;
            L->v_B_v[idx] = v_new;
            float m_hat = m_new * inv_bias1;
            float v_hat = v_new * inv_bias2;
            float adaptive_lr = model->learning_rate / (sqrtf(v_hat) + model->eps);
            L->B_v[idx] = L->B_v[idx] - adaptive_lr * m_hat - model->learning_rate * model->weight_decay * L->B_v[idx];
        }
        for (int idx = 0; idx < size_A; ++idx) {
            float g = L->grad_A_o[idx];
            float m_new = model->beta1 * L->m_A_o[idx] + (1.0f - model->beta1) * g;
            L->m_A_o[idx] = m_new;
            float v_new = model->beta2 * L->v_A_o[idx] + (1.0f - model->beta2) * g * g;
            L->v_A_o[idx] = v_new;
            float m_hat = m_new * inv_bias1;
            float v_hat = v_new * inv_bias2;
            float adaptive_lr = model->learning_rate / (sqrtf(v_hat) + model->eps);
            L->A_o[idx] = L->A_o[idx] - adaptive_lr * m_hat - model->learning_rate * model->weight_decay * L->A_o[idx];
        }
        for (int idx = 0; idx < size_B; ++idx) {
            float g = L->grad_B_o[idx];
            float m_new = model->beta1 * L->m_B_o[idx] + (1.0f - model->beta1) * g;
            L->m_B_o[idx] = m_new;
            float v_new = model->beta2 * L->v_B_o[idx] + (1.0f - model->beta2) * g * g;
            L->v_B_o[idx] = v_new;
            float m_hat = m_new * inv_bias1;
            float v_hat = v_new * inv_bias2;
            float adaptive_lr = model->learning_rate / (sqrtf(v_hat) + model->eps);
            L->B_o[idx] = L->B_o[idx] - adaptive_lr * m_hat - model->learning_rate * model->weight_decay * L->B_o[idx];
        }
    }

    if (model->head_A && model->head_B) {
        int d_model = model->lora_layers[0].d_model;
        int rank = model->lora_layers[0].rank;
        int vocab_size = model->vocab_size;
        int head_size_A = rank * d_model;
        int head_size_B = vocab_size * rank;
        for (int idx = 0; idx < head_size_A; ++idx) {
            float g = model->head_grad_A[idx];
            float m_new = model->beta1 * model->head_m_A[idx] + (1.0f - model->beta1) * g;
            model->head_m_A[idx] = m_new;
            float v_new = model->beta2 * model->head_v_A[idx] + (1.0f - model->beta2) * g * g;
            model->head_v_A[idx] = v_new;
            float m_hat = m_new * inv_bias1;
            float v_hat = v_new * inv_bias2;
            float adaptive_lr = model->learning_rate / (sqrtf(v_hat) + model->eps);
            model->head_A[idx] = model->head_A[idx] - adaptive_lr * m_hat - model->learning_rate * model->weight_decay * model->head_A[idx];
        }
        for (int idx = 0; idx < head_size_B; ++idx) {
            float g = model->head_grad_B[idx];
            float m_new = model->beta1 * model->head_m_B[idx] + (1.0f - model->beta1) * g;
            model->head_m_B[idx] = m_new;
            float v_new = model->beta2 * model->head_v_B[idx] + (1.0f - model->beta2) * g * g;
            model->head_v_B[idx] = v_new;
            float m_hat = m_new * inv_bias1;
            float v_hat = v_new * inv_bias2;
            float adaptive_lr = model->learning_rate / (sqrtf(v_hat) + model->eps);
            model->head_B[idx] = model->head_B[idx] - adaptive_lr * m_hat - model->learning_rate * model->weight_decay * model->head_B[idx];
        }
    }

    llama_lora_zero_grads(model);
    return true;
}
