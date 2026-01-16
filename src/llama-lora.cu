#include "llama-lora.h"
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <curand.h>
#include <stdio.h>

// CUDA helpers
#define CUDA_CHECK(err) \
    do { \
        cudaError_t cuda_err = (err); \
        if (cuda_err != cudaSuccess) { \
            fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(cuda_err)); \
            exit(EXIT_FAILURE); \
        } \
    } while(0)

#define CUBLAS_CHECK(err) \
    do { \
        cublasStatus_t cublas_err = (err); \
        if (cublas_err != CUBLAS_STATUS_SUCCESS) { \
            fprintf(stderr, "cuBLAS error at %s:%d: %d\n", __FILE__, __LINE__, cublas_err); \
            exit(EXIT_FAILURE); \
        } \
    } while(0)

// cuBLAS/curand handles
static cublasHandle_t g_cublas_handle = NULL;
static curandGenerator_t g_curand_gen = NULL;

extern "C" void llama_lora_cublas_init() {
    if (g_cublas_handle == NULL) {
        CUBLAS_CHECK(cublasCreate(&g_cublas_handle));
        printf("cuBLAS handle initialized\n");
    }
    if (g_curand_gen == NULL) {
        if (curandCreateGenerator(&g_curand_gen, CURAND_RNG_PSEUDO_DEFAULT) != CURAND_STATUS_SUCCESS) {
            fprintf(stderr, "curandCreateGenerator failed\n");
            exit(EXIT_FAILURE);
        }
        curandSetPseudoRandomGeneratorSeed(g_curand_gen, 1234567ULL);
        printf("cuRAND generator initialized\n");
    }
}

extern "C" void llama_lora_cublas_free() {
    if (g_cublas_handle != NULL) {
        CUBLAS_CHECK(cublasDestroy(g_cublas_handle));
        g_cublas_handle = NULL;
        printf("cuBLAS handle destroyed\n");
    }
    if (g_curand_gen != NULL) {
        curandDestroyGenerator(g_curand_gen);
        g_curand_gen = NULL;
        printf("cuRAND generator destroyed\n");
    }
}

// LoRA forward/backward/head/etc. implementations

extern "C" void llama_lora_forward_matmul(
    const float* input,        // (M, K): M = batch*seq, K = d_model
    const float* A,            // (R, K): R = rank, K = d_model
    const float* B,            // (K, R): K = d_model, R = rank
    const float* base_out,     // (M, K): 基本出力
    float* output,             // (M, K): 出力
    int M,                     // batch * seq
    int K,                     // d_model
    int R,                     // rank
    float scale,               // alpha / rank
    cudaStream_t stream
) {
    if (g_cublas_handle == NULL) {
        fprintf(stderr, "Error: cuBLAS handle not initialized\n");
        return;
    }
    
    CUBLAS_CHECK(cublasSetStream(g_cublas_handle, stream));
    
    const float one = 1.0f, zero = 0.0f;
    
    // z: [M x R]
    float* z_row = nullptr;
    CUDA_CHECK(cudaMalloc(&z_row, (size_t)M * R * sizeof(float)));
    
    // Step 1: Z = X * A^T  (M x K) * (R x K)^T = (M x R)
    CUBLAS_CHECK(cublasSgemm(
        g_cublas_handle,
        CUBLAS_OP_T,
        CUBLAS_OP_N,
        R,
        M,
        K,
        &one,
        A,
        K,
        input,
        K,
        &zero,
        z_row,
        R
    ));
    
    // Step 2: output = base_out + s * Z * B
    CUDA_CHECK(cudaMemcpyAsync(output, base_out, M * K * sizeof(float), cudaMemcpyDeviceToDevice, stream));
    
    CUBLAS_CHECK(cublasSgemm(
        g_cublas_handle,
        CUBLAS_OP_T,
        CUBLAS_OP_N,
        K,
        M,
        R,
        &scale,
        B,
        R,
        z_row,
        R,
        &one,
        output,
        K
    ));
    
    CUDA_CHECK(cudaFree(z_row));
}

extern "C" void llama_lora_backward_matmul(
    const float* grad_output,
    const float* input,
    const float* A,
    const float* B,
    float* grad_A,
    float* grad_B,
    float* grad_input,
    int M,
    int K,
    int R,
    float scale,
    cudaStream_t stream
) {
    if (g_cublas_handle == NULL) {
        fprintf(stderr, "Error: cuBLAS handle not initialized\n");
        return;
    }
    
    CUBLAS_CHECK(cublasSetStream(g_cublas_handle, stream));
    
    const float one = 1.0f, zero = 0.0f;
    
    float* z_row = nullptr;
    CUDA_CHECK(cudaMalloc(&z_row, (size_t)M * R * sizeof(float)));
    
    CUBLAS_CHECK(cublasSgemm(
        g_cublas_handle,
        CUBLAS_OP_T,
        CUBLAS_OP_N,
        R,
        M,
        K,
        &one,
        A,
        K,
        input,
        K,
        &zero,
        z_row,
        R
    ));
    
    CUBLAS_CHECK(cublasSgemm(
        g_cublas_handle,
        CUBLAS_OP_N,
        CUBLAS_OP_T,
        R,
        K,
        M,
        &scale,
        z_row,
        R,
        grad_output,
        K,
        &one,
        grad_B,
        R
    ));
    
    float* u_row = nullptr;
    CUDA_CHECK(cudaMalloc(&u_row, (size_t)M * R * sizeof(float)));
    
    CUBLAS_CHECK(cublasSgemm(
        g_cublas_handle,
        CUBLAS_OP_N,
        CUBLAS_OP_N,
        R,
        M,
        K,
        &one,
        B,
        R,
        grad_output,
        K,
        &zero,
        u_row,
        R
    ));
    
    CUBLAS_CHECK(cublasSgemm(
        g_cublas_handle,
        CUBLAS_OP_N,
        CUBLAS_OP_T,
        K,
        R,
        M,
        &scale,
        input,
        K,
        u_row,
        R,
        &one,
        grad_A,
        K
    ));
    
    if (grad_input != NULL) {
        const float beta_one = 1.0f;
        CUBLAS_CHECK(cublasSgemm(
            g_cublas_handle,
            CUBLAS_OP_N,
            CUBLAS_OP_N,
            K,
            M,
            R,
            &scale,
            A,
            K,
            u_row,
            R,
            &beta_one,
            grad_input,
            K
        ));
    }
    
    CUDA_CHECK(cudaFree(u_row));
    CUDA_CHECK(cudaFree(z_row));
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
    cudaStream_t stream
) {
    if (!lora || !input || batch_size <= 0 || seq_len <= 0) {
        return;
    }

    const int M = batch_size * seq_len;
    const int K = lora->d_model;
    const int R = lora->rank;
    const float scale = (R > 0) ? (lora->alpha / (float) R) : 0.0f;

    llama_lora_forward_matmul(input, lora->A_q, lora->B_q, base_q, lora_q, M, K, R, scale, stream);
    llama_lora_forward_matmul(input, lora->A_k, lora->B_k, base_k, lora_k, M, K, R, scale, stream);
    llama_lora_forward_matmul(input, lora->A_v, lora->B_v, base_v, lora_v, M, K, R, scale, stream);
    llama_lora_forward_matmul(input, lora->A_o, lora->B_o, base_o, lora_o, M, K, R, scale, stream);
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
    cudaStream_t stream
) {
    if (!lora || !input || batch_size <= 0 || seq_len <= 0) {
        return;
    }

    const int M = batch_size * seq_len;
    const int K = lora->d_model;
    const int R = lora->rank;
    const float scale = (R > 0) ? (lora->alpha / (float) R) : 0.0f;

    llama_lora_backward_matmul(grad_q, input, lora->A_q, lora->B_q, lora->grad_A_q, lora->grad_B_q, grad_input, M, K, R, scale, stream);
    llama_lora_backward_matmul(grad_k, input, lora->A_k, lora->B_k, lora->grad_A_k, lora->grad_B_k, grad_input, M, K, R, scale, stream);
    llama_lora_backward_matmul(grad_v, input, lora->A_v, lora->B_v, lora->grad_A_v, lora->grad_B_v, grad_input, M, K, R, scale, stream);
    llama_lora_backward_matmul(grad_o, input, lora->A_o, lora->B_o, lora->grad_A_o, lora->grad_B_o, grad_input, M, K, R, scale, stream);
}

extern "C" void llama_lora_forward_head(
    const float* input_x,
    const float* A_head,
    const float* B_head,
    const float* base_logits,
    float* logits_out,
    int M,
    int K,
    int R,
    int V,
    float scale,
    cudaStream_t stream
) {
    if (g_cublas_handle == NULL) {
        fprintf(stderr, "Error: cuBLAS handle not initialized\n");
        return;
    }
    
    CUBLAS_CHECK(cublasSetStream(g_cublas_handle, stream));
    
    const float one = 1.0f, zero = 0.0f;
    
    float* z_row = nullptr;
    CUDA_CHECK(cudaMalloc(&z_row, (size_t)M * R * sizeof(float)));
    
    CUBLAS_CHECK(cublasSgemm(
        g_cublas_handle,
        CUBLAS_OP_T,
        CUBLAS_OP_N,
        R,
        M,
        K,
        &one,
        A_head,
        K,
        input_x,
        K,
        &zero,
        z_row,
        R
    ));
    
    CUDA_CHECK(cudaMemcpyAsync(logits_out, base_logits, (size_t)M * V * sizeof(float), cudaMemcpyDeviceToDevice, stream));
    
    CUBLAS_CHECK(cublasSgemm(
        g_cublas_handle,
        CUBLAS_OP_T,
        CUBLAS_OP_N,
        V,
        M,
        R,
        &scale,
        B_head,
        R,
        z_row,
        R,
        &one,
        logits_out,
        V
    ));
    
    CUDA_CHECK(cudaFree(z_row));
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
    cudaStream_t stream
) {
    if (g_cublas_handle == NULL) {
        fprintf(stderr, "Error: cuBLAS handle not initialized\n");
        return;
    }
    
    CUBLAS_CHECK(cublasSetStream(g_cublas_handle, stream));
    
    const float one = 1.0f, zero = 0.0f;
    
    float* z_row = nullptr;
    CUDA_CHECK(cudaMalloc(&z_row, (size_t)M * R * sizeof(float)));
    
    CUBLAS_CHECK(cublasSgemm(
        g_cublas_handle,
        CUBLAS_OP_T,
        CUBLAS_OP_N,
        R, M, K,
        &one,
        A_head, K,
        input_x, K,
        &zero,
        z_row, R
    ));
    
    float* u_row = nullptr;
    CUDA_CHECK(cudaMalloc(&u_row, (size_t)M * R * sizeof(float)));
    
    CUBLAS_CHECK(cublasSgemm(
        g_cublas_handle,
        CUBLAS_OP_T,
        CUBLAS_OP_T,
        M,
        R,
        V,
        &one,
        grad_logits, V,
        B_head, R,
        &zero,
        u_row, M
    ));
    
    CUBLAS_CHECK(cublasSgemm(
        g_cublas_handle,
        CUBLAS_OP_T,
        CUBLAS_OP_N,
        K,
        R,
        M,
        &scale,
        input_x, K,
        u_row, M,
        &one,
        grad_A, K
    ));
    
    if (grad_input_hidden != NULL) {
        const float beta_one = 1.0f;
        CUBLAS_CHECK(cublasSgemm(
            g_cublas_handle,
            CUBLAS_OP_N,
            CUBLAS_OP_N,
            K,
            M,
            R,
            &scale,
            A_head, K,
            u_row, M,
            &beta_one,
            grad_input_hidden, K
        ));
    }
    
    CUDA_CHECK(cudaFree(u_row));
    CUDA_CHECK(cudaFree(z_row));
}

extern "C" void llama_lora_init_weights(
    struct llama_lora_model* model,
    unsigned long long seed
) {
    if (!g_curand_gen) {
        fprintf(stderr, "cuRAND generator not initialized\n");
        return;
    }
    
    curandSetPseudoRandomGeneratorSeed(g_curand_gen, seed);
    
    printf("Initializing LoRA weights (A: N(0, 1/sqrt(rank)), B: zero)...\n");
    
    for (int i = 0; i < model->n_layers; i++) {
        struct llama_lora_layer* layer = &model->lora_layers[i];
        int d_model = layer->d_model;
        int rank = layer->rank;
        
        float sigma = 0.01f;
        
        size_t nA = (size_t)rank * d_model;
        size_t nB = (size_t)d_model * rank;
        
        if (curandGenerateNormal(g_curand_gen, layer->A_q, nA, 0.0f, sigma) != CURAND_STATUS_SUCCESS) {
            fprintf(stderr, "curandGenerateNormal failed for A_q\n");
            return;
        }
        if (curandGenerateNormal(g_curand_gen, layer->A_k, nA, 0.0f, sigma) != CURAND_STATUS_SUCCESS) {
            fprintf(stderr, "curandGenerateNormal failed for A_k\n");
            return;
        }
        if (curandGenerateNormal(g_curand_gen, layer->A_v, nA, 0.0f, sigma) != CURAND_STATUS_SUCCESS) {
            fprintf(stderr, "curandGenerateNormal failed for A_v\n");
            return;
        }
        if (curandGenerateNormal(g_curand_gen, layer->A_o, nA, 0.0f, sigma) != CURAND_STATUS_SUCCESS) {
            fprintf(stderr, "curandGenerateNormal failed for A_o\n");
            return;
        }
        
        CUDA_CHECK(cudaMemset(layer->B_q, 0, nB * sizeof(float)));
        CUDA_CHECK(cudaMemset(layer->B_k, 0, nB * sizeof(float)));
        CUDA_CHECK(cudaMemset(layer->B_v, 0, nB * sizeof(float)));
        CUDA_CHECK(cudaMemset(layer->B_o, 0, nB * sizeof(float)));
        
        printf("Layer %d: A initialized N(0, %.4f), B initialized to zero\n", i, sigma);
    }
    
    if (model->head_A && model->head_B) {
        int d_model = model->lora_layers[0].d_model;
        int rank = model->lora_layers[0].rank;
        int vocab_size = model->vocab_size;
        float sigma = 0.01f;
        
        size_t nA_head = (size_t)rank * d_model;
        size_t nB_head = (size_t)vocab_size * rank;
        
        if (curandGenerateNormal(g_curand_gen, model->head_A, nA_head, 0.0f, sigma) != CURAND_STATUS_SUCCESS) {
            fprintf(stderr, "curandGenerateNormal failed for head_A\n");
            return;
        }
        
        CUDA_CHECK(cudaMemset(model->head_B, 0, nB_head * sizeof(float)));
        
        printf("LM head: A initialized N(0, %.4f), B initialized to zero\n", sigma);
    }
    
    printf("LoRA weights initialized successfully\n");
}

extern "C" void llama_lora_forward_layer(
    const struct llama_lora_layer* lora,
    const float* base_q,
    const float* base_k,
    const float* base_v,
    const float* base_o,
    float* lora_q,
    float* lora_k,
    float* lora_v,
    float* lora_o,
    const float* input,
    int batch_size,
    int seq_len,
    cudaStream_t stream
) {
    int M = batch_size * seq_len;
    int K = lora->d_model;
    int R = lora->rank;
    float scale = lora->alpha / (float)R;
    
    llama_lora_forward_matmul(input, lora->A_q, lora->B_q, base_q, lora_q, M, K, R, scale, stream);
    llama_lora_forward_matmul(input, lora->A_k, lora->B_k, base_k, lora_k, M, K, R, scale, stream);
    llama_lora_forward_matmul(input, lora->A_v, lora->B_v, base_v, lora_v, M, K, R, scale, stream);
    llama_lora_forward_matmul(input, lora->A_o, lora->B_o, base_o, lora_o, M, K, R, scale, stream);
}

extern "C" void llama_lora_backward_layer(
    struct llama_lora_layer* lora,
    const float* grad_q,
    const float* grad_k,
    const float* grad_v,
    const float* grad_o,
    float* grad_input,
    const float* input,
    int batch_size,
    int seq_len,
    cudaStream_t stream
) {
    int M = batch_size * seq_len;
    int K = lora->d_model;
    int R = lora->rank;
    float scale = lora->alpha / (float)R;
    
    if (grad_input != NULL) {
        CUDA_CHECK(cudaMemsetAsync(grad_input, 0, M * K * sizeof(float), stream));
    }
    
    llama_lora_backward_matmul(
        grad_q, input, lora->A_q, lora->B_q,
        lora->grad_A_q, lora->grad_B_q, grad_input,
        M, K, R, scale, stream
    );
    
    llama_lora_backward_matmul(
        grad_k, input, lora->A_k, lora->B_k,
        lora->grad_A_k, lora->grad_B_k, grad_input,
        M, K, R, scale, stream
    );
    
    llama_lora_backward_matmul(
        grad_v, input, lora->A_v, lora->B_v,
        lora->grad_A_v, lora->grad_B_v, grad_input,
        M, K, R, scale, stream
    );
    
    llama_lora_backward_matmul(
        grad_o, input, lora->A_o, lora->B_o,
        lora->grad_A_o, lora->grad_B_o, grad_input,
        M, K, R, scale, stream
    );
}

extern "C" void llama_lora_zero_grads(struct llama_lora_model* model) {
    if (!model) return;
    
    for (int i = 0; i < model->n_layers; ++i) {
        struct llama_lora_layer* L = &model->lora_layers[i];
        size_t size_A = (size_t)L->rank * L->d_model * sizeof(float);
        size_t size_B = (size_t)L->d_model * L->rank * sizeof(float);
        
        CUDA_CHECK(cudaMemset(L->grad_A_q, 0, size_A));
        CUDA_CHECK(cudaMemset(L->grad_B_q, 0, size_B));
        CUDA_CHECK(cudaMemset(L->grad_A_k, 0, size_A));
        CUDA_CHECK(cudaMemset(L->grad_B_k, 0, size_B));
        CUDA_CHECK(cudaMemset(L->grad_A_v, 0, size_A));
        CUDA_CHECK(cudaMemset(L->grad_B_v, 0, size_B));
        CUDA_CHECK(cudaMemset(L->grad_A_o, 0, size_A));
        CUDA_CHECK(cudaMemset(L->grad_B_o, 0, size_B));
    }
    
    if (model->head_grad_A && model->head_grad_B) {
        int d_model = model->lora_layers[0].d_model;
        int rank = model->lora_layers[0].rank;
        size_t head_size_A = (size_t)rank * d_model * sizeof(float);
        size_t head_size_B = (size_t)model->vocab_size * rank * sizeof(float);
        
        CUDA_CHECK(cudaMemset(model->head_grad_A, 0, head_size_A));
        CUDA_CHECK(cudaMemset(model->head_grad_B, 0, head_size_B));
    }
}

__global__ void adamw_update_kernel(
    float* weights,
    const float* grads,
    float* m,
    float* v,
    int n,
    float lr,
    float beta1,
    float beta2,
    float eps,
    float weight_decay,
    float inv_bias1,
    float inv_bias2
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    
    float g = grads[idx];
    float w = weights[idx];
    
    float m_new = beta1 * m[idx] + (1.0f - beta1) * g;
    m[idx] = m_new;
    
    float v_new = beta2 * v[idx] + (1.0f - beta2) * g * g;
    v[idx] = v_new;
    
    float m_hat = m_new * inv_bias1;
    float v_hat = v_new * inv_bias2;
    
    float adaptive_lr = lr / (sqrtf(v_hat) + eps);
    float w_new = w - adaptive_lr * m_hat - lr * weight_decay * w;
    
    weights[idx] = w_new;
}

extern "C" bool llama_lora_step_adamw(
    struct llama_lora_model* model,
    cudaStream_t stream
) {
    if (!model) {
        fprintf(stderr, "Error: model is NULL\n");
        return false;
    }
    
    model->step += 1;
    
    float inv_bias1 = 1.0f / (1.0f - powf(model->beta1, (float)model->step));
    float inv_bias2 = 1.0f / (1.0f - powf(model->beta2, (float)model->step));
    
    const int threads = 256;
    
    for (int i = 0; i < model->n_layers; ++i) {
        struct llama_lora_layer* L = &model->lora_layers[i];
        
        int size_A = L->rank * L->d_model;
        int size_B = L->d_model * L->rank;
        
        int blocks_A = (size_A + threads - 1) / threads;
        int blocks_B = (size_B + threads - 1) / threads;
        
        adamw_update_kernel<<<blocks_A, threads, 0, stream>>>(
            L->A_q, L->grad_A_q, L->m_A_q, L->v_A_q, size_A,
            model->learning_rate, model->beta1, model->beta2, model->eps, model->weight_decay,
            inv_bias1, inv_bias2
        );
        
        adamw_update_kernel<<<blocks_B, threads, 0, stream>>>(
            L->B_q, L->grad_B_q, L->m_B_q, L->v_B_q, size_B,
            model->learning_rate, model->beta1, model->beta2, model->eps, model->weight_decay,
            inv_bias1, inv_bias2
        );
        
        adamw_update_kernel<<<blocks_A, threads, 0, stream>>>(
            L->A_k, L->grad_A_k, L->m_A_k, L->v_A_k, size_A,
            model->learning_rate, model->beta1, model->beta2, model->eps, model->weight_decay,
            inv_bias1, inv_bias2
        );
        
        adamw_update_kernel<<<blocks_B, threads, 0, stream>>>(
            L->B_k, L->grad_B_k, L->m_B_k, L->v_B_k, size_B,
            model->learning_rate, model->beta1, model->beta2, model->eps, model->weight_decay,
            inv_bias1, inv_bias2
        );
        
        adamw_update_kernel<<<blocks_A, threads, 0, stream>>>(
            L->A_v, L->grad_A_v, L->m_A_v, L->v_A_v, size_A,
            model->learning_rate, model->beta1, model->beta2, model->eps, model->weight_decay,
            inv_bias1, inv_bias2
        );
        
        adamw_update_kernel<<<blocks_B, threads, 0, stream>>>(
            L->B_v, L->grad_B_v, L->m_B_v, L->v_B_v, size_B,
            model->learning_rate, model->beta1, model->beta2, model->eps, model->weight_decay,
            inv_bias1, inv_bias2
        );
        
        adamw_update_kernel<<<blocks_A, threads, 0, stream>>>(
            L->A_o, L->grad_A_o, L->m_A_o, L->v_A_o, size_A,
            model->learning_rate, model->beta1, model->beta2, model->eps, model->weight_decay,
            inv_bias1, inv_bias2
        );
        
        adamw_update_kernel<<<blocks_B, threads, 0, stream>>>(
            L->B_o, L->grad_B_o, L->m_B_o, L->v_B_o, size_B,
            model->learning_rate, model->beta1, model->beta2, model->eps, model->weight_decay,
            inv_bias1, inv_bias2
        );
    }
    
    if (model->head_A && model->head_B) {
        int d_model = model->lora_layers[0].d_model;
        int rank = model->lora_layers[0].rank;
        int vocab_size = model->vocab_size;
        
        int head_size_A = rank * d_model;
        int head_size_B = vocab_size * rank;
        
        int head_blocks_A = (head_size_A + threads - 1) / threads;
        int head_blocks_B = (head_size_B + threads - 1) / threads;
        
        adamw_update_kernel<<<head_blocks_A, threads, 0, stream>>>(
            model->head_A, model->head_grad_A, model->head_m_A, model->head_v_A, head_size_A,
            model->learning_rate, model->beta1, model->beta2, model->eps, model->weight_decay,
            inv_bias1, inv_bias2
        );
        
        adamw_update_kernel<<<head_blocks_B, threads, 0, stream>>>(
            model->head_B, model->head_grad_B, model->head_m_B, model->head_v_B, head_size_B,
            model->learning_rate, model->beta1, model->beta2, model->eps, model->weight_decay,
            inv_bias1, inv_bias2
        );
    }
    
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA kernel error in adamw_step: %s\n", cudaGetErrorString(err));
        return false;
    }
    
    llama_lora_zero_grads(model);
    
    return true;
}
