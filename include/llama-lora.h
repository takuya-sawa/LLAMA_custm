#pragma once

#include "llama.h"
#include <stdint.h>

// Forward declaration for CUDA types
#ifdef __cplusplus
extern "C" {
#endif

typedef struct CUstream_st* cudaStream_t;

#ifdef __cplusplus
}
extern "C" {
#endif

// LoRA layer (attention)
typedef struct llama_lora_layer {
    // LoRA params (CUDA, fp32)
    float * A_q;        // rank x d_model (query)
    float * B_q;        // d_model x rank
    float * A_k;        // rank x d_model (key)
    float * B_k;        // d_model x rank
    float * A_v;        // rank x d_model (value)
    float * B_v;        // d_model x rank
    float * A_o;        // rank x d_model (output)
    float * B_o;        // d_model x rank
    
    // grads (CUDA)
    float * grad_A_q;
    float * grad_B_q;
    float * grad_A_k;
    float * grad_B_k;
    float * grad_A_v;
    float * grad_B_v;
    float * grad_A_o;
    float * grad_B_o;
    
    // AdamW momentum/velocity (CUDA)
    float * m_A_q; float * v_A_q;  // momentum, velocity
    float * m_B_q; float * v_B_q;
    float * m_A_k; float * v_A_k;
    float * m_B_k; float * v_B_k;
    float * m_A_v; float * v_A_v;
    float * m_B_v; float * v_B_v;
    float * m_A_o; float * v_A_o;
    float * m_B_o; float * v_B_o;
    
    int d_model;      // model dim
    int rank;         // LoRA rank
    float alpha;      // alpha
    float dropout;    // dropout
} llama_lora_layer;

// LoRA model
typedef struct llama_lora_model {
    struct llama_model * base_model;        // base model pointer
    struct llama_lora_layer * lora_layers;  // LoRA layers
    int n_layers;                           // n layers
    int vocab_size;                         // vocab size
    
    // LM head LoRA parameters
    float * head_A;          // [rank x d_model] GPU
    float * head_B;          // [vocab_size x rank] GPU
    float * head_grad_A;     // [rank x d_model] GPU
    float * head_grad_B;     // [vocab_size x rank] GPU
    float * head_m_A;        // AdamW momentum for A
    float * head_m_B;        // AdamW momentum for B
    float * head_v_A;        // AdamW velocity for A
    float * head_v_B;        // AdamW velocity for B
    
    // optimizer state
    float learning_rate;            // lr
    float weight_decay;             // weight decay
    float beta1;                    // AdamW beta1
    float beta2;                    // AdamW beta2
    float eps;                      // AdamW eps
    int step;                       // training step
    
    // CUDA stream
    void * cuda_stream;             // cudaStream_t
} llama_lora_model;

// batch struct
typedef struct llama_lora_batch {
    int32_t * tokens;           // (batch_size * seq_len)
    int32_t * labels;           // (batch_size * seq_len)
    int batch_size;
    int seq_len;
} llama_lora_batch;

// LoRA API
struct llama_lora_model * llama_lora_init(
    struct llama_model * base_model,
    int rank,
    float alpha,
    float learning_rate
);

// Allocate CUDA resources for LoRA
bool llama_lora_alloc_cuda(struct llama_lora_model * model);

// Free LoRA
void llama_lora_free(struct llama_lora_model * model);

// Save/Load LoRA (GGUF)
bool llama_lora_save(
    const struct llama_lora_model * model,
    const char * filename
);

struct llama_lora_model * llama_lora_load(
    struct llama_model * base_model,
    const char * filename
);

// cuBLAS helpers
void llama_lora_cublas_init();
void llama_lora_cublas_free();

// Initialize params
void llama_lora_init_weights(
    struct llama_lora_model * model,
    unsigned long long seed
);

// Forward matmul primitive
void llama_lora_forward_matmul(
    const float * input,
    const float * A,
    const float * B,
    const float * base_out,
    float * output,
    int M, int K, int R,
    float scale,
    cudaStream_t stream
);

// Forward layer
void llama_lora_forward_layer(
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
);

// Backward matmul
void llama_lora_backward_matmul(
    const float * grad_output,
    const float * input,
    const float * A,
    const float * B,
    float * grad_A,
    float * grad_B,
    float * grad_input,
    int M, int K, int R,
    float scale,
    cudaStream_t stream
);

// Head forward/backward primitives
void llama_lora_forward_head(
    const float * input_x,
    const float * A_head,
    const float * B_head,
    const float * base_logits,
    float * logits_out,
    int M, int K, int R, int V,
    float scale,
    cudaStream_t stream
);

void llama_lora_backward_head(
    const float * grad_logits,
    const float * input_x,
    const float * A_head,
    const float * B_head,
    float * grad_A,
    float * grad_B,
    float * grad_input_hidden,
    int M, int K, int R, int V,
    float scale,
    cudaStream_t stream
);

// Backward layer
void llama_lora_backward_layer(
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
);

// Zero grads
void llama_lora_zero_grads(struct llama_lora_model* model);

// AdamW step
bool llama_lora_step_adamw(
    struct llama_lora_model * model,
    cudaStream_t stream
);

#ifdef __cplusplus
}
#endif
