#include "llama-lora.h"
#include "llama.h"
#include <stdlib.h>
#include <string.h>
#include <stdio.h>

#ifdef GGML_USE_CUDA
#include <cuda_runtime.h>
#define CUDA_CHECK(err) \
    do { \
        cudaError_t cuda_err = (err); \
        if (cuda_err != cudaSuccess) { \
            fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(cuda_err)); \
            exit(EXIT_FAILURE); \
        } \
    } while(0)
#endif

// LoRA model init
struct llama_lora_model * llama_lora_init(
    struct llama_model * base_model,
    int rank,
    float alpha,
    float learning_rate
) {
    if (!base_model) {
        fprintf(stderr, "Error: base_model is NULL\n");
        return NULL;
    }
    
    // model params
    int n_layers = llama_model_n_layer(base_model);
    int d_model = llama_model_n_embd(base_model);
    int vocab_size = llama_vocab_n_tokens(llama_model_get_vocab(base_model));
    
    printf("Initializing LoRA model:\n");
    printf("  n_layers: %d\n", n_layers);
    printf("  d_model: %d\n", d_model);
    printf("  vocab_size: %d\n", vocab_size);
    printf("  rank: %d\n", rank);
    printf("  alpha: %.2f\n", alpha);
    printf("  learning_rate: %e\n", learning_rate);
    
    struct llama_lora_model * model = (struct llama_lora_model *)malloc(sizeof(struct llama_lora_model));
    if (!model) {
        fprintf(stderr, "Error: failed to allocate llama_lora_model\n");
        return NULL;
    }
    
    model->base_model = base_model;
    model->n_layers = n_layers;
    model->vocab_size = vocab_size;
    model->learning_rate = learning_rate;
    model->weight_decay = 0.01f;
    model->beta1 = 0.9f;
    model->beta2 = 0.999f;
    model->eps = 1e-8f;
    model->step = 0;
    model->cuda_stream = NULL;
    
    model->head_A = NULL;
    model->head_B = NULL;
    model->head_grad_A = NULL;
    model->head_grad_B = NULL;
    model->head_m_A = NULL;
    model->head_m_B = NULL;
    model->head_v_A = NULL;
    model->head_v_B = NULL;
    
    model->lora_layers = (struct llama_lora_layer *)calloc(n_layers, sizeof(struct llama_lora_layer));
    if (!model->lora_layers) {
        fprintf(stderr, "Error: failed to allocate lora_layers\n");
        free(model);
        return NULL;
    }
    
    for (int i = 0; i < n_layers; i++) {
        struct llama_lora_layer * layer = &model->lora_layers[i];
        layer->d_model = d_model;
        layer->rank = rank;
        layer->alpha = alpha;
        layer->dropout = 0.05f;
        
        layer->A_q = NULL;
        layer->B_q = NULL;
        layer->A_k = NULL;
        layer->B_k = NULL;
        layer->A_v = NULL;
        layer->B_v = NULL;
        layer->A_o = NULL;
        layer->B_o = NULL;
        
        layer->grad_A_q = NULL;
        layer->grad_B_q = NULL;
        layer->grad_A_k = NULL;
        layer->grad_B_k = NULL;
        layer->grad_A_v = NULL;
        layer->grad_B_v = NULL;
        layer->grad_A_o = NULL;
        layer->grad_B_o = NULL;
        
        layer->m_A_q = NULL;
        layer->v_A_q = NULL;
        layer->m_B_q = NULL;
        layer->v_B_q = NULL;
        layer->m_A_k = NULL;
        layer->v_A_k = NULL;
        layer->m_B_k = NULL;
        layer->v_B_k = NULL;
        layer->m_A_v = NULL;
        layer->v_A_v = NULL;
        layer->m_B_v = NULL;
        layer->v_B_v = NULL;
        layer->m_A_o = NULL;
        layer->v_A_o = NULL;
        layer->m_B_o = NULL;
        layer->v_B_o = NULL;
    }
    
    printf("LoRA model initialized successfully\n");
    return model;
}

#ifdef GGML_USE_CUDA
// Allocate CUDA memory
bool llama_lora_alloc_cuda(struct llama_lora_model * model) {
    if (!model) {
        fprintf(stderr, "Error: model is NULL\n");
        return false;
    }
    
    printf("Allocating CUDA memory for LoRA layers...\n");
    
    for (int i = 0; i < model->n_layers; i++) {
        struct llama_lora_layer * layer = &model->lora_layers[i];
        int d_model = layer->d_model;
        int rank = layer->rank;
        
        size_t size_A = rank * d_model * sizeof(float);
        size_t size_B = d_model * rank * sizeof(float);
        
        CUDA_CHECK(cudaMalloc(&layer->A_q, size_A));
        CUDA_CHECK(cudaMalloc(&layer->A_k, size_A));
        CUDA_CHECK(cudaMalloc(&layer->A_v, size_A));
        CUDA_CHECK(cudaMalloc(&layer->A_o, size_A));
        
        CUDA_CHECK(cudaMalloc(&layer->B_q, size_B));
        CUDA_CHECK(cudaMalloc(&layer->B_k, size_B));
        CUDA_CHECK(cudaMalloc(&layer->B_v, size_B));
        CUDA_CHECK(cudaMalloc(&layer->B_o, size_B));
        
        CUDA_CHECK(cudaMalloc(&layer->grad_A_q, size_A));
        CUDA_CHECK(cudaMalloc(&layer->grad_B_q, size_B));
        CUDA_CHECK(cudaMalloc(&layer->grad_A_k, size_A));
        CUDA_CHECK(cudaMalloc(&layer->grad_B_k, size_B));
        CUDA_CHECK(cudaMalloc(&layer->grad_A_v, size_A));
        CUDA_CHECK(cudaMalloc(&layer->grad_B_v, size_B));
        CUDA_CHECK(cudaMalloc(&layer->grad_A_o, size_A));
        CUDA_CHECK(cudaMalloc(&layer->grad_B_o, size_B));
        
        CUDA_CHECK(cudaMalloc(&layer->m_A_q, size_A));
        CUDA_CHECK(cudaMalloc(&layer->v_A_q, size_A));
        CUDA_CHECK(cudaMalloc(&layer->m_B_q, size_B));
        CUDA_CHECK(cudaMalloc(&layer->v_B_q, size_B));
        CUDA_CHECK(cudaMalloc(&layer->m_A_k, size_A));
        CUDA_CHECK(cudaMalloc(&layer->v_A_k, size_A));
        CUDA_CHECK(cudaMalloc(&layer->m_B_k, size_B));
        CUDA_CHECK(cudaMalloc(&layer->v_B_k, size_B));
        CUDA_CHECK(cudaMalloc(&layer->m_A_v, size_A));
        CUDA_CHECK(cudaMalloc(&layer->v_A_v, size_A));
        CUDA_CHECK(cudaMalloc(&layer->m_B_v, size_B));
        CUDA_CHECK(cudaMalloc(&layer->v_B_v, size_B));
        CUDA_CHECK(cudaMalloc(&layer->m_A_o, size_A));
        CUDA_CHECK(cudaMalloc(&layer->v_A_o, size_A));
        CUDA_CHECK(cudaMalloc(&layer->m_B_o, size_B));
        CUDA_CHECK(cudaMalloc(&layer->v_B_o, size_B));
        
        CUDA_CHECK(cudaMemset(layer->A_q, 0, size_A));
        CUDA_CHECK(cudaMemset(layer->A_k, 0, size_A));
        CUDA_CHECK(cudaMemset(layer->A_v, 0, size_A));
        CUDA_CHECK(cudaMemset(layer->A_o, 0, size_A));
        CUDA_CHECK(cudaMemset(layer->B_q, 0, size_B));
        CUDA_CHECK(cudaMemset(layer->B_k, 0, size_B));
        CUDA_CHECK(cudaMemset(layer->B_v, 0, size_B));
        CUDA_CHECK(cudaMemset(layer->B_o, 0, size_B));
        
        CUDA_CHECK(cudaMemset(layer->grad_A_q, 0, size_A));
        CUDA_CHECK(cudaMemset(layer->grad_B_q, 0, size_B));
        CUDA_CHECK(cudaMemset(layer->grad_A_k, 0, size_A));
        CUDA_CHECK(cudaMemset(layer->grad_B_k, 0, size_B));
        CUDA_CHECK(cudaMemset(layer->grad_A_v, 0, size_A));
        CUDA_CHECK(cudaMemset(layer->grad_B_v, 0, size_B));
        CUDA_CHECK(cudaMemset(layer->grad_A_o, 0, size_A));
        CUDA_CHECK(cudaMemset(layer->grad_B_o, 0, size_B));
        
        CUDA_CHECK(cudaMemset(layer->m_A_q, 0, size_A));
        CUDA_CHECK(cudaMemset(layer->v_A_q, 0, size_A));
        CUDA_CHECK(cudaMemset(layer->m_B_q, 0, size_B));
        CUDA_CHECK(cudaMemset(layer->v_B_q, 0, size_B));
        CUDA_CHECK(cudaMemset(layer->m_A_k, 0, size_A));
        CUDA_CHECK(cudaMemset(layer->v_A_k, 0, size_A));
        CUDA_CHECK(cudaMemset(layer->m_B_k, 0, size_B));
        CUDA_CHECK(cudaMemset(layer->v_B_k, 0, size_B));
        CUDA_CHECK(cudaMemset(layer->m_A_v, 0, size_A));
        CUDA_CHECK(cudaMemset(layer->v_A_v, 0, size_A));
        CUDA_CHECK(cudaMemset(layer->m_B_v, 0, size_B));
        CUDA_CHECK(cudaMemset(layer->v_B_v, 0, size_B));
        CUDA_CHECK(cudaMemset(layer->m_A_o, 0, size_A));
        CUDA_CHECK(cudaMemset(layer->v_A_o, 0, size_A));
        CUDA_CHECK(cudaMemset(layer->m_B_o, 0, size_B));
        CUDA_CHECK(cudaMemset(layer->v_B_o, 0, size_B));
        
        if ((i + 1) % 10 == 0 || i == model->n_layers - 1) {
            printf("  Allocated layer %d/%d\n", i + 1, model->n_layers);
        }
    }
    
    printf("Allocating LM head LoRA memory...\n");
    int d_model = model->lora_layers[0].d_model;
    int rank = model->lora_layers[0].rank;
    int vocab_size = model->vocab_size;
    
    size_t head_size_A = (size_t)rank * d_model * sizeof(float);
    size_t head_size_B = (size_t)vocab_size * rank * sizeof(float);
    
    CUDA_CHECK(cudaMalloc(&model->head_A, head_size_A));
    CUDA_CHECK(cudaMalloc(&model->head_B, head_size_B));
    CUDA_CHECK(cudaMalloc(&model->head_grad_A, head_size_A));
    CUDA_CHECK(cudaMalloc(&model->head_grad_B, head_size_B));
    CUDA_CHECK(cudaMalloc(&model->head_m_A, head_size_A));
    CUDA_CHECK(cudaMalloc(&model->head_m_B, head_size_B));
    CUDA_CHECK(cudaMalloc(&model->head_v_A, head_size_A));
    CUDA_CHECK(cudaMalloc(&model->head_v_B, head_size_B));
    
    CUDA_CHECK(cudaMemset(model->head_A, 0, head_size_A));
    CUDA_CHECK(cudaMemset(model->head_B, 0, head_size_B));
    CUDA_CHECK(cudaMemset(model->head_grad_A, 0, head_size_A));
    CUDA_CHECK(cudaMemset(model->head_grad_B, 0, head_size_B));
    CUDA_CHECK(cudaMemset(model->head_m_A, 0, head_size_A));
    CUDA_CHECK(cudaMemset(model->head_m_B, 0, head_size_B));
    CUDA_CHECK(cudaMemset(model->head_v_A, 0, head_size_A));
    CUDA_CHECK(cudaMemset(model->head_v_B, 0, head_size_B));
    
    printf("LM head LoRA allocated: A[%dx%d]=%.2fMB, B[%dx%d]=%.2fMB\n",
           rank, d_model, head_size_A/(1024.0*1024.0),
           vocab_size, rank, head_size_B/(1024.0*1024.0));
    
    size_t total_bytes = 0;
    for (int i = 0; i < model->n_layers; i++) {
        struct llama_lora_layer * layer = &model->lora_layers[i];
        size_t size_A = layer->rank * layer->d_model * sizeof(float);
        size_t size_B = layer->d_model * layer->rank * sizeof(float);
        total_bytes += (size_A + size_B) * 4 * 4;
    }
    total_bytes += (head_size_A + head_size_B) * 4;
    
    printf("CUDA memory allocated successfully\n");
    printf("  Total LoRA memory: %.2f MB\n", total_bytes / (1024.0 * 1024.0));
    
    return true;
}
#else
bool llama_lora_alloc_cuda(struct llama_lora_model * model) {
    if (!model) {
        fprintf(stderr, "Error: model is NULL\n");
        return false;
    }

    printf("Allocating host memory for LoRA layers (CPU fallback)...\n");

    for (int i = 0; i < model->n_layers; i++) {
        struct llama_lora_layer * layer = &model->lora_layers[i];
        int d_model = layer->d_model;
        int rank = layer->rank;

        size_t size_A = (size_t)rank * d_model * sizeof(float);
        size_t size_B = (size_t)d_model * rank * sizeof(float);

        layer->A_q = (float*)malloc(size_A); memset(layer->A_q, 0, size_A);
        layer->A_k = (float*)malloc(size_A); memset(layer->A_k, 0, size_A);
        layer->A_v = (float*)malloc(size_A); memset(layer->A_v, 0, size_A);
        layer->A_o = (float*)malloc(size_A); memset(layer->A_o, 0, size_A);

        layer->B_q = (float*)malloc(size_B); memset(layer->B_q, 0, size_B);
        layer->B_k = (float*)malloc(size_B); memset(layer->B_k, 0, size_B);
        layer->B_v = (float*)malloc(size_B); memset(layer->B_v, 0, size_B);
        layer->B_o = (float*)malloc(size_B); memset(layer->B_o, 0, size_B);

        layer->grad_A_q = (float*)malloc(size_A); memset(layer->grad_A_q, 0, size_A);
        layer->grad_B_q = (float*)malloc(size_B); memset(layer->grad_B_q, 0, size_B);
        layer->grad_A_k = (float*)malloc(size_A); memset(layer->grad_A_k, 0, size_A);
        layer->grad_B_k = (float*)malloc(size_B); memset(layer->grad_B_k, 0, size_B);
        layer->grad_A_v = (float*)malloc(size_A); memset(layer->grad_A_v, 0, size_A);
        layer->grad_B_v = (float*)malloc(size_B); memset(layer->grad_B_v, 0, size_B);
        layer->grad_A_o = (float*)malloc(size_A); memset(layer->grad_A_o, 0, size_A);
        layer->grad_B_o = (float*)malloc(size_B); memset(layer->grad_B_o, 0, size_B);

        layer->m_A_q = (float*)malloc(size_A); memset(layer->m_A_q, 0, size_A);
        layer->v_A_q = (float*)malloc(size_A); memset(layer->v_A_q, 0, size_A);
        layer->m_B_q = (float*)malloc(size_B); memset(layer->m_B_q, 0, size_B);
        layer->v_B_q = (float*)malloc(size_B); memset(layer->v_B_q, 0, size_B);
        layer->m_A_k = (float*)malloc(size_A); memset(layer->m_A_k, 0, size_A);
        layer->v_A_k = (float*)malloc(size_A); memset(layer->v_A_k, 0, size_A);
        layer->m_B_k = (float*)malloc(size_B); memset(layer->m_B_k, 0, size_B);
        layer->v_B_k = (float*)malloc(size_B); memset(layer->v_B_k, 0, size_B);
        layer->m_A_v = (float*)malloc(size_A); memset(layer->m_A_v, 0, size_A);
        layer->v_A_v = (float*)malloc(size_A); memset(layer->v_A_v, 0, size_A);
        layer->m_B_v = (float*)malloc(size_B); memset(layer->m_B_v, 0, size_B);
        layer->v_B_v = (float*)malloc(size_B); memset(layer->v_B_v, 0, size_B);
        layer->m_A_o = (float*)malloc(size_A); memset(layer->m_A_o, 0, size_A);
        layer->v_A_o = (float*)malloc(size_A); memset(layer->v_A_o, 0, size_A);
        layer->m_B_o = (float*)malloc(size_B); memset(layer->m_B_o, 0, size_B);
        layer->v_B_o = (float*)malloc(size_B); memset(layer->v_B_o, 0, size_B);

        if ((i + 1) % 10 == 0 || i == model->n_layers - 1) {
            printf("  Allocated layer %d/%d\n", i + 1, model->n_layers);
        }
    }

    printf("Allocating LM head LoRA host memory...\n");
    int d_model = model->lora_layers[0].d_model;
    int rank = model->lora_layers[0].rank;
    int vocab_size = model->vocab_size;

    size_t head_size_A = (size_t)rank * d_model * sizeof(float);
    size_t head_size_B = (size_t)vocab_size * rank * sizeof(float);

    model->head_A = (float*)malloc(head_size_A); memset(model->head_A, 0, head_size_A);
    model->head_B = (float*)malloc(head_size_B); memset(model->head_B, 0, head_size_B);
    model->head_grad_A = (float*)malloc(head_size_A); memset(model->head_grad_A, 0, head_size_A);
    model->head_grad_B = (float*)malloc(head_size_B); memset(model->head_grad_B, 0, head_size_B);
    model->head_m_A = (float*)malloc(head_size_A); memset(model->head_m_A, 0, head_size_A);
    model->head_m_B = (float*)malloc(head_size_B); memset(model->head_m_B, 0, head_size_B);
    model->head_v_A = (float*)malloc(head_size_A); memset(model->head_v_A, 0, head_size_A);
    model->head_v_B = (float*)malloc(head_size_B); memset(model->head_v_B, 0, head_size_B);

    size_t total_bytes = 0;
    for (int i = 0; i < model->n_layers; i++) {
        struct llama_lora_layer * layer = &model->lora_layers[i];
        size_t size_A = layer->rank * layer->d_model * sizeof(float);
        size_t size_B = layer->d_model * layer->rank * sizeof(float);
        total_bytes += (size_A + size_B) * 4 * 4;
    }
    total_bytes += (head_size_A + head_size_B) * 4;

    printf("Host memory allocated successfully\n");
    printf("  Total LoRA memory: %.2f MB\n", total_bytes / (1024.0 * 1024.0));

    return true;
}
#endif

// Free
void llama_lora_free(struct llama_lora_model * model) {
    if (!model) {
        return;
    }
    
#ifdef GGML_USE_CUDA
    if (model->head_A) cudaFree(model->head_A);
    if (model->head_B) cudaFree(model->head_B);
    if (model->head_grad_A) cudaFree(model->head_grad_A);
    if (model->head_grad_B) cudaFree(model->head_grad_B);
    if (model->head_m_A) cudaFree(model->head_m_A);
    if (model->head_m_B) cudaFree(model->head_m_B);
    if (model->head_v_A) cudaFree(model->head_v_A);
    if (model->head_v_B) cudaFree(model->head_v_B);
    
    for (int i = 0; i < model->n_layers; i++) {
        struct llama_lora_layer * layer = &model->lora_layers[i];
        
        if (layer->A_q) cudaFree(layer->A_q);
        if (layer->B_q) cudaFree(layer->B_q);
        if (layer->A_k) cudaFree(layer->A_k);
        if (layer->B_k) cudaFree(layer->B_k);
        if (layer->A_v) cudaFree(layer->A_v);
        if (layer->B_v) cudaFree(layer->B_v);
        if (layer->A_o) cudaFree(layer->A_o);
        if (layer->B_o) cudaFree(layer->B_o);
        
        if (layer->grad_A_q) cudaFree(layer->grad_A_q);
        if (layer->grad_B_q) cudaFree(layer->grad_B_q);
        if (layer->grad_A_k) cudaFree(layer->grad_A_k);
        if (layer->grad_B_k) cudaFree(layer->grad_B_k);
        if (layer->grad_A_v) cudaFree(layer->grad_A_v);
        if (layer->grad_B_v) cudaFree(layer->grad_B_v);
        if (layer->grad_A_o) cudaFree(layer->grad_A_o);
        if (layer->grad_B_o) cudaFree(layer->grad_B_o);
        
        if (layer->m_A_q) cudaFree(layer->m_A_q);
        if (layer->v_A_q) cudaFree(layer->v_A_q);
        if (layer->m_B_q) cudaFree(layer->m_B_q);
        if (layer->v_B_q) cudaFree(layer->v_B_q);
        if (layer->m_A_k) cudaFree(layer->m_A_k);
        if (layer->v_A_k) cudaFree(layer->v_A_k);
        if (layer->m_B_k) cudaFree(layer->m_B_k);
        if (layer->v_B_k) cudaFree(layer->v_B_k);
        if (layer->m_A_v) cudaFree(layer->m_A_v);
        if (layer->v_A_v) cudaFree(layer->v_A_v);
        if (layer->m_B_v) cudaFree(layer->m_B_v);
        if (layer->v_B_v) cudaFree(layer->v_B_v);
        if (layer->m_A_o) cudaFree(layer->m_A_o);
        if (layer->v_A_o) cudaFree(layer->v_A_o);
        if (layer->m_B_o) cudaFree(layer->m_B_o);
        if (layer->v_B_o) cudaFree(layer->v_B_o);
    }
#else
    if (model->head_A) free(model->head_A);
    if (model->head_B) free(model->head_B);
    if (model->head_grad_A) free(model->head_grad_A);
    if (model->head_grad_B) free(model->head_grad_B);
    if (model->head_m_A) free(model->head_m_A);
    if (model->head_m_B) free(model->head_m_B);
    if (model->head_v_A) free(model->head_v_A);
    if (model->head_v_B) free(model->head_v_B);

    for (int i = 0; i < model->n_layers; i++) {
        struct llama_lora_layer * layer = &model->lora_layers[i];

        if (layer->A_q) free(layer->A_q);
        if (layer->B_q) free(layer->B_q);
        if (layer->A_k) free(layer->A_k);
        if (layer->B_k) free(layer->B_k);
        if (layer->A_v) free(layer->A_v);
        if (layer->B_v) free(layer->B_v);
        if (layer->A_o) free(layer->A_o);
        if (layer->B_o) free(layer->B_o);

        if (layer->grad_A_q) free(layer->grad_A_q);
        if (layer->grad_B_q) free(layer->grad_B_q);
        if (layer->grad_A_k) free(layer->grad_A_k);
        if (layer->grad_B_k) free(layer->grad_B_k);
        if (layer->grad_A_v) free(layer->grad_A_v);
        if (layer->grad_B_v) free(layer->grad_B_v);
        if (layer->grad_A_o) free(layer->grad_A_o);
        if (layer->grad_B_o) free(layer->grad_B_o);

        if (layer->m_A_q) free(layer->m_A_q);
        if (layer->v_A_q) free(layer->v_A_q);
        if (layer->m_B_q) free(layer->m_B_q);
        if (layer->v_B_q) free(layer->v_B_q);
        if (layer->m_A_k) free(layer->m_A_k);
        if (layer->v_A_k) free(layer->v_A_k);
        if (layer->m_B_k) free(layer->m_B_k);
        if (layer->v_B_k) free(layer->v_B_k);
        if (layer->m_A_v) free(layer->m_A_v);
        if (layer->v_A_v) free(layer->v_A_v);
        if (layer->m_B_v) free(layer->m_B_v);
        if (layer->v_B_v) free(layer->v_B_v);
        if (layer->m_A_o) free(layer->m_A_o);
        if (layer->v_A_o) free(layer->v_A_o);
        if (layer->m_B_o) free(layer->m_B_o);
        if (layer->v_B_o) free(layer->v_B_o);
    }
#endif
    
    if (model->lora_layers) {
        free(model->lora_layers);
    }
    
    free(model);
    printf("LoRA model freed\n");
}

// Save/load placeholders
bool llama_lora_save(
    const struct llama_lora_model * model,
    const char * filename
) {
    fprintf(stderr, "Error: llama_lora_save not implemented yet\n");
    return false;
}

struct llama_lora_model * llama_lora_load(
    struct llama_model * base_model,
    const char * filename
) {
    fprintf(stderr, "Error: llama_lora_load not implemented yet\n");
    return NULL;
}
