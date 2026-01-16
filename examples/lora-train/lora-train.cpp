#include "common.h"
#include "llama.h"
#include "llama-lora.h"

#include <vector>
#include <string>
#include <fstream>
#include <iostream>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <algorithm>
#include <random>
#ifdef GGML_CUDA
#include <cuda_runtime.h>
#endif

#include <cstring>

#include <sstream>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <io.h>
#include <stdio.h>
#define portable_rename(old, new) (_unlink(new), rename(old, new))
#else
#include <unistd.h>
#define portable_rename(old, new) rename(old, new)
#endif

struct TrainingExample {
    std::string text;
};

struct LoRAFileHeader {
    uint32_t magic;          // 0x4C4F5241 ("LORA")
    uint32_t version;        // version
    char architecture[32];   // architecture
    uint32_t n_layer;
    uint32_t d_model;
    uint32_t vocab_size;
    uint32_t rank;
    float alpha;
    char layout[16];
    char dtype[16];
    uint32_t has_lm_head;
    uint32_t has_layers;
    uint32_t reserved[8];
};

static size_t lora_layer_payload_floats(uint32_t n_layer, uint32_t d_model, uint32_t rank) {
    // For each layer: (A_q,B_q,A_k,B_k,A_v,B_v,A_o,B_o)
    // A_*: rank x d_model
    // B_*: d_model x rank
    const size_t size_A = (size_t) rank * (size_t) d_model;
    const size_t size_B = (size_t) d_model * (size_t) rank;
    const size_t per_layer = 4 * (size_A + size_B);
    return (size_t) n_layer * per_layer;
}

static void usage(const char * argv0) {
    fprintf(stderr, "Usage:\n");
    fprintf(stderr, "  Train: %s <model_path> <data_path> [output_path] [options]\n", argv0);
    fprintf(stderr, "  Load:  %s <model_path> --load <lora_path> [--prompt \"text\"] [options]\n", argv0);
    fprintf(stderr, "\nTraining options:\n");
    fprintf(stderr, "  --rank <int>           LoRA rank (default: 8)\n");
    fprintf(stderr, "  --alpha <float>        LoRA alpha (default: 8.0)\n");
    fprintf(stderr, "  --lr <float>           Learning rate (default: 5e-4)\n");
    fprintf(stderr, "  --epochs <int>         Number of epochs (default: 3)\n");
    fprintf(stderr, "  --weight-decay <float> Weight decay (default: 0.01)\n");
    fprintf(stderr, "  --beta1 <float>        AdamW beta1 (default: 0.9)\n");
    fprintf(stderr, "  --beta2 <float>        AdamW beta2 (default: 0.999)\n");
    fprintf(stderr, "  --init-from <path>     Initialize from existing weights\n");
    fprintf(stderr, "  --save-layers          Also save per-layer LoRA (q/k/v/o) weights (default: off)\n");
    fprintf(stderr, "\nLoad/inference options:\n");
    fprintf(stderr, "  --n-predict <int>      Max tokens to generate (default: 50)\n");
    fprintf(stderr, "  --stop <text>          Stop when this substring appears in output (default: \\\"\\n###\\\")\n");
}

std::vector<TrainingExample> load_training_data(const char * filename) {
    std::vector<TrainingExample> examples;
    std::ifstream file(filename);
    
    if (!file.is_open()) {
        fprintf(stderr, "Error: Could not open file %s\n", filename);
        return examples;
    }
    
    std::string line;
    while (std::getline(file, line)) {
        size_t text_start = line.find("\"text\": \"");
        if (text_start == std::string::npos) continue;
        
        text_start += 9;
        size_t text_end = line.rfind("\"}");
        if (text_end == std::string::npos) continue;
        
        std::string text = line.substr(text_start, text_end - text_start);
        size_t pos = 0;
        while ((pos = text.find("\\n", pos)) != std::string::npos) {
            text.replace(pos, 2, "\n");
            pos += 1;
        }
        
        examples.push_back({text});
    }
    
    file.close();
    printf("Loaded %zu training examples\n", examples.size());
    return examples;
}

bool load_lora_weights(
    const char * path,
    struct llama_lora_model * lora_model,
    const struct llama_model * model,
    int expected_rank,
    float expected_alpha
) {
    printf("\n=== Loading LoRA Weights ===");
    printf("\nStep 1: Opening file...\n");
    
    std::ifstream file(path, std::ios::binary);
    if (!file.is_open()) {
        fprintf(stderr, "Error: Failed to open file: %s\n", path);
        return false;
    }
    
    file.seekg(0, std::ios::end);
    size_t file_size = file.tellg();
    file.seekg(0, std::ios::beg);
    printf("  File size: %.2f MB\n", file_size / (1024.0f * 1024.0f));
    
    if (file_size < sizeof(LoRAFileHeader)) {
        fprintf(stderr, "Error: File too small (expected at least %zu bytes, got %zu)\n", 
                sizeof(LoRAFileHeader), file_size);
        return false;
    }
    
    printf("Step 2: Reading header...\n");
    LoRAFileHeader header;
    file.read(reinterpret_cast<char*>(&header), sizeof(header));
    if (!file.good()) {
        fprintf(stderr, "Error: Failed to read header\n");
        return false;
    }
    
    printf("Step 3: Validating header...\n");
    
    if (header.magic != 0x4C4F5241) {
        fprintf(stderr, "Error: Invalid magic number: 0x%08X (expected 0x4C4F5241)\n", header.magic);
        return false;
    }
    printf("  Magic: 0x%08X ?\n", header.magic);
    
    if (header.version != 1 && header.version != 2) {
        fprintf(stderr, "Error: Unsupported version: %u (expected 1 or 2)\n", header.version);
        return false;
    }
    printf("  Version: %u ?\n", header.version);
    
    char arch_buf[64] = "unknown";
    llama_model_meta_val_str(model, "general.architecture", arch_buf, sizeof(arch_buf));
    if (std::strcmp(header.architecture, arch_buf) != 0) {
        fprintf(stderr, "Warning: Architecture mismatch: file has '%s', model has '%s'\n", 
                header.architecture, arch_buf);
        fprintf(stderr, "         Proceeding anyway, but results may be incorrect.\n");
    }
    printf("  Architecture: %s ?\n", header.architecture);
    
    const llama_vocab* vocab = llama_model_get_vocab(model);
    int model_n_layers = llama_model_n_layer(model);
    int model_d_model = llama_model_n_embd(model);
    int model_vocab_size = llama_vocab_n_tokens(vocab);
    
    if (header.n_layer != (uint32_t)model_n_layers || 
        header.d_model != (uint32_t)model_d_model ||
        header.vocab_size != (uint32_t)model_vocab_size) {
        fprintf(stderr, "Error: Dimension mismatch:\n");
        fprintf(stderr, "  File:  n_layer=%u, d_model=%u, vocab_size=%u\n", 
                header.n_layer, header.d_model, header.vocab_size);
        fprintf(stderr, "  Model: n_layer=%d, d_model=%d, vocab_size=%d\n", 
                model_n_layers, model_d_model, model_vocab_size);
        return false;
    }
    printf("  Dimensions: n_layer=%u, d_model=%u, vocab_size=%u ?\n", 
           header.n_layer, header.d_model, header.vocab_size);
    
    if (header.rank != (uint32_t)expected_rank) {
        fprintf(stderr, "Error: Rank mismatch: file has %u, expected %d\n", 
                header.rank, expected_rank);
        return false;
    }
    printf("  Rank: %u, Alpha: %.2f ?\n", header.rank, header.alpha);
    
    if (std::strcmp(header.layout, "row-major") != 0) {
        fprintf(stderr, "Error: Unsupported layout: '%s' (expected 'row-major')\n", header.layout);
        return false;
    }
    printf("  Layout: %s ?\n", header.layout);
    
    if (std::strcmp(header.dtype, "float32") != 0) {
        fprintf(stderr, "Error: Unsupported dtype: '%s' (expected 'float32')\n", header.dtype);
        return false;
    }
    printf("  Dtype: %s ?\n", header.dtype);
    
    if (!header.has_lm_head) {
        fprintf(stderr, "Error: File does not contain LM head weights\n");
        return false;
    }
    printf("  Has LM head: yes ?\n");
    printf("  Has layers: %s ?\n", header.has_layers ? "yes" : "no");
    
    printf("\nStep 4: Validating payload size...\n");
    
    const size_t size_A = (size_t)header.rank * (size_t)header.d_model;
    const size_t size_B = (size_t)header.vocab_size * (size_t)header.rank;
    size_t expected_payload_bytes = size_A * sizeof(float) + size_B * sizeof(float);
    if (header.version >= 2 && header.has_layers) {
        const size_t layer_floats = lora_layer_payload_floats(header.n_layer, header.d_model, header.rank);
        expected_payload_bytes += layer_floats * sizeof(float);
    }
    const size_t expected_total = sizeof(LoRAFileHeader) + expected_payload_bytes;
    
        printf("  Expected: header(%zu) + payload(%zu) = %zu bytes\n", 
            sizeof(LoRAFileHeader), expected_payload_bytes, expected_total);
    
    if (file_size != expected_total) {
        fprintf(stderr, "Error: File size mismatch: got %zu bytes, expected %zu bytes\n", 
                file_size, expected_total);
        return false;
    }
    printf("  File size validated ?\n");
    
    printf("\nStep 5: Reading weights from file...\n");
    
    printf("\nStep 5: Reading weights from file and copying to model...\n");

    if (lora_model->head_A == nullptr || lora_model->head_B == nullptr) {
        fprintf(stderr, "Error: head_A/head_B pointers are NULL\n");
        return false;
    }

#ifdef GGML_CUDA
    std::vector<float> tmp;
    tmp.resize(std::max(size_A, size_B));

    file.read(reinterpret_cast<char*>(tmp.data()), size_A * sizeof(float));
    if (!file.good()) {
        fprintf(stderr, "Error: Failed to read head_A weights\n");
        return false;
    }
    cudaError_t err = cudaMemcpy(lora_model->head_A, tmp.data(), size_A * sizeof(float), cudaMemcpyHostToDevice);
    if (err != cudaSuccess) {
        fprintf(stderr, "Error: cudaMemcpy failed for head_A: %s\n", cudaGetErrorString(err));
        return false;
    }
    printf("  head_A loaded: [%u x %u] (%.2f MB) ?\n",
           header.rank, header.d_model, size_A * sizeof(float) / (1024.0f * 1024.0f));

    file.read(reinterpret_cast<char*>(tmp.data()), size_B * sizeof(float));
    if (!file.good()) {
        fprintf(stderr, "Error: Failed to read head_B weights\n");
        return false;
    }
    err = cudaMemcpy(lora_model->head_B, tmp.data(), size_B * sizeof(float), cudaMemcpyHostToDevice);
    if (err != cudaSuccess) {
        fprintf(stderr, "Error: cudaMemcpy failed for head_B: %s\n", cudaGetErrorString(err));
        return false;
    }
    printf("  head_B loaded: [%u x %u] (%.2f MB) ?\n",
           header.vocab_size, header.rank, size_B * sizeof(float) / (1024.0f * 1024.0f));

    if (header.version >= 2 && header.has_layers) {
        const size_t size_A_layer = (size_t)header.rank * (size_t)header.d_model;
        const size_t size_B_layer = (size_t)header.d_model * (size_t)header.rank;
        tmp.resize(std::max(size_A_layer, size_B_layer));

        for (uint32_t li = 0; li < header.n_layer; ++li) {
            llama_lora_layer * layer = &lora_model->lora_layers[li];

            const struct {
                float ** A;
                float ** B;
                const char * name;
            } mats[4] = {
                { &layer->A_q, &layer->B_q, "q" },
                { &layer->A_k, &layer->B_k, "k" },
                { &layer->A_v, &layer->B_v, "v" },
                { &layer->A_o, &layer->B_o, "o" },
            };

            for (int mi = 0; mi < 4; ++mi) {
                file.read(reinterpret_cast<char*>(tmp.data()), size_A_layer * sizeof(float));
                if (!file.good()) {
                    fprintf(stderr, "Error: Failed to read layer %u A_%s\n", li, mats[mi].name);
                    return false;
                }
                err = cudaMemcpy(*mats[mi].A, tmp.data(), size_A_layer * sizeof(float), cudaMemcpyHostToDevice);
                if (err != cudaSuccess) {
                    fprintf(stderr, "Error: cudaMemcpy failed for layer %u A_%s: %s\n", li, mats[mi].name, cudaGetErrorString(err));
                    return false;
                }

                file.read(reinterpret_cast<char*>(tmp.data()), size_B_layer * sizeof(float));
                if (!file.good()) {
                    fprintf(stderr, "Error: Failed to read layer %u B_%s\n", li, mats[mi].name);
                    return false;
                }
                err = cudaMemcpy(*mats[mi].B, tmp.data(), size_B_layer * sizeof(float), cudaMemcpyHostToDevice);
                if (err != cudaSuccess) {
                    fprintf(stderr, "Error: cudaMemcpy failed for layer %u B_%s: %s\n", li, mats[mi].name, cudaGetErrorString(err));
                    return false;
                }
            }

            if ((li + 1) % 10 == 0 || li + 1 == header.n_layer) {
                printf("  layers loaded: %u/%u ?\n", li + 1, header.n_layer);
            }
        }
    }

    err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        fprintf(stderr, "Error: cudaDeviceSynchronize failed: %s\n", cudaGetErrorString(err));
        return false;
    }
    printf("  GPU transfer synchronized ?\n");
#else
    file.read(reinterpret_cast<char*>(lora_model->head_A), size_A * sizeof(float));
    if (!file.good()) {
        fprintf(stderr, "Error: Failed to read head_A weights\n");
        return false;
    }
    printf("  head_A loaded: [%u x %u] (%.2f MB) ?\n",
           header.rank, header.d_model, size_A * sizeof(float) / (1024.0f * 1024.0f));

    file.read(reinterpret_cast<char*>(lora_model->head_B), size_B * sizeof(float));
    if (!file.good()) {
        fprintf(stderr, "Error: Failed to read head_B weights\n");
        return false;
    }
    printf("  head_B loaded: [%u x %u] (%.2f MB) ?\n",
           header.vocab_size, header.rank, size_B * sizeof(float) / (1024.0f * 1024.0f));

    if (header.version >= 2 && header.has_layers) {
        const size_t size_A_layer = (size_t)header.rank * (size_t)header.d_model;
        const size_t size_B_layer = (size_t)header.d_model * (size_t)header.rank;
        for (uint32_t li = 0; li < header.n_layer; ++li) {
            llama_lora_layer * layer = &lora_model->lora_layers[li];

            const struct {
                float * A;
                float * B;
                const char * name;
            } mats[4] = {
                { layer->A_q, layer->B_q, "q" },
                { layer->A_k, layer->B_k, "k" },
                { layer->A_v, layer->B_v, "v" },
                { layer->A_o, layer->B_o, "o" },
            };

            for (int mi = 0; mi < 4; ++mi) {
                file.read(reinterpret_cast<char*>(mats[mi].A), size_A_layer * sizeof(float));
                if (!file.good()) {
                    fprintf(stderr, "Error: Failed to read layer %u A_%s\n", li, mats[mi].name);
                    return false;
                }
                file.read(reinterpret_cast<char*>(mats[mi].B), size_B_layer * sizeof(float));
                if (!file.good()) {
                    fprintf(stderr, "Error: Failed to read layer %u B_%s\n", li, mats[mi].name);
                    return false;
                }
            }

            if ((li + 1) % 10 == 0 || li + 1 == header.n_layer) {
                printf("  layers loaded: %u/%u ?\n", li + 1, header.n_layer);
            }
        }
    }
#endif

    file.close();
    
    printf("\nStep 7: Updating model parameters...\n");
    
    float loaded_alpha = header.alpha;
    float loaded_scale = loaded_alpha / (float)header.rank;
    printf("  Alpha: %.2f (scale: %.4f) ?\n", loaded_alpha, loaded_scale);
    
    llama_lora_zero_grads(lora_model);
    printf("  Gradients zeroed ?\n");
    
    const size_t base_floats = size_A + size_B;
    size_t total_floats = base_floats;
    if (header.version >= 2 && header.has_layers) {
        total_floats += lora_layer_payload_floats(header.n_layer, header.d_model, header.rank);
    }

    printf("\n=== LoRA weights loaded successfully ===");
    printf("\n  Total size: %.2f MB\n", total_floats * sizeof(float) / (1024.0f * 1024.0f));
    printf("  Scale factor (alpha/rank): %.4f\n\n", header.alpha / header.rank);
    
    return true;
}

void test_inference(
    struct llama_context * ctx,
    struct llama_model * model,
    struct llama_lora_model * lora_model,
    const char * prompt_text,
    int n_predict = 50,
    const char * stop = "\n###"
) {
    printf("\n=== Inference Test ===");
    printf("\nPrompt: %s\n", prompt_text);
    printf("Output: ");
    fflush(stdout);

    const int n_embd = llama_model_n_embd(model);

    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int vocab_size = llama_vocab_n_tokens(vocab);

    const bool has_head_lora =
        lora_model != nullptr &&
        lora_model->head_A != nullptr &&
        lora_model->head_B != nullptr &&
        lora_model->lora_layers != nullptr &&
        lora_model->lora_layers[0].rank > 0;

    const int rank = has_head_lora ? lora_model->lora_layers[0].rank : 0;
    const float scale = has_head_lora ? (lora_model->lora_layers[0].alpha / (float) rank) : 0.0f;

#ifdef GGML_CUDA
    float * d_hidden = nullptr;
    float * d_logits = nullptr;
    std::vector<float> h_logits;

    if (has_head_lora) {
        h_logits.resize((size_t) vocab_size);
        cudaMalloc((void **) &d_hidden, (size_t) n_embd * sizeof(float));
        cudaMalloc((void **) &d_logits,  (size_t) vocab_size * sizeof(float));
    }
#else
    std::vector<float> tmp_hidden;
    std::vector<float> tmp_logits;
    if (has_head_lora) {
        tmp_hidden.resize((size_t) n_embd);
        tmp_logits.resize((size_t) vocab_size);
    }
#endif
    std::vector<llama_token> tokens;
    tokens.resize(strlen(prompt_text) + 16);
    int n_tokens = llama_tokenize(
        vocab, prompt_text, strlen(prompt_text),
        tokens.data(), tokens.size(),
        true, false
    );
    if (n_tokens < 0) {
        n_tokens = -n_tokens;
        tokens.resize(n_tokens);
        n_tokens = llama_tokenize(
            vocab, prompt_text, strlen(prompt_text),
            tokens.data(), tokens.size(),
            true, false
        );
    }
    tokens.resize(n_tokens);

    llama_memory_t mem = llama_get_memory(ctx);
    llama_memory_clear(mem, false);

    if (llama_decode(ctx, llama_batch_get_one(tokens.data(), n_tokens)) != 0) {
        fprintf(stderr, "Warning: llama_decode failed for prompt\n");
        printf("\n\n");
#ifdef GGML_CUDA
        if (d_hidden) cudaFree(d_hidden);
        if (d_logits) cudaFree(d_logits);
#endif
        return;
    }

    std::string out;

    for (int i = 0; i < n_predict; i++) {
        const float * base_logits = llama_get_logits_ith(ctx, -1);

        llama_token next_token = 0;
        float max_logit = -INFINITY;

        if (has_head_lora) {
            const float * hidden = llama_get_embeddings_ith(ctx, -1);
            if (hidden == nullptr) {
                fprintf(stderr, "Warning: embeddings not available; falling back to base logits\n");
            } else {
#ifdef GGML_CUDA
                cudaMemcpy(d_hidden, hidden, (size_t) n_embd * sizeof(float), cudaMemcpyHostToDevice);
                cudaMemcpy(d_logits,  base_logits, (size_t) vocab_size * sizeof(float), cudaMemcpyHostToDevice);

                llama_lora_forward_head(
                    d_hidden, lora_model->head_A, lora_model->head_B,
                    d_logits, d_logits,
                    1, n_embd, rank, vocab_size,
                    scale, 0
                );

                cudaMemcpy(h_logits.data(), d_logits, (size_t) vocab_size * sizeof(float), cudaMemcpyDeviceToHost);

                for (int j = 0; j < vocab_size; j++) {
                    const float v = h_logits[(size_t) j];
                    if (v > max_logit) {
                        max_logit = v;
                        next_token = j;
                    }
                }
#else
                memcpy(tmp_hidden.data(), hidden, (size_t) n_embd * sizeof(float));
                memcpy(tmp_logits.data(), base_logits, (size_t) vocab_size * sizeof(float));

                llama_lora_forward_head(
                    tmp_hidden.data(), lora_model->head_A, lora_model->head_B,
                    tmp_logits.data(), tmp_logits.data(),
                    1, n_embd, rank, vocab_size,
                    scale, 0
                );

                for (int j = 0; j < vocab_size; j++) {
                    const float v = tmp_logits[(size_t) j];
                    if (v > max_logit) {
                        max_logit = v;
                        next_token = j;
                    }
                }
#endif
            }
        }

        if (!has_head_lora || max_logit == -INFINITY) {
            for (int j = 0; j < vocab_size; j++) {
                const float v = base_logits[j];
                if (v > max_logit) {
                    max_logit = v;
                    next_token = j;
                }
            }
        }

        if (next_token == llama_vocab_eos(vocab)) {
            break;
        }

        char buf[256];
        int n = llama_token_to_piece(vocab, next_token, buf, sizeof(buf), 0, false);
        if (n > 0) {
            out.append(buf, buf + n);
            if (stop != nullptr && stop[0] != '\0') {
                const std::string stop_str(stop);
                const size_t pos = out.find(stop_str);
                // If the model starts by emitting the stop marker (e.g. "\n###"),
                // don't treat that as a reason to stop; otherwise we can end up with empty output.
                if (pos != std::string::npos && pos > 0) {
                    out.erase(pos);
                    break;
                }
            }
        }

        if (llama_decode(ctx, llama_batch_get_one(&next_token, 1)) != 0) {
            fprintf(stderr, "Warning: llama_decode failed during generation\n");
            break;
        }
    }

    printf("%s\n\n", out.c_str());

#ifdef GGML_CUDA
    if (d_hidden) cudaFree(d_hidden);
    if (d_logits) cudaFree(d_logits);
#endif
}

static int main_impl(int argc, char ** argv) {
#ifdef _WIN32
    // Avoid mojibake when printing UTF-8 token pieces on Windows consoles.
    SetConsoleCP(CP_UTF8);
    SetConsoleOutputCP(CP_UTF8);
#endif

    if (argc < 3) {
        usage(argv[0]);
        return 1;
    }

    const char * model_path = argv[1];
    const char * data_path = nullptr;
    const char * output_path = "lora_weights.bin";
    const char * load_path = nullptr;
    const char * init_from_path = nullptr;
    const char * prompt = "Once upon a time";
    const char * stop = "\n###";
    bool load_mode = false;
    bool save_layers = false;

    int n_predict = 50;

    int rank = 8;
    float alpha = 8.0f;
    float learning_rate = 5e-4f;
    int n_epochs = 3;
    float weight_decay = 0.01f;
    float beta1 = 0.9f;
    float beta2 = 0.999f;

    for (int i = 2; i < argc; i++) {
        if (std::strcmp(argv[i], "--load") == 0 && i + 1 < argc) {
            load_mode = true;
            load_path = argv[++i];
        } else if (std::strcmp(argv[i], "--init-from") == 0 && i + 1 < argc) {
            init_from_path = argv[++i];
        } else if (std::strcmp(argv[i], "--prompt") == 0 && i + 1 < argc) {
            prompt = argv[++i];
        } else if (std::strcmp(argv[i], "--stop") == 0 && i + 1 < argc) {
            stop = argv[++i];
        } else if (std::strcmp(argv[i], "--save-layers") == 0) {
            save_layers = true;
        } else if (std::strcmp(argv[i], "--n-predict") == 0 && i + 1 < argc) {
            n_predict = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--rank") == 0 && i + 1 < argc) {
            rank = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--alpha") == 0 && i + 1 < argc) {
            alpha = std::atof(argv[++i]);
        } else if (std::strcmp(argv[i], "--lr") == 0 && i + 1 < argc) {
            learning_rate = std::atof(argv[++i]);
        } else if (std::strcmp(argv[i], "--epochs") == 0 && i + 1 < argc) {
            n_epochs = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--weight-decay") == 0 && i + 1 < argc) {
            weight_decay = std::atof(argv[++i]);
        } else if (std::strcmp(argv[i], "--beta1") == 0 && i + 1 < argc) {
            beta1 = std::atof(argv[++i]);
        } else if (std::strcmp(argv[i], "--beta2") == 0 && i + 1 < argc) {
            beta2 = std::atof(argv[++i]);
        } else if (!load_mode && data_path == nullptr) {
            data_path = argv[i];
        } else if (!load_mode && output_path == std::string("lora_weights.bin")) {
            output_path = argv[i];
        }
    }

    if (!load_mode && data_path == nullptr) {
        fprintf(stderr, "Error: Training mode requires data_path\n");
        return 1;
    }
    if (load_mode && load_path == nullptr) {
        fprintf(stderr, "Error: Load mode requires --load <lora_path>\n");
        return 1;
    }

    printf("=== LoRA Training ===\n\n");

    if (!load_mode) {
        printf("Training parameters:\n");
        printf("  Rank: %d\n", rank);
        printf("  Alpha: %.2f\n", alpha);
        printf("  Learning rate: %.2e\n", learning_rate);
        printf("  Epochs: %d\n", n_epochs);
        printf("  Weight decay: %.4f\n", weight_decay);
        printf("  Beta1: %.3f, Beta2: %.3f\n", beta1, beta2);
        printf("  Save layers: %s\n", save_layers ? "yes" : "no");
        if (init_from_path) {
            printf("  Initialize from: %s\n", init_from_path);
        }
        printf("\n");
    }

    printf("Step 1: Initializing GGML backend...\n");
    ggml_backend_load_all();

    printf("Step 2: Loading model...\n");
    llama_model_params model_params = llama_model_default_params();
#ifdef GGML_CUDA
    model_params.n_gpu_layers = 99;
#else
    model_params.n_gpu_layers = 0;
#endif

    struct llama_model * model = llama_model_load_from_file(model_path, model_params);
    if (!model) {
        fprintf(stderr, "Error: Failed to load model from %s\n", model_path);
        return 1;
    }

    int n_layer = llama_model_n_layer(model);
    int n_embd = llama_model_n_embd(model);
    printf("Model loaded: %d layers, %d hidden size\n\n", n_layer, n_embd);

    printf("Step 3: Initializing LoRA model...\n");

    struct llama_lora_model * lora_model = llama_lora_init(model, rank, alpha, learning_rate);
    if (!lora_model) {
        fprintf(stderr, "Error: Failed to initialize LoRA model\n");
        llama_model_free(model);
        return 1;
    }
    printf("LoRA model initialized: rank=%d, alpha=%.1f\n\n", rank, alpha);

    printf("Step 4: Allocating LoRA memory...\n");
    if (!llama_lora_alloc_cuda(lora_model)) {
        fprintf(stderr, "Error: Failed to allocate LoRA memory\n");
        llama_lora_free(lora_model);
        llama_model_free(model);
        return 1;
    }
    printf("LoRA memory allocated successfully\n\n");

#ifdef GGML_CUDA
    printf("Step 5: Initializing cuBLAS...\n");
    llama_lora_cublas_init();
    printf("cuBLAS handle initialized\n");
    printf("cuRAND generator initialized\n\n");
#else
    printf("Step 5: CPU mode (no cuBLAS)\n\n");
#endif

    if (!load_mode) {
        if (init_from_path) {
            printf("Step 6: Loading LoRA weights from %s...\n", init_from_path);
            if (!load_lora_weights(init_from_path, lora_model, model, rank, alpha)) {
                fprintf(stderr, "Error: Failed to load LoRA weights from %s\n", init_from_path);
                llama_lora_free(lora_model);
                llama_model_free(model);
                return 1;
            }
            printf("LoRA weights loaded successfully\n");
            printf("Note: AdamW optimizer state will be reset (momentum/velocity = 0)\n\n");
        } else {
            printf("Step 6: Initializing LoRA weights...\n");
            llama_lora_init_weights(lora_model, 42);
            printf("LoRA weights initialized successfully\n\n");
        }
    } else {
        printf("Step 6: Loading LoRA weights from %s...\n", load_path);

        llama_context_params ctx_params = llama_context_default_params();
        ctx_params.n_ctx = 2048;
        ctx_params.n_ubatch = 512;
        ctx_params.n_batch = 512;
        ctx_params.embeddings = true;

        struct llama_context * ctx = llama_new_context_with_model(model, ctx_params);
        if (!ctx) {
            fprintf(stderr, "Error: Failed to create llama context\n");
            llama_lora_free(lora_model);
            llama_model_free(model);
            return 1;
        }

        if (!load_lora_weights(load_path, lora_model, model, rank, alpha)) {
            fprintf(stderr, "Error: Failed to load LoRA weights\n");
            llama_free(ctx);
            llama_lora_free(lora_model);
            llama_model_free(model);
            return 1;
        }

        test_inference(ctx, model, lora_model, prompt, n_predict, stop);

        llama_free(ctx);
        llama_lora_free(lora_model);
        llama_model_free(model);
        printf("\n=== Done ===\n");
        return 0;
    }

    printf("Step 7: Setting AdamW parameters...\n");
    lora_model->beta1 = beta1;
    lora_model->beta2 = beta2;
    lora_model->eps = 1e-8f;
    lora_model->weight_decay = weight_decay;
    lora_model->step = 0;
    printf("AdamW parameters: beta1=%.3f, beta2=%.3f, eps=%.1e, weight_decay=%.3f\n\n",
           lora_model->beta1, lora_model->beta2, lora_model->eps, lora_model->weight_decay);

    printf("Step 8: Loading training data...\n");
    std::vector<TrainingExample> examples = load_training_data(data_path);
    if (examples.empty()) {
        fprintf(stderr, "Error: No training examples loaded\n");
        llama_lora_free(lora_model);
        llama_model_free(model);
        return 1;
    }
    printf("\n");
    
    printf("Step 8.5: Computing maximum token length...\n");
    int max_token_len = 0;
    const llama_vocab * vocab = llama_model_get_vocab(model);
    for (size_t i = 0; i < examples.size(); i++) {
        std::vector<llama_token> temp_tokens(2048);
        int nt = llama_tokenize(
            vocab,
            examples[i].text.c_str(),
            (int32_t)examples[i].text.length(),
            temp_tokens.data(),
            (int32_t)temp_tokens.size(),
            true,
            false
        );
        if (nt < 0) nt = -nt;
        max_token_len = std::max(max_token_len, nt);
    }
    max_token_len = std::min(max_token_len, 2048);
    printf("Maximum token length: %d\n", max_token_len);
    
    printf("Step 8.6: Creating llama context...\n");
    llama_context_params ctx_params = llama_context_default_params();
    ctx_params.n_ctx = 2048;
    ctx_params.n_ubatch = max_token_len;
    ctx_params.n_batch = max_token_len;
    ctx_params.embeddings = true;
    
    struct llama_context * ctx = llama_new_context_with_model(model, ctx_params);
    if (!ctx) {
        fprintf(stderr, "Error: Failed to create llama context\n");
        llama_lora_free(lora_model);
        llama_model_free(model);
        return 1;
    }
    printf("Context created\n\n");
    
    printf("Step 9: Starting training loop...\n");
    int vocab_size = llama_vocab_n_tokens(llama_model_get_vocab(model));
    float scale = alpha / (float)rank;
    
    float * d_logits = nullptr;
    float * d_grad_logits = nullptr;
    float * d_hidden = nullptr;
    float * h_logits = new float[vocab_size];

#ifdef GGML_CUDA
    cudaMalloc(&d_logits, vocab_size * sizeof(float));
    cudaMalloc(&d_grad_logits, vocab_size * sizeof(float));
    cudaMalloc(&d_hidden, n_embd * sizeof(float));
#else
    d_logits = (float*)malloc(vocab_size * sizeof(float));
    d_grad_logits = (float*)malloc(vocab_size * sizeof(float));
    d_hidden = (float*)malloc(n_embd * sizeof(float));
#endif

    std::vector<float> h_grad(vocab_size);
    
    for (int epoch = 0; epoch < n_epochs; epoch++) {
        printf("\n=== Epoch %d/%d ===\n", epoch + 1, n_epochs);
        
        float total_loss = 0.0f;
        int total_tokens = 0;
        
        for (size_t i = 0; i < examples.size(); i++) {
            const auto & example = examples[i];
            
            llama_memory_t mem = llama_get_memory(ctx);
            llama_memory_clear(mem, false);
            
            llama_lora_zero_grads(lora_model);
            
            std::vector<llama_token> tokens;
            tokens.resize(2048);
            int num_toks = llama_tokenize(
                vocab,
                example.text.c_str(),
                (int32_t)example.text.length(),
                tokens.data(),
                (int32_t)tokens.size(),
                true,
                false
            );
            if (num_toks < 0) {
                fprintf(stderr, "Error: tokenization failed (needed %d tokens)\n", -num_toks);
                continue;
            }
            tokens.resize(num_toks);
            if (tokens.size() < 2) continue;
            
            llama_batch batch = llama_batch_get_one(tokens.data(), tokens.size());
            
            if (llama_decode(ctx, batch) != 0) {
                fprintf(stderr, "Warning: llama_decode failed for example %zu\n", i + 1);
                continue;
            }
            
            float example_loss = 0.0f;
            int example_n_tokens = 0;
            
            for (int pos = 0; pos < (int)tokens.size() - 1; pos++) {
                float * base_logits_host = llama_get_logits_ith(ctx, pos);
                float * hidden_host = llama_get_embeddings_ith(ctx, pos);
                
#ifdef GGML_CUDA
                cudaMemcpy(d_hidden, hidden_host, n_embd * sizeof(float), cudaMemcpyHostToDevice);
                cudaMemcpy(d_logits, base_logits_host, vocab_size * sizeof(float), cudaMemcpyHostToDevice);
#else
                memcpy(d_hidden, hidden_host, n_embd * sizeof(float));
                memcpy(d_logits, base_logits_host, vocab_size * sizeof(float));
#endif
                
                llama_lora_forward_head(
                    d_hidden, lora_model->head_A, lora_model->head_B,
                    d_logits, d_logits,
                    1, n_embd, rank, vocab_size,
                    scale, 0
                );
                
#ifdef GGML_CUDA
                cudaMemcpy(h_logits, d_logits, vocab_size * sizeof(float), cudaMemcpyDeviceToHost);
#else
                memcpy(h_logits, d_logits, vocab_size * sizeof(float));
#endif
                
                llama_token target = tokens[pos + 1];
                
                float max_logit = h_logits[0];
                for (int k = 1; k < vocab_size; k++) {
                    if (h_logits[k] > max_logit) max_logit = h_logits[k];
                }
                
                float sum_exp = 0.0f;
                for (int k = 0; k < vocab_size; k++) {
                    sum_exp += expf(h_logits[k] - max_logit);
                }
                float log_sum_exp = max_logit + logf(sum_exp);
                
                float loss = log_sum_exp - h_logits[target];
                example_loss += loss;
                example_n_tokens++;
                
                for (int k = 0; k < vocab_size; k++) {
                    float prob = expf(h_logits[k] - log_sum_exp);
                    h_grad[k] = prob - (k == target ? 1.0f : 0.0f);
                }
#ifdef GGML_CUDA
                cudaMemcpy(d_grad_logits, h_grad.data(), vocab_size * sizeof(float), cudaMemcpyHostToDevice);
#else
                memcpy(d_grad_logits, h_grad.data(), vocab_size * sizeof(float));
#endif
                
                llama_lora_backward_head(
                    d_grad_logits, d_hidden,
                    lora_model->head_A, lora_model->head_B,
                    lora_model->head_grad_A, lora_model->head_grad_B,
                    nullptr,
                    1, n_embd, rank, vocab_size,
                    scale, 0
                );
            }
            
            llama_lora_step_adamw(lora_model, 0);
            
            if (example_n_tokens > 0) {
                float avg_token_loss = example_loss / example_n_tokens;
                total_loss += example_loss;
                total_tokens += example_n_tokens;
                
                if ((i + 1) % 5 == 0 || i == examples.size() - 1) {
                    printf("  Example %zu/%zu: loss=%.4f (%d tokens)\n", 
                           i + 1, examples.size(), avg_token_loss, example_n_tokens);
                }
            }
        }
        
        float epoch_loss = total_tokens > 0 ? total_loss / total_tokens : 0.0f;
        printf("Epoch %d completed: avg_loss=%.4f (%d tokens)\n", epoch + 1, epoch_loss, total_tokens);
    }
    
#ifdef GGML_CUDA
    cudaFree(d_logits);
    cudaFree(d_grad_logits);
    cudaFree(d_hidden);
#else
    free(d_logits);
    free(d_grad_logits);
    free(d_hidden);
#endif
    delete[] h_logits;
    
    printf("\n=== Training Completed ===\n");
    
    printf("\nStep 10: Saving LoRA weights to %s...\n", output_path);
    
#ifdef GGML_CUDA
    cudaError_t sync_err = cudaDeviceSynchronize();
    if (sync_err != cudaSuccess) {
        fprintf(stderr, "Error: cudaDeviceSynchronize failed: %s\n", cudaGetErrorString(sync_err));
    }
#else
    // CPU fallback: nothing to synchronize
#endif
    
    size_t size_A = (size_t)rank * n_embd;
    size_t size_B = (size_t)vocab_size * rank;
    
    std::vector<float> h_head_A(size_A);
    std::vector<float> h_head_B(size_B);
    
#ifdef GGML_CUDA
    cudaError_t err_A = cudaMemcpy(h_head_A.data(), lora_model->head_A, 
                                    size_A * sizeof(float), cudaMemcpyDeviceToHost);
    cudaError_t err_B = cudaMemcpy(h_head_B.data(), lora_model->head_B, 
                                    size_B * sizeof(float), cudaMemcpyDeviceToHost);

    if (err_A != cudaSuccess || err_B != cudaSuccess) {
        fprintf(stderr, "Error: Failed to copy LoRA weights from device to host\n");
        fprintf(stderr, "  head_A: %s\n", cudaGetErrorString(err_A));
        fprintf(stderr, "  head_B: %s\n", cudaGetErrorString(err_B));
    } else {
#else
    // CPU: lora_model->head_A/head_B are host pointers
    memcpy(h_head_A.data(), lora_model->head_A, size_A * sizeof(float));
    memcpy(h_head_B.data(), lora_model->head_B, size_B * sizeof(float));
    bool cpu_copy_ok = true;
    if (!cpu_copy_ok) {
        fprintf(stderr, "Error: Failed to copy LoRA weights from host\n");
    } else {
#endif
        std::string temp_path = std::string(output_path) + ".tmp";
        std::ofstream out(temp_path, std::ios::binary);
        if (!out) {
            fprintf(stderr, "Error: Could not open temporary file %s\n", temp_path.c_str());
        } else {
            LoRAFileHeader header = {};
            header.magic = 0x4C4F5241;
            header.version = 2;
            
            char arch_buf[64] = "unknown";
            llama_model_meta_val_str(model, "general.architecture", arch_buf, sizeof(arch_buf));
            strncpy(header.architecture, arch_buf, sizeof(header.architecture) - 1);
            header.architecture[sizeof(header.architecture) - 1] = '\0';
            
            header.n_layer = n_layer;
            header.d_model = n_embd;
            header.vocab_size = vocab_size;
            header.rank = rank;
            header.alpha = alpha;
            
            strncpy(header.layout, "row-major", sizeof(header.layout) - 1);
            strncpy(header.dtype, "float32", sizeof(header.dtype) - 1);
            
            header.has_lm_head = 1;
            header.has_layers = save_layers ? 1 : 0;
            
            out.write(reinterpret_cast<const char*>(&header), sizeof(header));
            out.write(reinterpret_cast<const char*>(h_head_A.data()), size_A * sizeof(float));
            out.write(reinterpret_cast<const char*>(h_head_B.data()), size_B * sizeof(float));

            if (save_layers) {
                const size_t size_A_layer = (size_t)rank * (size_t)n_embd;
                const size_t size_B_layer = (size_t)n_embd * (size_t)rank;

#ifdef GGML_CUDA
                std::vector<float> tmp;
                tmp.resize(std::max(size_A_layer, size_B_layer));

                for (int li = 0; li < n_layer; ++li) {
                    const llama_lora_layer * layer = &lora_model->lora_layers[li];
                    const struct {
                        const float * A;
                        const float * B;
                        const char * name;
                    } mats[4] = {
                        { layer->A_q, layer->B_q, "q" },
                        { layer->A_k, layer->B_k, "k" },
                        { layer->A_v, layer->B_v, "v" },
                        { layer->A_o, layer->B_o, "o" },
                    };

                    for (int mi = 0; mi < 4; ++mi) {
                        cudaError_t eA = cudaMemcpy(tmp.data(), mats[mi].A, size_A_layer * sizeof(float), cudaMemcpyDeviceToHost);
                        if (eA != cudaSuccess) {
                            fprintf(stderr, "Error: cudaMemcpy failed for layer %d A_%s: %s\n", li, mats[mi].name, cudaGetErrorString(eA));
                            out.close();
                            return 1;
                        }
                        out.write(reinterpret_cast<const char*>(tmp.data()), size_A_layer * sizeof(float));

                        cudaError_t eB = cudaMemcpy(tmp.data(), mats[mi].B, size_B_layer * sizeof(float), cudaMemcpyDeviceToHost);
                        if (eB != cudaSuccess) {
                            fprintf(stderr, "Error: cudaMemcpy failed for layer %d B_%s: %s\n", li, mats[mi].name, cudaGetErrorString(eB));
                            out.close();
                            return 1;
                        }
                        out.write(reinterpret_cast<const char*>(tmp.data()), size_B_layer * sizeof(float));
                    }

                    if ((li + 1) % 10 == 0 || li + 1 == n_layer) {
                        printf("  Saving layers: %d/%d\n", li + 1, n_layer);
                    }
                }
#else
                for (int li = 0; li < n_layer; ++li) {
                    const llama_lora_layer * layer = &lora_model->lora_layers[li];
                    const struct {
                        const float * A;
                        const float * B;
                        const char * name;
                    } mats[4] = {
                        { layer->A_q, layer->B_q, "q" },
                        { layer->A_k, layer->B_k, "k" },
                        { layer->A_v, layer->B_v, "v" },
                        { layer->A_o, layer->B_o, "o" },
                    };

                    for (int mi = 0; mi < 4; ++mi) {
                        out.write(reinterpret_cast<const char*>(mats[mi].A), size_A_layer * sizeof(float));
                        out.write(reinterpret_cast<const char*>(mats[mi].B), size_B_layer * sizeof(float));
                    }

                    if ((li + 1) % 10 == 0 || li + 1 == n_layer) {
                        printf("  Saving layers: %d/%d\n", li + 1, n_layer);
                    }
                }
#endif
            }
            
            out.flush();
            out.close();
            
            if (portable_rename(temp_path.c_str(), output_path) != 0) {
                fprintf(stderr, "Error: Failed to rename %s to %s\n", temp_path.c_str(), output_path);
            } else {
                size_t total_floats = size_A + size_B;
                if (save_layers) {
                    total_floats += lora_layer_payload_floats((uint32_t)n_layer, (uint32_t)n_embd, (uint32_t)rank);
                }
                size_t total_size_mb = total_floats * sizeof(float) / (1024 * 1024);
                printf("LoRA weights saved successfully (%.2f MB)\n", (float)total_size_mb);
                printf("  Architecture: %s\n", header.architecture);
                printf("  Version: %u\n", header.version);
                printf("  Rank: %u, Alpha: %.2f, Scale: %.4f\n", header.rank, header.alpha, header.alpha / header.rank);
                printf("  Layout: %s, Dtype: %s\n", header.layout, header.dtype);
                printf("  Has layers: %s\n", header.has_layers ? "yes" : "no");
                printf("  head_A: [%u x %u] = %zu params (%.2f MB)\n", 
                       header.rank, header.d_model, size_A, size_A * sizeof(float) / (1024.0f * 1024.0f));
                printf("  head_B: [%u x %u] = %zu params (%.2f MB)\n", 
                       header.vocab_size, header.rank, size_B, size_B * sizeof(float) / (1024.0f * 1024.0f));
            }
        }
    }
    
    printf("\nStep 11: Cleaning up...\n");
    llama_lora_free(lora_model);
    llama_free(ctx);
    llama_model_free(model);
    
    printf("\n=== Done ===\n");
    return 0;
}

#ifdef _WIN32
static std::string wide_to_utf8(const wchar_t * w) {
    if (w == nullptr) {
        return std::string();
    }

    const int required_with_null = WideCharToMultiByte(CP_UTF8, 0, w, -1, nullptr, 0, nullptr, nullptr);
    if (required_with_null <= 0) {
        return std::string();
    }

    std::string result;
    result.resize((size_t) required_with_null - 1);
    if (!result.empty()) {
        WideCharToMultiByte(CP_UTF8, 0, w, -1, result.data(), required_with_null, nullptr, nullptr);
    } else {
        // Still call once to validate conversion even for empty strings.
        char dummy[1];
        WideCharToMultiByte(CP_UTF8, 0, w, -1, dummy, 1, nullptr, nullptr);
    }

    return result;
}

int wmain(int argc, wchar_t ** wargv) {
    std::vector<std::string> argv_utf8;
    argv_utf8.reserve((size_t) argc);

    for (int i = 0; i < argc; ++i) {
        argv_utf8.push_back(wide_to_utf8(wargv[i]));
    }

    std::vector<char *> argv_ptrs;
    argv_ptrs.reserve((size_t) argc);
    for (int i = 0; i < argc; ++i) {
        argv_ptrs.push_back(argv_utf8[i].data());
    }

    return main_impl(argc, argv_ptrs.data());
}
#else
int main(int argc, char ** argv) {
    return main_impl(argc, argv);
}
#endif
