#include "arg.h"
#include "common.h"
#include "log.h"
#include "llama.h"

// Internal adapter layout (for debugging / diagnostics)
#include "../../src/llama-adapter.h"

#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <algorithm>
#include <filesystem>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

static bool opt_param_filter_lora_only(const struct ggml_tensor * tensor, void * userdata) {
    (void) userdata;
    const std::string_view name(tensor->name);
    const auto has_suffix = [](std::string_view s, std::string_view suffix) {
        return s.size() >= suffix.size() && s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
    };
    return has_suffix(name, ".lora_a") || has_suffix(name, ".lora_b");
}

template <typename TLoras>
static void log_lora_stats_if_requested(
    const common_params & params,
    const TLoras & loras,
    const char * base_name) {
    if (params.verbosity < 2 || loras.empty() || base_name == nullptr) {
        return;
    }

    llama_adapter_lora * adapter = loras[0].get();
    if (adapter == nullptr) {
        return;
    }

    const auto it = adapter->ab_map.find(base_name);
    if (it == adapter->ab_map.end() || it->second.a == nullptr || it->second.b == nullptr) {
        fprintf(stderr, "%s: LoRA stats: '%s' not found in adapter[0]\n", __func__, base_name);
        return;
    }

    const auto & w = it->second;

    auto summarize_f32 = [](const ggml_tensor * t) {
        std::vector<float> buf(ggml_nelements(t));
        ggml_backend_tensor_get(t, buf.data(), 0, buf.size() * sizeof(float));

        int64_t nnz = 0;
        double abs_sum = 0.0;
        float abs_max = 0.0f;
        for (float v : buf) {
            if (v != 0.0f) {
                ++nnz;
            }
            const float av = std::abs(v);
            abs_sum += av;
            abs_max = std::max(abs_max, av);
        }
        const int64_t n = (int64_t) buf.size();
        const double abs_mean = n > 0 ? abs_sum / (double) n : 0.0;
        return std::tuple<int64_t, double, float>(nnz, abs_mean, abs_max);
    };

    if (w.a->type == GGML_TYPE_F32) {
        auto [nnz, abs_mean, abs_max] = summarize_f32(w.a);
        fprintf(stderr, "%s: LoRA[%s].a: ne=(%lld,%lld) nnz=%lld/%lld abs_mean=%.6g abs_max=%.6g\n",
                __func__, base_name,
                (long long) w.a->ne[0], (long long) w.a->ne[1],
                (long long) nnz, (long long) ggml_nelements(w.a), abs_mean, abs_max);
    } else {
        fprintf(stderr, "%s: LoRA[%s].a: unsupported type=%d for stats (expected f32)\n", __func__, base_name, (int) w.a->type);
    }

    if (w.b->type == GGML_TYPE_F32) {
        auto [nnz, abs_mean, abs_max] = summarize_f32(w.b);
        fprintf(stderr, "%s: LoRA[%s].b: ne=(%lld,%lld) nnz=%lld/%lld abs_mean=%.6g abs_max=%.6g\n",
                __func__, base_name,
                (long long) w.b->ne[0], (long long) w.b->ne[1],
                (long long) nnz, (long long) ggml_nelements(w.b), abs_mean, abs_max);
    } else {
        fprintf(stderr, "%s: LoRA[%s].b: unsupported type=%d for stats (expected f32)\n", __func__, base_name, (int) w.b->type);
    }
}

static bool save_file_atomic(const std::string & tmp_path, const std::string & final_path) {
    try {
        namespace fs = std::filesystem;

        std::error_code ec;
        fs::remove(final_path, ec); // best-effort (Windows rename won't overwrite)
        fs::rename(tmp_path, final_path, ec);
        if (!ec) {
            return true;
        }

        // Fallback: copy + remove
        fs::copy_file(tmp_path, final_path, fs::copy_options::overwrite_existing, ec);
        if (ec) {
            return false;
        }
        fs::remove(tmp_path, ec);
        return true;
    } catch (...) {
        return false;
    }
}

static std::string make_work_path_from_out(const std::string & out_file) {
    // Example: out.gguf -> out_WK.gguf
    const std::string ext = ".gguf";
    if (out_file.size() >= ext.size() && out_file.compare(out_file.size() - ext.size(), ext.size(), ext) == 0) {
        return out_file.substr(0, out_file.size() - ext.size()) + "_WK" + ext;
    }
    return out_file + "_WK.gguf";
}

static std::string make_work_path_indexed(const std::string & work_file, size_t i, size_t n) {
    if (n <= 1) {
        return work_file;
    }
    const std::string ext = ".gguf";
    const std::string suf = "-" + std::to_string(i) + ext;
    if (work_file.size() >= ext.size() && work_file.compare(work_file.size() - ext.size(), ext.size(), ext) == 0) {
        return work_file.substr(0, work_file.size() - ext.size()) + "-" + std::to_string(i) + ext;
    }
    return work_file + "-" + std::to_string(i) + ext;
}

#if defined(_MSC_VER)
#pragma warning(disable: 4244 4267)  // possible loss of data
#endif

int main(int argc, char ** argv) {
    common_params params;
    params.escape = false;

    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_FINETUNE)) {
        return 1;
    }

    // This example is for training; the generation warmup pass is not needed and
    // can fail for some model+adapter configurations.
    params.warmup = false;

    if (params.use_mmap) {
        LOG_INF("%s: force disabling memory mapping because it would result in-read-only pointers to the weights\n",
                __func__);
        params.use_mmap = false;
    }
    if (params.cache_type_k != GGML_TYPE_F32) {
        LOG_INF("%s: force changing k cache type to f32 due to a lack of f16 support for OUT_PROD\n", __func__);
        params.cache_type_k = GGML_TYPE_F32;
    }
    if (params.cache_type_v != GGML_TYPE_F32) {
        LOG_INF("%s: force changing v cache type to f32 due to a lack of f16 support for OUT_PROD\n", __func__);
        params.cache_type_v = GGML_TYPE_F32;
    }

    common_init();
    llama_backend_init();
    llama_numa_init(params.numa);
    // load the model and apply lora adapter, if any
    auto llama_init = common_init_from_params(params);

    auto * model = llama_init->model();
    auto * ctx   = llama_init->context();

    if (model == NULL) {
        LOG_ERR("%s: unable to load model\n", __func__);
        return 1;
    }

    // Diagnostics: initial LoRA tensor stats (verbosity>=2)
    log_lora_stats_if_requested(params, llama_init->lora(), "output.weight");

    // print system information
    {
        LOG_INF("\n");
        LOG_INF("%s\n", common_params_get_system_info(params).c_str());
    }

    std::vector<llama_token> tokens = common_tokenize(ctx, params.prompt, true);

    const int64_t n_ctx  = llama_n_ctx(ctx);
    const int64_t stride = std::max<int64_t>(1, n_ctx / 2);
    const int64_t n_tok  = (int64_t) tokens.size();
    const int64_t ndata  = (n_tok > n_ctx + 1) ? (n_tok - n_ctx - 1) / stride : 0;

    if (ndata <= 0) {
        LOG_ERR(
            "%s: training prompt is too short for the selected --ctx-size (n_ctx=%" PRId64 ")\n"
            "%s: tokens=%" PRId64 ", stride=%" PRId64 ", ndata=%" PRId64 "\n"
            "%s: fix by using a longer training prompt/file or reducing --ctx-size\n",
            __func__, n_ctx, __func__, n_tok, stride, ndata, __func__);
        llama_backend_free();
        return 1;
    }

    ggml_opt_dataset_t dataset = common_opt_dataset_init(ctx, tokens, stride);

    struct lr_opt & lr = params.lr;
    LOG_INF("-optimizer %s -lr0 %.2g -wd %.2g -lr-min %.2g -min-epochs %.2g -epochs %d -period %.2g -val %.2g\n",
            ggml_opt_optimizer_name(params.optimizer), (double) lr.lr0, (double) lr.wd, (double) lr.lr_min, (double) lr.decay_epochs,
            (unsigned) lr.epochs, (double) params.n_batch / params.n_ubatch, (double) params.val_split);

    struct llama_opt_params lopt_params{
        /*n_ctx_train     =*/0,
        /*param_filter    =*/params.lora_adapters.empty() ? llama_opt_param_filter_all : opt_param_filter_lora_only,
        /*param_filter_ud =*/nullptr,
        /*get_opt_pars    =*/common_opt_lr_pars,
        /*get_opt_pars_ud =*/&params.lr,
        /*optimizer_type  =*/params.optimizer,
    };
    if (!params.lora_adapters.empty()) {
        LOG_INF("%s: LoRA adapters provided -> training LoRA-only (base model F32 weights will not be updated)\n", __func__);
    }
    llama_opt_init(ctx, model, lopt_params);

    // Diagnostics: track whether LoRA A/B tensors get unexpectedly zeroed.
    log_lora_stats_if_requested(params, llama_init->lora(), "output.weight");

    const int64_t idata_split = ggml_opt_dataset_ndata(dataset) * (1.0f - params.val_split);

    ggml_opt_result_t result_train = ggml_opt_result_init();
    ggml_opt_result_t result_eval  = ggml_opt_result_init();

    const std::string work_file = (!params.lora_adapters.empty() && !params.out_file.empty())
        ? make_work_path_from_out(params.out_file)
        : std::string();

    for (lr.epoch = 0; lr.epoch < lr.epochs; ++lr.epoch) {
        llama_opt_epoch(ctx, dataset, result_train, result_eval, idata_split,
                        ggml_opt_epoch_callback_progress_bar, ggml_opt_epoch_callback_progress_bar);
        fprintf(stderr, "\n");

        log_lora_stats_if_requested(params, llama_init->lora(), "output.weight");

        // Checkpoint: write current LoRA adapter(s) each epoch so we can safely resume.
        // Resume by passing: --lora <..._WK.gguf>
        if (!params.lora_adapters.empty() && !work_file.empty()) {
            auto & loras = llama_init->lora();
            if (!loras.empty()) {
                const size_t n = loras.size();
                for (size_t i = 0; i < n; ++i) {
                    const std::string out_i = make_work_path_indexed(work_file, i, n);
                    const std::string tmp_i = out_i + ".tmp";
                    const bool ok = llama_adapter_lora_save(loras[i].get(), tmp_i.c_str()) && save_file_atomic(tmp_i, out_i);
                    if (!ok) {
                        fprintf(stderr, "%s: WARNING: failed to write checkpoint '%s'\n", __func__, out_i.c_str());
                    } else {
                        fprintf(stderr, "%s: wrote checkpoint (epoch %u) to '%s'\n", __func__, (unsigned) (lr.epoch + 1), out_i.c_str());
                    }
                }
            }
        }

        ggml_opt_result_reset(result_train);
        ggml_opt_result_reset(result_eval);
    }
    ggml_opt_result_free(result_train);
    ggml_opt_result_free(result_eval);

    ggml_opt_dataset_free(dataset);

    // Writing a merged full model can be extremely large (e.g. 10s of GiB for f16).
    // For LoRA-only training, save the trained LoRA adapter(s) as GGUF if -o is provided.
    if (!params.lora_adapters.empty()) {
        if (params.out_file.empty()) {
            LOG_INF("%s: LoRA-only training finished. Use -o <path.gguf> to save the trained LoRA adapter.\n", __func__);
        } else {
            auto & loras = llama_init->lora();
            if (loras.empty()) {
                LOG_ERR("%s: LoRA-only training requested, but no adapters are loaded in memory.\n", __func__);
                llama_backend_free();
                return 1;
            }

            auto make_out_name = [](const std::string & base, size_t i) {
                const std::string suf = "-" + std::to_string(i) + ".gguf";
                if (base.size() >= 5 && base.compare(base.size() - 5, 5, ".gguf") == 0) {
                    return base.substr(0, base.size() - 5) + suf;
                }
                return base + "-" + std::to_string(i) + ".gguf";
            };

            if (loras.size() == 1) {
                const bool ok = llama_adapter_lora_save(loras[0].get(), params.out_file.c_str());
                if (!ok) {
                    LOG_ERR("%s: failed to save LoRA adapter to '%s'\n", __func__, params.out_file.c_str());
                    llama_backend_free();
                    return 1;
                }
                LOG_INF("%s: wrote trained LoRA adapter to '%s'\n", __func__, params.out_file.c_str());
            } else {
                for (size_t i = 0; i < loras.size(); ++i) {
                    const std::string out_i = make_out_name(params.out_file, i);
                    const bool ok = llama_adapter_lora_save(loras[i].get(), out_i.c_str());
                    if (!ok) {
                        LOG_ERR("%s: failed to save LoRA adapter[%zu] to '%s'\n", __func__, i, out_i.c_str());
                        llama_backend_free();
                        return 1;
                    }
                    LOG_INF("%s: wrote trained LoRA adapter[%zu] to '%s'\n", __func__, i, out_i.c_str());
                }
            }
        }
    } else {
        llama_model_save_to_file(model, params.out_file.c_str());
    }

    llama_backend_free();

    return 0;
}
