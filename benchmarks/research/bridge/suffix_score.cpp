// Batch teacher-forced evaluation against llama.cpp b12816. Each input record is
// two byte lengths on one line, followed by exactly those prefix and suffix bytes.
#include "llama.h"
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

static std::vector<llama_token> tokens(const llama_vocab *vocab, const std::string &text) {
    std::vector<llama_token> ids(text.size() + 8);
    const int n = llama_tokenize(vocab, text.data(), text.size(), ids.data(), ids.size(), true, false);
    if (n <= 0) throw std::runtime_error("Tokenization failed");
    ids.resize(n);
    return ids;
}

int main(int argc, char **argv) {
    if (argc != 2) return 1;
    llama_backend_init();
    if (const char *dir = std::getenv("THECLA_BACKEND_DIR")) {
        ggml_backend_load_all_from_path(dir);
    } else {
        ggml_backend_load_all();
    }
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 999;
    auto *model = llama_model_load_from_file(argv[1], mp);
    if (!model) return 2;
    auto cp = llama_context_default_params();
    cp.n_ctx = 512;
    cp.n_batch = 512;
    auto *ctx = llama_init_from_model(model, cp);
    if (!ctx) return 3;
    const auto *vocab = llama_model_get_vocab(model);
    auto batch = llama_batch_init(512, 0, 1);
    int p, s;
    while (std::cin >> p >> s) {
        if (p < 1 || s < 1 || p + s > 8192 || std::cin.get() != '\n') return 4;
        std::string prefix(p, ' '), suffix(s, ' ');
        if (!std::cin.read(prefix.data(), p) || !std::cin.read(suffix.data(), s)) return 5;
        auto start = std::chrono::steady_clock::now();
        auto left = tokens(vocab, prefix);
        auto all = tokens(vocab, prefix + suffix);
        if (all.size() <= left.size() || all.size() > 512 ||
            !std::equal(left.begin(), left.end(), all.begin())) {
            throw std::runtime_error("Context length or unstable token boundary");
        }
        llama_memory_clear(llama_get_memory(ctx), true);
        batch.n_tokens = all.size() - 1;
        for (int i = 0; i < batch.n_tokens; ++i) {
            batch.token[i] = all[i];
            batch.pos[i] = i;
            batch.n_seq_id[i] = 1;
            batch.seq_id[i][0] = 0;
            batch.logits[i] = i + 1 >= static_cast<int>(left.size());
        }
        if (llama_decode(ctx, batch) != 0) return 6;
        double score = 0;
        for (int i = left.size() - 1; i < batch.n_tokens; ++i) {
            const auto *logits = llama_get_logits_ith(ctx, i);
            const int n = llama_vocab_n_tokens(vocab);
            const float peak = *std::max_element(logits, logits + n);
            double z = 0;
            for (int j = 0; j < n; ++j) z += std::exp(double(logits[j]) - peak);
            score += (logits[all[i + 1]] - peak) - std::log(z);
        }
        double sec = std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
        std::cout << score << ' ' << left.size() << ' ' << all.size()-left.size() << ' ' << sec << std::endl;
    }
    llama_batch_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
}
