#include "ggml-backend.h"
#include "llama.h"

#include <chrono>
#include <cstdio>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
#include <unistd.h>

using Clock = std::chrono::steady_clock;

static double elapsed_ms(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

static std::string hex_encode(const std::string &text) {
    const char digits[] = "0123456789abcdef";
    std::string result;
    for (unsigned char c : text) {
        result += digits[c >> 4];
        result += digits[c & 15];
    }
    return result;
}

static std::string hex_decode(const std::string &text) {
    if (text.size() % 2) {
        throw std::runtime_error("Invalid prompt encoding");
    }
    std::string result;
    for (size_t i = 0; i < text.size(); i += 2) {
        result += static_cast<char>(std::stoul(text.substr(i, 2), nullptr, 16));
    }
    return result;
}

static void decode(llama_context *context, llama_batch_ext *batch,
                   const llama_token *tokens, int count, int position) {
    llama_batch_ext_clear(batch);
    for (int i = 0; i < count; ++i) {
        const int index = llama_batch_ext_add_token(batch, 0, tokens[i]);
        const llama_pos pos = position + i;
        llama_batch_ext_set_pos(batch, index, &pos);
    }
    llama_batch_ext_set_output_logits(batch, count - 1, true);
    if (llama_process(context, LLAMA_PROCESS_TYPE_DECODE, batch)) {
        throw std::runtime_error("Inference failed");
    }
}

static void generate(llama_context *context, llama_batch_ext *batch,
                     const llama_vocab *vocab, const std::string &prompt,
                     double adapter_ms, bool stream, int max_tokens, bool general_chat) {
    auto started = Clock::now();
    llama_memory_clear(llama_get_memory(context), false);
    std::vector<llama_token> tokens(llama_n_batch(context));
    const int count = llama_tokenize(vocab, prompt.data(), prompt.size(),
                                     tokens.data(), tokens.size(), false, true);
    if (count <= 0 || count + max_tokens > static_cast<int>(llama_n_ctx(context))) {
        throw std::runtime_error("Prompt is empty or exceeds the context");
    }
    decode(context, batch, tokens.data(), count, 0);
    std::unique_ptr<llama_sampler, decltype(&llama_sampler_free)> sampler(
        llama_sampler_chain_init(llama_sampler_chain_default_params()), llama_sampler_free);
    if (general_chat) {
        llama_sampler_chain_add(sampler.get(), llama_sampler_init_top_k(40));
        llama_sampler_chain_add(sampler.get(), llama_sampler_init_penalties(
            llama_vocab_n_tokens(vocab), 96, 1.18f, 0.08f, 0.0f));
    }
    llama_sampler_chain_add(sampler.get(), llama_sampler_init_greedy());
    std::string response;
    int generated = 0;
    double first_ms = 0;
    for (; generated < max_tokens; ++generated) {
        auto token = llama_sampler_sample(sampler.get(), context, -1);
        if (llama_vocab_is_eog(vocab, token)) {
            break;
        }
        if (generated == 0) {
            first_ms = elapsed_ms(started);
        }
        char piece[256];
        const int length = llama_token_to_piece(vocab, token, piece, sizeof(piece), 0, false);
        if (length < 0) {
            throw std::runtime_error("Token piece exceeded the buffer");
        }
        response.append(piece, length);
        if (stream) {
            std::cout << "piece\t" << hex_encode(std::string(piece, length)) << std::endl;
        }
        if (generated + 1 < max_tokens) {
            decode(context, batch, &token, 1, count + generated);
        }
    }
    std::cout << adapter_ms << '\t' << first_ms << '\t' << elapsed_ms(started)
              << '\t' << generated << '\t' << hex_encode(response) << std::endl;
}

int main(int argc, char **argv) try {
    const bool stream = (argc == 6 || argc == 7) && std::string(argv[5]) == "--stream";
    if (argc != 5 && !stream) {
        throw std::runtime_error("Usage: adapter_worker MODEL LIB_DIR MEMFD THREADS [--stream [MAX_TOKENS]]");
    }
    const int max_tokens = argc == 7 ? std::stoi(argv[6]) : (stream ? 128 : 64);
    if (max_tokens < 1 || max_tokens > 128) {
        throw std::runtime_error("MAX_TOKENS must be between 1 and 128");
    }
    auto started = Clock::now();
    ggml_backend_load_all_from_path(argv[2]);
    llama_backend_init();
    auto settings = llama_model_default_params();
    settings.n_gpu_layers = 0;
    settings.load_mode = LLAMA_LOAD_MODE_MMAP;
    settings.use_extra_bufts = false;
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
        llama_model_load_from_file(argv[1], settings), llama_model_free);
    if (!model) {
        throw std::runtime_error("Could not load base model");
    }
    auto params = llama_context_default_params();
    params.n_ctx = stream ? 1024 : 384;
    params.n_batch = stream ? 896 : 320;
    params.n_ubatch = 320;
    params.n_threads = params.n_threads_batch = std::stoi(argv[4]);
    std::unique_ptr<llama_context, decltype(&llama_free)> context(
        llama_init_from_model(model.get(), params), llama_free);
    if (!context) {
        throw std::runtime_error("Could not initialize context");
    }
    std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)> batch(
        llama_batch_ext_init(context.get()), llama_batch_ext_free);
    if (!batch) {
        throw std::runtime_error("Could not initialize batch");
    }
    const auto *vocab = llama_model_get_vocab(model.get());
    const int adapter_fd = std::stoi(argv[3]);
    std::unique_ptr<llama_adapter_lora, decltype(&llama_adapter_lora_free)> active(
        nullptr, llama_adapter_lora_free);
    std::cout << "ready\t" << getpid() << '\t' << elapsed_ms(started) << std::endl;
    std::string operation;
    std::string encoded_prompt;
    while (std::getline(std::cin, operation) && std::getline(std::cin, encoded_prompt)) {
        const auto swap_started = Clock::now();
        if (operation != "keep") {
            if (llama_set_adapters_lora(context.get(), nullptr, 0, nullptr)) {
                throw std::runtime_error("Could not detach adapter");
            }
            active.reset();
            if (operation == "load") {
                // Open the inherited RAM-backed file with an independent file offset.
                const auto path = "/proc/self/fd/" + std::to_string(adapter_fd);
                auto close_file = [](FILE *stream) { std::fclose(stream); };
                std::unique_ptr<FILE, decltype(close_file)> file(
                    std::fopen(path.c_str(), "rb"), close_file);
                active.reset(llama_adapter_lora_init_from_file_ptr(model.get(), file.get()));
                if (!active) {
                    throw std::runtime_error("Could not load the requested adapter");
                }
                auto *adapter = active.get();
                float scale = 1.0f;
                if (llama_set_adapters_lora(context.get(), &adapter, 1, &scale)) {
                    throw std::runtime_error("Could not attach adapter");
                }
            } else if (operation != "off") {
                throw std::runtime_error("Unknown adapter operation");
            }
        }
        const double swap_ms = elapsed_ms(swap_started);
        generate(context.get(), batch.get(), vocab, hex_decode(encoded_prompt), swap_ms,
                 stream, max_tokens, stream && !active);
    }
    llama_set_adapters_lora(context.get(), nullptr, 0, nullptr);
    return 0;
} catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
}
