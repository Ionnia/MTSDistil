// Compare mtmd/llama floating-point model exports on exactly the same input.
// A selected residual block's output is overwritten by the preceding block's
// hidden state before the next layer runs. Cache entries of skipped blocks are
// computed but cannot influence a surviving block (Qwen2-VL has no cross-layer KV).
#include "llama.h"
#include "mtmd-helper.h"
#include "ggml-backend.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

struct bypass_state {
    std::string prefix;
    std::set<int> removed;
    std::set<int> seen;
    std::vector<unsigned char> residual;
    int previous = -1;
};

static bool evaluate(ggml_tensor * tensor, bool ask, void * data) {
    auto & state = *static_cast<bypass_state *>(data);
    std::string name(ggml_get_name(tensor));
    // Layer zero has no preceding output node. At its first residual addition
    // the second input is the original block input (after the patch/token embedding).
    if (name == "ffn_inp-0" && state.removed.count(0)) {
        if (ask) return true;
        auto *input = tensor->src[1];
        state.residual.resize(ggml_nbytes(input));
        ggml_backend_tensor_get(input, state.residual.data(), 0, state.residual.size());
        state.previous = -1;
        return true;
    }
    if (name.compare(0, state.prefix.size(), state.prefix) != 0) return false;
    std::string suffix = name.substr(state.prefix.size());
    if (suffix.empty() || suffix.find_first_not_of("0123456789") != std::string::npos) return false;
    int layer = std::stoi(suffix);
    // Use the same layer-boundary synchronization for control and all candidates.
    if (ask) return true;
    size_t bytes = ggml_nbytes(tensor);
    if (state.removed.count(layer)) {
        if (state.previous != layer - 1 || bytes > state.residual.size()) {
            std::fprintf(stderr, "Unexpected activation shape/order for %s\n", name.c_str());
            std::abort();
        }
        // With logits_last, the last decoder layer may gather just the last
        // prompt token. Its matching input is the trailing row of the saved state.
        ggml_backend_tensor_set(tensor, state.residual.data() + state.residual.size() - bytes, 0, bytes);
        state.seen.insert(layer);
    }
    if (state.removed.count(layer + 1)) {
        state.residual.resize(bytes);
        ggml_backend_tensor_get(tensor, state.residual.data(), 0, bytes);
        state.previous = layer;
    }
    return true;
}

static std::set<int> mask(const std::string & value) {
    std::set<int> result;
    if (value == "-") return result;
    std::stringstream stream(value);
    for (std::string part; std::getline(stream, part, ','); ) {
        int n = std::stoi(part);
        if (n < 0) throw std::runtime_error("Negative layer index");
        result.insert(n);
    }
    return result;
}

static void save(const std::string & path, const float * ptr, size_t n) {
    if (!ptr || !n) throw std::runtime_error("Missing numeric output");
    std::ofstream out(path, std::ios::binary);
    out.write(reinterpret_cast<const char *>(ptr), n * sizeof(float));
    if (!out) throw std::runtime_error("Cannot write " + path);
}

int main(int argc, char **argv) {
    if (argc != 7) {
        std::fprintf(stderr, "decoder.gguf vision.gguf image.png output_prefix skipped_vision|- skipped_decoder|-\n");
        return 2;
    }
    bypass_state vision{"layer_out-", mask(argv[5])}, decoder{"l_out-", mask(argv[6])};
    std::string output(argv[4]);
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 99;
    auto *model = llama_model_load_from_file(argv[1], mp);
    if (!model) return 3;
    auto cp = llama_context_default_params();
    cp.n_ctx = 2048;
    cp.n_batch = 512;
    cp.n_ubatch = 512;
    cp.cb_eval = evaluate;
    cp.cb_eval_user_data = &decoder;
    auto *ctx = llama_init_from_model(model, cp);
    if (!ctx) return 4;
    auto vp = mtmd_context_params_default();
    vp.use_gpu = true;
    vp.warmup = false;
    vp.image_min_tokens = vp.image_max_tokens = 225;
    vp.cb_eval = evaluate;
    vp.cb_eval_user_data = &vision;
    auto *vctx = mtmd_init_from_file(argv[2], model, vp);
    if (!vctx) return 5;
    auto bitmap = mtmd_helper_bitmap_init_from_file(vctx, argv[3], false, mtmd_helper_init_opt_default());
    if (!bitmap.bitmap) return 6;
    const mtmd_bitmap * images[] = {bitmap.bitmap};
    auto *chunks = mtmd_input_chunks_init();
    std::string prompt = std::string("<|im_start|>user\n") + mtmd_default_marker() +
                         "Transcribe.<|im_end|>\n<|im_start|>assistant\n";
    mtmd_input_text message{prompt.c_str(), prompt.size(), false, true};
    if (mtmd_tokenize(vctx, chunks, &message, images, 1) != 0) return 7;
    std::vector<llama_token> prompt_ids;
    llama_pos pos = 0;
    size_t n_chunks = mtmd_input_chunks_size(chunks);
    for (size_t i = 0; i < n_chunks; ++i) {
        auto *chunk = mtmd_input_chunks_get(chunks, i);
        if (mtmd_input_chunk_get_type(chunk) == MTMD_INPUT_CHUNK_TYPE_TEXT) {
            size_t n = 0;
            const llama_token * ids = mtmd_input_chunk_get_tokens_text(chunk, &n);
            prompt_ids.insert(prompt_ids.end(), ids, ids + n);
        } else if (mtmd_input_chunk_get_type(chunk) == MTMD_INPUT_CHUNK_TYPE_IMAGE) {
            // Qwen2-VL's HF processor expands an image into this many image_pad IDs.
            prompt_ids.insert(prompt_ids.end(), mtmd_input_chunk_get_n_tokens(chunk), 151655);
        }
        if (mtmd_helper_eval_chunk_single(vctx, ctx, chunk, pos, 0, 512, i + 1 == n_chunks, &pos)) return 8;
        if (mtmd_input_chunk_get_type(chunk) == MTMD_INPUT_CHUNK_TYPE_IMAGE) {
            size_t tokens = mtmd_input_chunk_get_n_tokens(chunk);
            if (tokens != 225) return 9;
            save(output + ".vision", mtmd_get_output_embd(vctx), tokens * llama_model_n_embd_inp(model));
        }
    }
    std::ofstream id_file(output + ".ids");
    for (auto id : prompt_ids) id_file << id << '\n';
    if (!id_file) return 12;
    size_t vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    float * logits = llama_get_logits_ith(ctx, -1);
    save(output + ".prefill", logits, vocab);
    // Use one fixed token independent of small floating-point differences in greedy decoding.
    auto *step = llama_batch_ext_init(ctx);
    int idx = llama_batch_ext_add_token(step, 0, 42);
    llama_batch_ext_set_pos(step, idx, &pos);
    llama_batch_ext_set_output_logits(step, idx, true);
    if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, step)) return 10;
    save(output + ".cached_step", llama_get_logits_ith(ctx, -1), vocab);
    if (vision.seen != vision.removed || decoder.seen != decoder.removed) {
        std::fprintf(stderr, "Missing bypass callbacks: vision %zu/%zu, decoder %zu/%zu\n",
                     vision.seen.size(), vision.removed.size(), decoder.seen.size(), decoder.removed.size());
        return 11;
    }
    llama_batch_ext_free(step);
    mtmd_input_chunks_free(chunks);
    mtmd_bitmap_free(bitmap.bitmap);
    mtmd_free(vctx);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
}
