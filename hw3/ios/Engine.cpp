#include "Engine.h"
#include "llama.h"
#include "mtmd-helper.h"
#include <CommonCrypto/CommonDigest.h>
#include <mach/mach.h>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

// One model and one sequence per process. Run every inference on a serial queue.
static llama_model * model;
static llama_context * context;
static mtmd_context * vision;
static int width, height;
static bool adaptive;
static char rgbHash[65];
static std::atomic<bool> cancelled{false};

void cancelDraft(bool cancel) { cancelled.store(cancel); }

// Split the CPU vision graph at residual additions. Discard partial embeddings
// on cancellation before they ever reach the decoder. No extra inference thread.
static bool visionCheckpoint(ggml_tensor * node, bool ask, void *) {
    return ask ? node->op == GGML_OP_ADD : !cancelled.load();
}

int64_t lifetimePeak() {
    task_vm_info_data_t vm{};
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    auto kr = task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&vm, &count);
    return kr == KERN_SUCCESS && count >= TASK_VM_INFO_REV3_COUNT ? vm.ledger_phys_footprint_peak : -1;
}

bool loadGGUF(const char * decoder, const char * encoder, int budget, bool gpu) {
    adaptive = budget == 96;
    if (budget != 225 && budget != 128 && !adaptive) return false;
    width = budget == 225 ? 1260 : 896;
    height = budget == 225 ? 140 : 112;
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = gpu ? 99 : 0;
    model = llama_model_load_from_file(decoder, mp);
    if (!model) return false;
    auto cp = llama_context_default_params();
    cp.n_ctx = 2048;
    cp.n_batch = cp.n_ubatch = 512;
    cp.n_threads = cp.n_threads_batch = READER_THREADS;
    if (adaptive) cp.abort_callback = [](void *) { return cancelled.load(); };
    context = llama_init_from_model(model, cp);
    if (!context) return false;
    auto vp = mtmd_context_params_default();
    vp.n_threads = READER_THREADS;
    vp.use_gpu = gpu;
    vp.warmup = false;
    if (adaptive) vp.cb_eval = visionCheckpoint;
    vp.image_min_tokens = vp.image_max_tokens = budget;
    vision = mtmd_init_from_file(encoder, model, vp);
    return vision != nullptr;
}

using Pixels = std::vector<uint8_t>;

// RGB8 Lanczos-3, separable, rounding the intermediate image to RGB8.
// Match ImageOps.pad from HW1, including its rounding convention.
static double sinc(double x) {
    return x == 0 ? 1 : sin(M_PI*x)/(M_PI*x);
}

static Pixels pass(const uint8_t * src, int in, int out, int lines, bool vertical) {
    Pixels dst(out*lines*3);
    const double ratio = double(in)/out, scale = std::max(1., ratio);
    const int stride = vertical ? lines : 1;
    for (int i = 0; i < out; i++) {
        const double center = (i+0.5)*ratio;
        const int begin = std::max(0, int(center-3*scale+0.5));
        const int end = std::min(in, int(center+3*scale+0.5));
        std::vector<double> weights;
        double total = 0;
        for (int j = begin; j < end; ++j) {
            const double x = (j+0.5-center)/scale;
            const double w = fabs(x) < 3 ? sinc(x)*sinc(x/3) : 0;
            weights.push_back(w);
            total += w;
        }
        std::vector<int> coeff;
        for (double w : weights) coeff.push_back(lround((1<<22)*w/total));
        for (int line = 0; line < lines; ++line) {
            int offset = vertical ? line : line*in;
            int index = vertical ? line+i*lines : line*out+i;
            for (int c = 0; c < 3; c++) {
                int val = 1<<21;
                for (int j = begin; j < end; ++j)
                    val += coeff[j-begin]*src[(offset+j*stride)*3+c];
                dst[index*3+c] = std::clamp(val>>22, 0, 255);
            }
        }
    }
    return dst;
}

static Pixels pad(const mtmd_bitmap * crop) {
    int w = mtmd_bitmap_get_nx(crop), h = mtmd_bitmap_get_ny(crop);
    if (adaptive) {
        // hw3/latency200, using the current crop only. Earlier grids win ties.
        int scale = 0;
        for (int x : {12, 16, 24, 32, 48}) {
            int y = 96 / x, candidate = std::min(x*h, y*w);
            if (candidate > scale) {
                scale = candidate;
                width = 28*x;
                height = 28*y;
            }
        }
    }
    double scale = std::min(double(width)/w, double(height)/h);
    int nx = lrint(scale*w), ny = lrint(scale*h);
    auto horizontal = pass(mtmd_bitmap_get_data(crop), w, nx, h, false);
    auto rgb = pass(horizontal.data(), h, ny, nx, true);
    Pixels canvas(width*height*3, 255);
    int x = lrint((width-nx)*0.5), y = lrint((height-ny)*0.5);
    for (int i = 0; i < ny; ++i)
        std::copy_n(&rgb[i*nx*3], nx*3, &canvas[((y+i)*width+x)*3]);
    unsigned char digest[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256(canvas.data(), CC_LONG(canvas.size()), digest);
    for (int i = 0; i < 32; ++i) snprintf(rgbHash+2*i, 3, "%02x", digest[i]);
    fprintf(stderr, "padded_rgb_sha256 %s\n", rgbHash);
    return canvas;
}

bool transcribe(const char * path, const char * system, bool cache,
                Metrics * stats, void * receiver, Stream stream) {
    using Bitmap = std::unique_ptr<mtmd_bitmap, decltype(&mtmd_bitmap_free)>;
    auto input = mtmd_helper_bitmap_init_from_file(vision, path, false, mtmd_helper_init_opt_default());
    Bitmap crop(input.bitmap, mtmd_bitmap_free);
    if (!crop) return false;
    auto pixels = pad(crop.get());
    stats->width = width;
    stats->height = height;
    stats->rgbHash = rgbHash;
    Bitmap image(mtmd_bitmap_init(width, height, pixels.data()), mtmd_bitmap_free);
    const mtmd_bitmap * bitmap = image.get();
    auto chunks = std::unique_ptr<mtmd_input_chunks, decltype(&mtmd_input_chunks_free)>(
        mtmd_input_chunks_init(), mtmd_input_chunks_free);
    const std::string prompt = std::string("<|im_start|>system\n") + system +
        "<|im_end|>\n<|im_start|>user\n" + mtmd_default_marker() +
        "<|im_end|>\n<|im_start|>assistant\n";
    mtmd_input_text text{prompt.c_str(), prompt.size(), true, true};
    if (mtmd_tokenize(vision, chunks.get(), &text, &bitmap, 1) ||
        mtmd_input_chunks_size(chunks.get()) != 3) return false;
    const auto chunk = [&](int i){return mtmd_input_chunks_get(chunks.get(), i);};
    stats->prefix = mtmd_input_chunk_get_n_tokens(chunk(0));
    stats->image = mtmd_input_chunk_get_n_tokens(chunk(1));
    stats->suffix = mtmd_input_chunk_get_n_tokens(chunk(2));
    if (!mtmd_input_chunk_get_tokens_image(chunk(1))) return false;

    // The instruction is constant. Keep no positions at or after the first image embedding.
    auto memory = llama_get_memory(context);
    if (cache) {
        if (!llama_memory_seq_rm(memory, 0, stats->prefix, -1)) return false;
        stats->reused = stats->prefix;
    } else {
        llama_memory_clear(memory, false);
    }
    llama_pos past = stats->reused;
    // CPU llama_process returns 2 on abort. Any other error is still fatal.
    const auto abort = [&](int rc) {
        stats->cancelled = (rc == 0 || rc == 2) && cancelled.load();
        return rc != 0 || stats->cancelled;
    };
    for (int i = cache ? 1 : 0; i < 3; ++i) {
        if (adaptive && i == 1) {
            if (abort(0)) return true;
            if (mtmd_encode_chunk(vision, chunk(i))) return false;
            if (abort(0)) return true;
            if (abort(mtmd_helper_decode_image_chunk(vision, context, chunk(i),
                      mtmd_get_output_embd(vision), past, 0, 512, &past, nullptr, nullptr)))
                return stats->cancelled;
        } else if (abort(mtmd_helper_eval_chunk_single(vision, context, chunk(i), past, 0, 512, i == 2, &past))) {
            return stats->cancelled;
        }
    }

    auto vocab = llama_model_get_vocab(model);
    auto sampler = std::unique_ptr<llama_sampler, decltype(&llama_sampler_free)>(
        llama_sampler_init_greedy(), llama_sampler_free);
    auto batch = std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)>(
        llama_batch_ext_init(context), llama_batch_ext_free);
    for (int i = 0; i < 128; ++i) {
        if (abort(0)) return true;
        auto token = llama_sampler_sample(sampler.get(), context, -1);
        if (llama_vocab_is_eog(vocab, token)) {
            stats->stopped = true;
            break;
        }
        stats->lastToken = llama_time_us()/1.e6;
        if (!stats->generated++) stats->firstToken = stats->lastToken;
        char piece[1024];
        int n = llama_token_to_piece(vocab, token, piece, sizeof piece, 0, false);
        if (n < 0) return false;
        stream(receiver, piece, n);
        llama_batch_ext_clear(batch.get());
        int ix = llama_batch_ext_add_token(batch.get(), 0, token);
        if (ix < 0 || !llama_batch_ext_set_pos(batch.get(), ix, &past) ||
            !llama_batch_ext_set_output_logits(batch.get(), ix, true)) return false;
        if (abort(llama_process(context, LLAMA_PROCESS_TYPE_DECODE, batch.get()))) return stats->cancelled;
        ++past;
    }
    return true;
}
