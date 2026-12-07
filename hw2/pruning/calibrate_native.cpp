// Rank integer block IDs in the original F16 graph; score one public line at a time.
// Input is a TSV of padded PNG paths and files containing exact UTF-8 references.
#include "llama.h"
#include "mtmd-helper.h"
#include "ggml-backend.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <set>
#include <sstream>
#include <string>
#include <vector>

struct state {
    std::string prefix;
    int depth;
    std::set<int> removed, visited;
    std::vector<float> last;
    std::vector<double> cos_sum;
    std::vector<int> positions;
    bool collect = false;
};

static int index_of(const std::string & name, const std::string & prefix) {
    if (name.compare(0, prefix.size(), prefix)) return -1;
    auto tail = name.substr(prefix.size());
    if (tail.empty() || tail.find_first_not_of("0123456789") != std::string::npos) return -1;
    return std::stoi(tail);
}

static void read_hidden(ggml_tensor * t, std::vector<float> & dest) {
    if (!t || t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t)) {
        std::fprintf(stderr, "Unexpected hidden tensor format\n");
        std::abort();
    }
    dest.resize(ggml_nelements(t));
    ggml_backend_tensor_get(t, dest.data(), 0, dest.size() * sizeof(float));
}

static bool capture(ggml_tensor * t, bool ask, void * data) {
    auto & s = *static_cast<state *>(data);
    const std::string name = ggml_get_name(t);
    const bool initial = name == "ffn_inp-0";
    const int layer = index_of(name, s.prefix);
    if (!initial && layer < 0) return false;
    if (initial) {
        if (!s.collect && !s.removed.count(0)) return false;
        if (ask) return true;
        // ffn_inp = attention_projection + block_input, before the second norm.
        read_hidden(t->src[1], s.last);
        return true;
    }
    const bool skip = s.removed.count(layer);
    if (!s.collect && !skip && !s.removed.count(layer + 1)) return false;
    if (ask) return true;
    std::vector<float> current;
    read_hidden(t, current);
    if (skip || s.collect) {
        if (s.last.size() < current.size()) {
            std::fprintf(stderr, "Unavailable hidden input at %s (%zu/%zu)\n", name.c_str(), s.last.size(), current.size());
            std::abort();
        }
        // Final text layer may gather just the last prompt position.
        const float * before = s.last.data() + s.last.size() - current.size();
        if (skip) {
            std::copy_n(before, current.size(), current.data());
            ggml_backend_tensor_set(t, current.data(), 0, current.size() * sizeof(float));
            s.visited.insert(layer);
        }
        if (s.collect && !skip) {
            const size_t width = t->ne[0];
            for (size_t p = 0; p < current.size(); p += width) {
                double xy=0, xx=0, yy=0;
                for (size_t j=p; j<p+width; ++j) {
                    double a=before[j], b=current[j];
                    xx+=a*a; yy+=b*b; xy+=a*b;
                }
                s.cos_sum.at(layer) += 1.0 - xy/std::max(std::sqrt(xx*yy), 1e-12);
                s.positions.at(layer)++;
            }
        }
    }
    s.last.swap(current);
    return true;
}

static std::set<int> parse_mask(std::string value) {
    std::set<int> out;
    if (value != "-") {
        std::stringstream ss(value);
        for (std::string part; std::getline(ss,part,',');) out.insert(std::stoi(part));
    }
    return out;
}

static std::string contents(const std::string & file) {
    std::ifstream input(file, std::ios::binary);
    if (!input) throw std::runtime_error(file);
    return std::string(std::istreambuf_iterator<char>(input), {});
}

static double nll(const float * logits, int vocab, int token) {
    double mx = *std::max_element(logits, logits+vocab), denom=0;
    for (int j=0;j<vocab;++j) denom+=std::exp(double(logits[j])-mx);
    return mx+std::log(denom)-logits[token];
}

int main(int argc, char ** argv) {
    if (argc != 9) return 2; // decoder, mmproj, TSV, system-prompt file, component, mask, rank|loss, TSV output
    state v{"layer_out-",32}, d{"l_out-",28};
    bool vision = std::string(argv[5]) == "vision";
    auto & s = vision ? v : d;
    s.removed=parse_mask(argv[6]);
    bool rank = std::string(argv[7])=="rank";
    llama_backend_init();
    auto mp=llama_model_default_params(); mp.n_gpu_layers=99;
    auto *model=llama_model_load_from_file(argv[1],mp);
    if (!model) return 3;
    auto cp=llama_context_default_params(); cp.n_ctx=2048; cp.n_batch=512; cp.n_ubatch=512;
    cp.cb_eval=capture; cp.cb_eval_user_data=&d;
    auto *ctx=llama_init_from_model(model,cp);
    auto vp=mtmd_context_params_default(); vp.use_gpu=true; vp.warmup=false;
    vp.image_min_tokens=vp.image_max_tokens=225; vp.cb_eval=capture; vp.cb_eval_user_data=&v;
    auto *vc=mtmd_init_from_file(argv[2],model,vp);
    if (!ctx || !vc) return 4;
    auto *vocab=llama_model_get_vocab(model);
    int n_vocab=llama_vocab_n_tokens(vocab);
    std::string prompt="<|im_start|>system\n"+contents(argv[4])+"<|im_end|>\n<|im_start|>user\n"+
                       mtmd_default_marker()+"<|im_end|>\n<|im_start|>assistant\n";
    std::ifstream table(argv[3]);
    std::ofstream out(argv[8]);
    out<<std::setprecision(12);
    for (std::string line; std::getline(table,line);) {
        std::stringstream ss(line);
        std::string id,img,ref;
        std::getline(ss,id,'\t'); std::getline(ss,img,'\t'); std::getline(ss,ref,'\t');
        llama_memory_clear(llama_get_memory(ctx),true);
        s.visited.clear(); s.cos_sum.assign(s.depth,0); s.positions.assign(s.depth,0);
        auto bitmap=mtmd_helper_bitmap_init_from_file(vc,img.c_str(),false,mtmd_helper_init_opt_default());
        if (!bitmap.bitmap) return 5;
        const mtmd_bitmap * bitmaps[]={bitmap.bitmap};
        auto *chunks=mtmd_input_chunks_init();
        mtmd_input_text input{prompt.c_str(),prompt.size(),false,true};
        if (mtmd_tokenize(vc,chunks,&input,bitmaps,1)) return 6;
        llama_pos pos=0;
        s.collect=vision && rank;
        if (mtmd_helper_eval_chunks(vc,ctx,chunks,0,0,512,true,&pos)) return 7;
        s.collect=false;
        std::string label=contents(ref)+"<|im_end|>";
        std::vector<llama_token> tokens(label.size()+16);
        int n=llama_tokenize(vocab,label.c_str(),label.size(),tokens.data(),tokens.size(),false,true);
        if (n<=0 || n>int(tokens.size())) return 8;
        double loss=0;
        auto *step=llama_batch_ext_init(ctx);
        // Teacher forcing: score each target from its causal prefix, including EOS.
        // For LM cosine, measure the actual reference tokens (one valid position per
        // step). Every layer sees the exact same positions, including the final layer.
        s.collect=!vision && rank;
        for (int i=0;i<n;++i) {
            loss+=nll(llama_get_logits_ith(ctx,-1),n_vocab,tokens[i]);
            llama_batch_ext_clear(step);
            int idx=llama_batch_ext_add_token(step,0,tokens[i]);
            llama_batch_ext_set_pos(step,idx,&pos);
            llama_batch_ext_set_output_logits(step,idx,true);
            if (llama_process(ctx,LLAMA_PROCESS_TYPE_DECODE,step)) return 9;
            ++pos;
        }
        s.collect=false;
        if (s.removed!=s.visited) return 10;
        out<<id<<'\t'<<n<<'\t'<<loss/n;
        if (rank) for (int i=0;i<s.depth;++i) {
            if (!s.removed.count(i) && !s.positions[i]) return 11;
            out<<'\t'<<(s.positions[i]?s.cos_sum[i]/s.positions[i]:0);
        }
        out<<'\n'<<std::flush;
        llama_batch_ext_free(step); mtmd_input_chunks_free(chunks); mtmd_bitmap_free(bitmap.bitmap);
    }
    llama_free(ctx); mtmd_free(vc); llama_model_free(model); llama_backend_free();
}
