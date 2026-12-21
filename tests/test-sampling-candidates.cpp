// checks that the candidate path of common_sampler_sample (LLAMA_COMPACT_PENALTIES) gives the same result as the full path
// usage: test-sampling-candidates <vocab.gguf> [n_configs]

#include "llama.h"
#include "common.h"
#include "sampling.h"

#ifdef NDEBUG
#undef NDEBUG
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

static void set_compact(bool on) {
    if (on) {
        unsetenv("LLAMA_COMPACT_PENALTIES");
    } else {
        setenv("LLAMA_COMPACT_PENALTIES", "0", 1);
    }
}

static common_sampler * make_sampler(const llama_model * model, common_params_sampling params, bool compact) {
    set_compact(compact);
    common_sampler * res = common_sampler_init(model, params);
    set_compact(true);
    return res;
}

// what common_sampler_sample does without grammar, reasoning budget and backend sampling
struct full_path {
    std::vector<llama_token_data> cur;
    llama_token_data_array cur_p = {};

    llama_token sample(common_sampler * gsmpl, const float * logits, int32_t n_vocab) {
        cur.resize(n_vocab);
        for (int32_t i = 0; i < n_vocab; ++i) {
            cur[i] = llama_token_data{ i, logits[i], 0.0f };
        }
        cur_p = { cur.data(), cur.size(), -1, false };
        llama_sampler_apply(common_sampler_get(gsmpl), &cur_p);
        return cur_p.data[cur_p.selected].id;
    }
};

static bool same_array(const llama_token_data_array & a, const llama_token_data_array & b) {
    if (a.size != b.size || a.selected != b.selected || a.sorted != b.sorted) {
        return false;
    }
    for (size_t i = 0; i < a.size; ++i) {
        if (a.data[i].id != b.data[i].id ||
                memcmp(&a.data[i].logit, &b.data[i].logit, sizeof(float)) != 0 ||
                memcmp(&a.data[i].p,     &b.data[i].p,     sizeof(float)) != 0) {
            return false;
        }
    }
    return true;
}

struct stats {
    long rows     = 0;
    long admitted = 0; // rows that took the candidate path
    long second   = 0; // second verify rows, sampled after the accepted draft token
    long adm_rows = 0; // rows of admitted chains without forced ties
    long adm_fall = 0; // ... of which fell back to the full path
};

struct row_gen {
    std::mt19937 & rng;
    int32_t n_vocab;
    bool    ties; // coarse logits -> many exact ties

    void fill(std::vector<float> & logits, const std::vector<llama_token> & hist) {
        std::normal_distribution<float> base(0.0f, 2.0f);
        std::normal_distribution<float> hot(14.0f, 2.5f);
        std::uniform_int_distribution<int32_t> tok(0, n_vocab - 1);

        logits.resize(n_vocab);
        for (auto & v : logits) {
            v = base(rng);
        }
        for (int i = 0; i < 64; ++i) {
            logits[tok(rng)] = hot(rng);
        }
        // recent tokens are likely again, so the penalized ones sit near the top
        for (size_t i = 0; i < hist.size(); ++i) {
            if (rng() % 2 == 0) {
                logits[hist[i]] = hot(rng) + 1.0f;
            }
        }
        if (ties) {
            for (auto & v : logits) {
                v = std::round(v * 2.0f) / 2.0f;
            }
        }
    }
};

template<typename T>
static T pick(std::mt19937 & rng, std::initializer_list<T> values) {
    std::vector<T> v(values);
    return v[rng() % v.size()];
}

static common_params_sampling random_params(std::mt19937 & rng, int32_t n_vocab, bool & expect_admitted) {
    common_params_sampling p;

    p.seed  = rng();
    p.top_k = pick(rng, { 1, 2, 5, 20, 20, 40, 64, 100, 129, 200, 300 });
    p.top_p = pick(rng, { 1.0f, 0.95f, 0.95f, 0.8f, 0.5f });
    p.min_p = pick(rng, { 0.0f, 0.0f, 0.05f, 0.1f });
    p.temp  = pick(rng, { 0.0f, 0.6f, 0.6f, 1.0f, 1.5f });
    p.dynatemp_range  = pick(rng, { 0.0f, 0.0f, 0.0f, 0.5f });
    p.min_keep        = pick(rng, { 0, 0, 1, 5 });
    p.penalty_last_n  = pick(rng, { 0, 8, 64, 64, 256 });
    p.penalty_present = pick(rng, { 0.0f, 1.0f, 1.0f, 0.5f, 2.0f });
    p.penalty_freq    = pick(rng, { 0.0f, 0.0f, 0.1f, 0.5f });
    p.penalty_repeat  = pick(rng, { 1.0f, 1.0f, 1.1f, 1.5f });
    p.typ_p           = pick(rng, { 1.0f, 1.0f, 1.0f, 0.9f });
    p.xtc_probability = pick(rng, { 0.0f, 0.0f, 0.0f, 0.5f });
    p.xtc_threshold   = 0.1f;
    p.top_n_sigma     = pick(rng, { -1.0f, -1.0f, -1.0f, 1.5f });
    p.dry_multiplier  = pick(rng, { 0.0f, 0.0f, 0.0f, 0.8f });

    // penalties or biases that may raise a logit -> chain must not be admitted
    switch (rng() % 12) {
        case 0: p.penalty_repeat  = 0.8f;  break;
        case 1: p.penalty_present = -1.0f; break;
        default: break;
    }
    bool raises = false;

    std::uniform_int_distribution<int32_t> tok(0, n_vocab - 1);
    const int n_bias = pick(rng, { 0, 0, 3, 8 });
    for (int i = 0; i < n_bias; ++i) {
        p.logit_bias.push_back({ tok(rng), pick(rng, { -INFINITY, -5.0f, -0.5f, 0.0f }) });
    }
    if (n_bias > 0 && rng() % 6 == 0) {
        p.logit_bias.push_back({ tok(rng), 3.0f });
        raises = true;
    }

    switch (rng() % 4) {
        case 0: // default order
            break;
        case 1:
            p.samplers = { COMMON_SAMPLER_TYPE_TOP_K, COMMON_SAMPLER_TYPE_PENALTIES, COMMON_SAMPLER_TYPE_TOP_P, COMMON_SAMPLER_TYPE_MIN_P, COMMON_SAMPLER_TYPE_TEMPERATURE };
            break;
        case 2:
            p.samplers = { COMMON_SAMPLER_TYPE_PENALTIES, COMMON_SAMPLER_TYPE_TOP_K, COMMON_SAMPLER_TYPE_TOP_P, COMMON_SAMPLER_TYPE_MIN_P, COMMON_SAMPLER_TYPE_TEMPERATURE };
            break;
        default:
            std::shuffle(p.samplers.begin(), p.samplers.end(), rng);
            break;
    }

    // mirror of the admission rule, to check that admitted chains really take the path
    bool active_before_top_k = false;
    for (const auto type : p.samplers) {
        if (type == COMMON_SAMPLER_TYPE_TOP_K) {
            break;
        }
        switch (type) {
            case COMMON_SAMPLER_TYPE_DRY:         active_before_top_k |= p.dry_multiplier != 0.0f; break;
            case COMMON_SAMPLER_TYPE_TOP_N_SIGMA: active_before_top_k |= p.top_n_sigma > 0.0f; break;
            case COMMON_SAMPLER_TYPE_TYPICAL_P:   active_before_top_k |= p.typ_p < 1.0f; break;
            case COMMON_SAMPLER_TYPE_TOP_P:       active_before_top_k |= p.top_p < 1.0f; break;
            case COMMON_SAMPLER_TYPE_MIN_P:       active_before_top_k |= p.min_p > 0.0f; break;
            case COMMON_SAMPLER_TYPE_XTC:         active_before_top_k |= p.xtc_probability > 0.0f; break;
            case COMMON_SAMPLER_TYPE_TEMPERATURE: active_before_top_k = true; break;
            case COMMON_SAMPLER_TYPE_PENALTIES:
                raises |= p.penalty_last_n > 0 && (p.penalty_repeat < 1.0f || p.penalty_freq < 0.0f || p.penalty_present < 0.0f);
                break;
            default: break;
        }
    }
    bool dup_bias = false;
    for (size_t i = 0; i < p.logit_bias.size(); ++i) {
        for (size_t j = i + 1; j < p.logit_bias.size(); ++j) {
            dup_bias |= p.logit_bias[i].token == p.logit_bias[j].token;
        }
    }
    expect_admitted = !raises && !active_before_top_k && !dup_bias;

    return p;
}

// full path with LLAMA_COMPACT_PENALTIES=0 vs candidate path, both through MTP-like verify rounds with snapshots
static bool run_config(const llama_model * model, int32_t n_vocab, int cfg, std::mt19937 & rng, stats & st) {
    bool expect_admitted = false;
    const common_params_sampling params = random_params(rng, n_vocab, expect_admitted);

    common_sampler_ptr ref (make_sampler(model, params, false));
    common_sampler_ptr cand(make_sampler(model, params, true));

    row_gen gen = { rng, n_vocab, rng() % 4 == 0 };

    full_path full_ref;
    full_path full_cand;

    std::vector<float> row0;
    std::vector<float> row1;
    std::vector<llama_token> hist;

    long admitted = 0;
    long rows     = 0;

    // one row through both samplers, then accept the token in both
    auto step = [&](const std::vector<float> & logits, llama_token & out) {
        const llama_token id_ref = full_ref.sample(ref.get(), logits.data(), n_vocab);

        llama_token id_cand = common_sampler_sample_candidates(cand.get(), logits.data(), n_vocab);
        const llama_token_data_array * cand_p = nullptr;
        if (id_cand != LLAMA_TOKEN_NULL) {
            ++admitted;
            cand_p = common_sampler_get_candidates(cand.get(), false);
        } else {
            id_cand = full_cand.sample(cand.get(), logits.data(), n_vocab);
            cand_p = &full_cand.cur_p;
        }
        ++rows;

        if (id_ref != id_cand || !same_array(full_ref.cur_p, *cand_p)) {
            fprintf(stderr, "config %d row %ld: mismatch, ref %d cand %d (size %zu/%zu)\n",
                    cfg, rows, id_ref, id_cand, full_ref.cur_p.size, cand_p->size);
            return false;
        }

        common_sampler_accept(ref.get(),  id_ref, true);
        common_sampler_accept(cand.get(), id_ref, true);
        hist.push_back(id_ref);
        if (hist.size() > 48) {
            hist.erase(hist.begin());
        }
        out = id_ref;
        return true;
    };

    const int n_rounds = 24;
    for (int r = 0; r < n_rounds; ++r) {
        common_sampler_ptr save_ref (common_sampler_clone(ref.get()));
        common_sampler_ptr save_cand(common_sampler_clone(cand.get()));

        gen.fill(row0, hist);
        gen.fill(row1, hist);

        // draft: argmax of row 0, so it is often accepted and row 1 runs with the extended history
        const llama_token draft = (llama_token) (std::max_element(row0.begin(), row0.end()) - row0.begin());

        llama_token id0 = LLAMA_TOKEN_NULL;
        if (!step(row0, id0)) {
            return false;
        }
        if (id0 == draft) {
            llama_token id1 = LLAMA_TOKEN_NULL;
            if (!step(row1, id1)) {
                return false;
            }
            ++st.second;
        }

        // sometimes roll back to the snapshot like a rejected draft with a checkpoint restore
        if (rng() % 5 == 0) {
            common_sampler_copy(save_ref.get(),  ref.get());
            common_sampler_copy(save_cand.get(), cand.get());
            hist.clear();
        }
    }

    if (expect_admitted && admitted == 0 && !gen.ties) {
        fprintf(stderr, "config %d: admitted chain never took the candidate path\n", cfg);
        return false;
    }
    if (!expect_admitted && admitted > 0) {
        fprintf(stderr, "config %d: chain that is not admitted took the candidate path\n", cfg);
        return false;
    }

    st.rows     += rows;
    st.admitted += admitted;
    if (expect_admitted && !gen.ties) {
        st.adm_rows += rows;
        st.adm_fall += rows - admitted;
    }
    return true;
}

// the direct penalties path (idx == id) must give the same logits as the search path
static bool check_penalties_direct(std::mt19937 & rng) {
    const int32_t n_vocab = 5000;
    std::uniform_int_distribution<int32_t> tok(0, 99);
    std::normal_distribution<float> val(0.0f, 3.0f);

    for (int t = 0; t < 200; ++t) {
        const int32_t last_n  = pick(rng, { 1, 8, 64 });
        const float   repeat  = pick(rng, { 1.0f, 1.3f, 0.7f });
        const float   freq    = pick(rng, { 0.0f, 0.2f, -0.2f });
        const float   present = pick(rng, { 0.0f, 1.0f, -1.0f });

        set_compact(true);
        llama_sampler * direct = llama_sampler_init_penalties(n_vocab, last_n, repeat, freq, present);
        set_compact(false);
        llama_sampler * search = llama_sampler_init_penalties(n_vocab, last_n, repeat, freq, present);
        set_compact(true);

        const int n_acc = rng() % 100;
        for (int i = 0; i < n_acc; ++i) {
            const llama_token id = tok(rng);
            llama_sampler_accept(direct, id);
            llama_sampler_accept(search, id);
        }

        std::vector<llama_token_data> a(n_vocab);
        for (int32_t i = 0; i < n_vocab; ++i) {
            a[i] = { i, rng() % 3 == 0 ? 0.0f : val(rng), 0.0f };
        }
        std::vector<llama_token_data> b = a;
        std::vector<llama_token_data> c = a;
        std::shuffle(c.begin(), c.end(), rng); // direct sampler on shuffled data falls back to the search loop

        llama_token_data_array pa = { a.data(), a.size(), -1, true };
        llama_token_data_array pb = { b.data(), b.size(), -1, true };
        llama_token_data_array pc = { c.data(), c.size(), -1, true };
        llama_sampler_apply(direct, &pa);
        llama_sampler_apply(search, &pb);
        llama_sampler_apply(direct, &pc);

        std::vector<float> by_id(n_vocab);
        for (const auto & d : c) {
            by_id[d.id] = d.logit;
        }
        for (int32_t i = 0; i < n_vocab; ++i) {
            if (memcmp(&a[i].logit, &b[i].logit, sizeof(float)) != 0 || memcmp(&a[i].logit, &by_id[i], sizeof(float)) != 0) {
                fprintf(stderr, "penalties: token %d differs\n", i);
                return false;
            }
        }
        if (pa.sorted != pb.sorted || pa.sorted != pc.sorted) {
            return false;
        }

        llama_sampler_free(direct);
        llama_sampler_free(search);
    }
    return true;
}

// rough CPU cost per row with full vocabulary and Ollama-like sampling
static void bench(const llama_model * model) {
    const int32_t n_vocab = 248320; // Qwen3.5-35B-A3B head
    common_params_sampling p;
    p.seed            = 42;
    p.top_k           = 20;
    p.top_p           = 0.95f;
    p.min_p           = 0.0f;
    p.temp            = 0.6f;
    p.penalty_last_n  = 64;
    p.penalty_present = 1.0f;

    std::mt19937 rng(7);
    row_gen gen = { rng, n_vocab, false };

    std::vector<std::vector<float>> rows(16);
    std::vector<llama_token> hist;
    for (auto & r : rows) {
        gen.fill(r, hist);
    }

    for (int mode = 0; mode < 3; ++mode) {
        common_sampler_ptr s(make_sampler(model, p, mode != 0));
        for (int i = 0; i < 64; ++i) {
            common_sampler_accept(s.get(), (llama_token) (rng() % n_vocab), true);
        }
        full_path full;
        const int n = 200;
        int n_full = 0;
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < n; ++i) {
            const auto & r = rows[i % rows.size()];
            llama_token id = LLAMA_TOKEN_NULL;
            if (mode == 2) {
                id = common_sampler_sample_candidates(s.get(), r.data(), n_vocab);
            }
            if (id == LLAMA_TOKEN_NULL) {
                id = full.sample(s.get(), r.data(), n_vocab);
                ++n_full;
            }
            common_sampler_accept(s.get(), id, true);
        }
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / n;
        const char * name[] = { "full path, old penalties", "full path, direct penalties", "candidate path" };
        printf("bench: %-28s %.3f ms/row (n_vocab %d, top_k 20, presence 1, last_n 64, full rows %d/%d)\n", name[mode], ms, n_vocab, n_full, n);
    }
}

int main(int argc, char ** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s <vocab.gguf> [n_configs]\n", argv[0]);
        return 1;
    }
    const int n_configs = argc > 2 ? atoi(argv[2]) : 300;

    llama_backend_init();

    auto mparams = llama_model_default_params();
    mparams.vocab_only = true;
    llama_model * model = llama_model_load_from_file(argv[1], mparams);
    if (!model) {
        fprintf(stderr, "failed to load %s\n", argv[1]);
        return 1;
    }
    const int32_t n_vocab_model = llama_vocab_n_tokens(llama_model_get_vocab(model));

    std::mt19937 rng(1234);

    if (!check_penalties_direct(rng)) {
        return 1;
    }
    printf("penalties direct path: ok\n");

    stats st;
    for (int cfg = 0; cfg < n_configs; ++cfg) {
        // mostly short rows for speed, every 10th row with the full vocabulary
        const int32_t n_vocab = cfg % 10 == 0 ? n_vocab_model : pick(rng, { 2048, 8192, 32768 });
        if (!run_config(model, n_vocab, cfg, rng, st)) {
            return 1;
        }
    }
    printf("configs %d, rows %ld (second verify rows %ld), candidate path %ld, full path %ld: all identical\n",
            n_configs, st.rows, st.second, st.admitted, st.rows - st.admitted);
    printf("admitted chains without forced ties: %ld rows, %ld fell back\n", st.adm_rows, st.adm_fall);

    bench(model);

    llama_model_free(model);
    llama_backend_free();

    return 0;
}
