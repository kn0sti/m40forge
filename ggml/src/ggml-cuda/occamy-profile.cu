// GpuProfile: per-device hardware facts and occamy feature gates (see occamy-profile.cuh).
#include "occamy-profile.cuh"
#include "common.cuh"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <set>
#include <string>

namespace {

struct feature_name { uint32_t bit; const char * name; };

constexpr feature_name k_feature_names[] = {
    { GGML_CUDA_OCCAMY_F_MOE,              "moe"              },
    { GGML_CUDA_OCCAMY_F_GDN,              "gdn"              },
    { GGML_CUDA_OCCAMY_F_FA,               "fa"               },
    { GGML_CUDA_OCCAMY_F_Q2_COHORT,        "q2_cohort"        },
    { GGML_CUDA_OCCAMY_F_GDN_Q8,           "gdn_q8"           },
    { GGML_CUDA_OCCAMY_F_STATE_DIRECT,     "state_direct"     },
    { GGML_CUDA_OCCAMY_F_FA_SPARSE,        "fa_sparse"        },
    { GGML_CUDA_OCCAMY_F_FA_GEMM,          "fa_gemm"          },
    { GGML_CUDA_OCCAMY_F_COMPACT,          "compact"          },
    { GGML_CUDA_OCCAMY_F_HEAD_ROWPACK,     "head_rowpack"     },
    { GGML_CUDA_OCCAMY_F_XMAD_MMVQ,        "xmad_mmvq"        },
    { GGML_CUDA_OCCAMY_F_XMAD_MMQ,         "xmad_mmq"         },
    { GGML_CUDA_OCCAMY_F_MMQ_COMPACT,      "mmq_compact"      },
    { GGML_CUDA_OCCAMY_F_MAXWELL_FUSION,   "maxwell_fusion"   },
    { GGML_CUDA_OCCAMY_F_GATE_COPY,        "gate_copy"        },
    { GGML_CUDA_OCCAMY_F_GATE_Q8X2,        "gate_q8x2"        },
    { GGML_CUDA_OCCAMY_F_ROUTE8,           "route8"           },
    { GGML_CUDA_OCCAMY_F_GDN_SMEM_PREFILL, "gdn_smem_prefill" },
    { GGML_CUDA_OCCAMY_F_HC_UP,            "hc_up"            },
    { GGML_CUDA_OCCAMY_F_MOE_Q4,           "moe_q4"           },
};
static_assert(sizeof(k_feature_names)/sizeof(k_feature_names[0]) == GGML_CUDA_OCCAMY_F_COUNT_, "feature name table");

constexpr uint32_t k_all = (1u << GGML_CUDA_OCCAMY_F_COUNT_) - 1;

// arch-neutral paths released on non-Maxwell devices by GGML_CUDA_OCCAMY_PASCAL=1 (no XMAD code, no prefill tuning)
constexpr uint32_t k_pascal_default =
    GGML_CUDA_OCCAMY_F_MOE | GGML_CUDA_OCCAMY_F_GDN | GGML_CUDA_OCCAMY_F_FA | GGML_CUDA_OCCAMY_F_Q2_COHORT |
    GGML_CUDA_OCCAMY_F_FA_SPARSE | GGML_CUDA_OCCAMY_F_FA_GEMM | GGML_CUDA_OCCAMY_F_COMPACT |
    GGML_CUDA_OCCAMY_F_HEAD_ROWPACK | GGML_CUDA_OCCAMY_F_GATE_COPY | GGML_CUDA_OCCAMY_F_GATE_Q8X2 |
    GGML_CUDA_OCCAMY_F_HC_UP | GGML_CUDA_OCCAMY_F_MOE_Q4;

// other cc 5.x: what ran there before the profile (the ungated fused kernels and the XMAD MMVQ knob)
constexpr uint32_t k_maxwell_default =
    GGML_CUDA_OCCAMY_F_MOE | GGML_CUDA_OCCAMY_F_GDN | GGML_CUDA_OCCAMY_F_FA | GGML_CUDA_OCCAMY_F_XMAD_MMVQ |
    GGML_CUDA_OCCAMY_F_HC_UP | GGML_CUDA_OCCAMY_F_MOE_Q4;

ggml_cuda_occamy_profile g_profiles[GGML_CUDA_MAX_DEVICES];
std::once_flag           g_once;
std::atomic<uint32_t>    g_blocked_logged[GGML_CUDA_MAX_DEVICES];

int env_int(const char * name, int def) {
    const char * e = getenv(name);
    return e && *e ? atoi(e) : def;
}

std::string features_str(uint32_t f) {
    std::string s;
    for (const feature_name & fn : k_feature_names) {
        if (f & fn.bit) {
            if (!s.empty()) {
                s += ',';
            }
            s += fn.name;
        }
    }
    return s.empty() ? "none" : s;
}

uint32_t feature_bit(const std::string & name) {
    if (name == "all")  { return k_all; }
    if (name == "none") { return 0; }
    for (const feature_name & fn : k_feature_names) {
        if (name == fn.name) {
            return fn.bit;
        }
    }
    return 0;
}

// "+a,-b" edits base, "a,b" (first item without sign) or "0x..." replaces it
uint32_t parse_features(const char * s, uint32_t base, const char * env_name) {
    if (s[0] == '0' && (s[1] == 'x' || s[1] == 'X')) {
        return (uint32_t) strtoul(s, nullptr, 16) & k_all;
    }
    uint32_t f = (s[0] == '+' || s[0] == '-') ? base : 0;
    std::string item;
    for (const char * p = s; ; ++p) {
        if (*p == ',' || *p == '\0') {
            if (!item.empty()) {
                const char sign = item[0];
                const std::string name = (sign == '+' || sign == '-') ? item.substr(1) : item;
                const uint32_t bit = feature_bit(name);
                if (bit == 0 && name != "none") {
                    fprintf(stderr, "occamy-profile: %s: unknown feature '%s' ignored\n", env_name, name.c_str());
                } else if (sign == '-') {
                    f &= ~bit;
                } else if (name == "none") {
                    f = 0;
                } else {
                    f |= bit;
                }
            }
            item.clear();
            if (*p == '\0') {
                break;
            }
        } else if (*p != ' ') {
            item += *p;
        }
    }
    return f;
}

void init_profile(int id, ggml_cuda_occamy_profile & p) {
    const auto & dev = ggml_cuda_info().devices[id];
    p.device          = id;
    p.physical_device = dev.physical_device;
    p.cc              = dev.cc;
    p.sass            = ggml_cuda_highest_compiled_arch(dev.cc);
    p.nsm             = dev.nsm;
    p.smem_per_block  = dev.smpb;
    p.smem_per_block_optin = dev.smpbo;

    const bool nvidia = GGML_CUDA_CC_IS_NVIDIA(p.cc);
    p.dp4a      = nvidia && p.cc >= GGML_CUDA_CC_DP4A;
    p.fast_fp16 = fast_fp16_available(p.cc);
    p.maxwell   = nvidia && p.cc >= 500 && p.cc < GGML_CUDA_CC_PASCAL;
    p.certified = nvidia && p.cc == 520;

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    const int pd = p.physical_device;
    int v = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&p.regs_per_sm,        cudaDevAttrMaxRegistersPerMultiprocessor, pd));
    CUDA_CHECK(cudaDeviceGetAttribute(&p.regs_per_block,     cudaDevAttrMaxRegistersPerBlock, pd));
    CUDA_CHECK(cudaDeviceGetAttribute(&v,                    cudaDevAttrMaxSharedMemoryPerMultiprocessor, pd));
    p.smem_per_sm = (size_t) v;
    CUDA_CHECK(cudaDeviceGetAttribute(&p.l2_bytes,           cudaDevAttrL2CacheSize, pd));
    CUDA_CHECK(cudaDeviceGetAttribute(&p.max_threads_per_sm, cudaDevAttrMaxThreadsPerMultiProcessor, pd));
    CUDA_CHECK(cudaDeviceGetAttribute(&p.max_blocks_per_sm,  cudaDevAttrMaxBlocksPerMultiprocessor, pd));
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, pd));
    snprintf(p.name, sizeof(p.name), "%.*s", (int) sizeof(p.name) - 1, prop.name);
#endif

    p.allowed = k_all;
    if (!(p.certified && p.sass == 520)) {
        p.allowed &= ~GGML_CUDA_OCCAMY_F_XMAD_MMQ;   // the XMAD MMQ tiles exist only in sm_52 SASS
    }
    if (!p.maxwell) {
        p.allowed &= ~GGML_CUDA_OCCAMY_F_XMAD_MMVQ;  // Maxwell knob: XMAD emulation instead of __dp4a elsewhere
    }

    uint32_t def = 0;
    if (p.certified) {
        def = k_all;
        if (p.sass != 520) {
            def &= ~GGML_CUDA_OCCAMY_F_MMQ_COMPACT;  // as before: compact tiles only with sm_52 SASS
        }
    } else if (p.maxwell) {
        def = k_maxwell_default;
    } else if (ggml_cuda_occamy_pascal_mode() >= 1) {
        def = k_pascal_default;
    }

    char env_name[64];
    snprintf(env_name, sizeof(env_name), "GGML_CUDA_OCCAMY_DEV%d_FEATURES", id);
    uint32_t want = def;
    if (const char * e = getenv(env_name); e && *e) {
        want = parse_features(e, def, env_name);
    }
    p.features = want & p.allowed;
    if (want & ~p.allowed) {
        fprintf(stderr, "occamy-profile: device %d cc %d: %s dropped (not runnable with this build on this device)\n",
                id, p.cc, features_str(want & ~p.allowed).c_str());
    }

    p.q2_cohort_x = p.nsm;
    snprintf(env_name, sizeof(env_name), "GGML_CUDA_OCCAMY_DEV%d_Q2X", id);
    const int q2x = env_int(env_name, 0);
    if (q2x > 0) {
        p.q2_cohort_x = q2x;
    }

    fprintf(stderr, "occamy-profile: device %d \"%s\" cc %d sass %d nsm %d regs/SM %d smem/SM %zu smem/block %zu/%zu "
            "l2 %d dp4a %d class %s pascal %d q2x %d features 0x%05x [%s]\n",
            id, p.name, p.cc, p.sass, p.nsm, p.regs_per_sm, p.smem_per_sm, p.smem_per_block, p.smem_per_block_optin,
            p.l2_bytes, (int) p.dp4a, p.certified ? "maxwell-cert" : p.maxwell ? "maxwell" : "other",
            ggml_cuda_occamy_pascal_mode(), p.q2_cohort_x, (unsigned) p.features, features_str(p.features).c_str());
}

void init_all() {
    const int n = ggml_cuda_info().device_count;
    for (int id = 0; id < n && id < GGML_CUDA_MAX_DEVICES; ++id) {
        init_profile(id, g_profiles[id]);
    }
}

} // namespace

int ggml_cuda_occamy_pascal_mode() {
    static const int mode = env_int("GGML_CUDA_OCCAMY_PASCAL", 0);
    return mode;
}

const ggml_cuda_occamy_profile & ggml_cuda_occamy_get_profile(int device) {
    std::call_once(g_once, init_all);
    GGML_ASSERT(device >= 0 && device < ggml_cuda_info().device_count && device < GGML_CUDA_MAX_DEVICES);
    return g_profiles[device];
}

bool ggml_cuda_occamy_has(int device, uint32_t features) {
    return (ggml_cuda_occamy_get_profile(device).features & features) == features;
}

bool ggml_cuda_occamy_allows(int device, uint32_t features, const char * what) {
    const ggml_cuda_occamy_profile & p = ggml_cuda_occamy_get_profile(device);
    const uint32_t missing = features & ~p.features;
    if (missing == 0) {
        return true;
    }
    std::atomic<uint32_t> & logged = g_blocked_logged[device];
    if ((logged.load(std::memory_order_relaxed) & missing) != missing &&
            (logged.fetch_or(missing) & missing) != missing) {
        char hint[96];
        if ((p.allowed & missing) != missing) {
            snprintf(hint, sizeof(hint), "not runnable with this build on this device");
        } else if (!p.maxwell && !p.certified && ggml_cuda_occamy_pascal_mode() == 0) {
            snprintf(hint, sizeof(hint), "GGML_CUDA_OCCAMY_PASCAL=1 releases the arch-neutral paths");
        } else {
            snprintf(hint, sizeof(hint), "force with GGML_CUDA_OCCAMY_DEV%d_FEATURES=+name", device);
        }
        fprintf(stderr, "occamy-profile: device %d cc %d: %s blocked (feature %s off; %s)\n",
                device, p.cc, what, features_str(missing).c_str(), hint);
    }
    return false;
}

static bool log_lines_on() {
    static const bool on = env_int("GGML_CUDA_OCCAMY_LOG_REJECT", 1) != 0;
    return on;
}

void ggml_cuda_occamy_log_engaged(const char * what, int device) {
    if (!log_lines_on()) {
        return;
    }
    struct seen_t { const char * what; int device; };
    static thread_local seen_t cache[16];
    static thread_local int n_cache = 0;
    for (int k = 0; k < n_cache; ++k) {
        if (cache[k].what == what && cache[k].device == device) {
            return;
        }
    }
    if (n_cache < 16) {
        cache[n_cache++] = { what, device };
    }
    static std::mutex mtx;
    static std::set<std::string> printed;
    std::lock_guard<std::mutex> lk(mtx);
    if (printed.insert(std::string(what) + '\n' + std::to_string(device)).second) {
        fprintf(stderr, "occamy-profile: device %d: %s engaged\n", device, what);
    }
}

void ggml_cuda_occamy_log_reject(const char * tag, int device, const char * why) {
    if (!log_lines_on()) {
        return;
    }
    // fast path: the reasons are string literals, a repeat hits this small per-thread cache
    struct seen_t { const char * tag; int device; const char * why; };
    static thread_local seen_t cache[16];
    static thread_local int n_cache = 0;
    for (int k = 0; k < n_cache; ++k) {
        if (cache[k].why == why && cache[k].device == device && cache[k].tag == tag) {
            return;
        }
    }
    if (n_cache < 16) {
        cache[n_cache++] = { tag, device, why };
    }
    static std::mutex mtx;
    static std::set<std::string> printed;
    std::lock_guard<std::mutex> lk(mtx);
    if (printed.insert(std::string(tag) + '\n' + std::to_string(device) + '\n' + why).second) {
        fprintf(stderr, "%s: window rejected: %s (device %d)\n", tag, why, device);
    }
}
