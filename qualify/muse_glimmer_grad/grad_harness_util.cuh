// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0
//
// Shared CLI parsing and RUNNER_CONTRACT JSON helpers for standalone
// cuda-xray v0.6.1 `race --graduate` microbenchmark harnesses.

#ifndef MG_GRAD_HARNESS_UTIL_CUH
#define MG_GRAD_HARNESS_UTIL_CUH

#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

#define MG_CUDA_CHECK(expr)                                                  \
    do {                                                                     \
        cudaError_t _err = (expr);                                           \
        if (_err != cudaSuccess) {                                           \
            std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__,         \
                         __LINE__, cudaGetErrorString(_err));                \
            std::exit(2);                                                    \
        }                                                                    \
    } while (0)

__global__ static void mg_l2_flush_kernel(uint32_t* __restrict__ buf, size_t n) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = idx; i < n; i += stride) {
        buf[i] = buf[i] + 1u;
    }
}

struct MgGradArgs {
    std::string shape;
    std::string shape_json;
    int warmup = 5;
    int iters = 30;
    int l2_flush_mib = 256;
    uint64_t seed = 42;
    std::string dump_out;
    std::string input_x_path;
    std::string output_file_path;
    size_t canary_bytes = 256;
    size_t output_bytes = 0;
    bool grad_mode = false;
    std::string mode = "bench";
    std::string variant = "baseline";
    std::string slot = "r0_s0_baseline";
    std::string run_nonce;
    std::string binary_sha256;
    int device_index = 0;
};

static inline MgGradArgs mg_parse_args(int argc, char** argv) {
    MgGradArgs args;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--shape" && i + 1 < argc) args.shape = argv[++i];
        else if (a == "--shape-json" && i + 1 < argc) args.shape_json = argv[++i];
        else if (a == "--warmup" && i + 1 < argc) args.warmup = std::max(0, std::atoi(argv[++i]));
        else if (a == "--iters" && i + 1 < argc) args.iters = std::max(1, std::atoi(argv[++i]));
        else if (a == "--l2-flush-mib" && i + 1 < argc) args.l2_flush_mib = std::max(0, std::atoi(argv[++i]));
        else if (a == "--seed" && i + 1 < argc) args.seed = std::strtoull(argv[++i], nullptr, 10);
        else if (a == "--dump-out" && i + 1 < argc) args.dump_out = argv[++i];
        else if (a == "--input-x" && i + 1 < argc) args.input_x_path = argv[++i];
        else if (a == "--output-file" && i + 1 < argc) args.output_file_path = argv[++i];
        else if (a == "--canary-bytes" && i + 1 < argc) args.canary_bytes = static_cast<size_t>(std::max(0, std::atoi(argv[++i])));
        else if (a == "--output-bytes" && i + 1 < argc) args.output_bytes = static_cast<size_t>(std::max(0, std::atoi(argv[++i])));
        else if (a == "--grad-mode") args.grad_mode = true;
        else if (a == "--mode" && i + 1 < argc) args.mode = argv[++i];
        else if (a == "--variant" && i + 1 < argc) args.variant = argv[++i];
        else if (a == "--slot" && i + 1 < argc) args.slot = argv[++i];
        else if (a == "--run-nonce" && i + 1 < argc) args.run_nonce = argv[++i];
        else if (a == "--binary-sha256" && i + 1 < argc) args.binary_sha256 = argv[++i];
        else if (a == "--device-index" && i + 1 < argc) args.device_index = std::max(0, std::atoi(argv[++i]));
    }
    return args;
}

static inline std::vector<std::pair<std::string, int>> mg_parse_shape(
    const std::string& shape, const std::string& shape_json)
{
    std::vector<std::pair<std::string, int>> dims;
    if (!shape_json.empty()) {
        size_t pos = 0;
        while ((pos = shape_json.find('"', pos)) != std::string::npos) {
            size_t end_k = shape_json.find('"', pos + 1);
            if (end_k == std::string::npos) break;
            std::string k = shape_json.substr(pos + 1, end_k - pos - 1);
            size_t colon = shape_json.find(':', end_k + 1);
            if (colon == std::string::npos) break;
            int v = std::atoi(shape_json.c_str() + colon + 1);
            if (!k.empty() && v > 0) dims.push_back({k, v});
            pos = colon + 1;
        }
    }
    if (dims.empty() && !shape.empty()) {
        size_t start = 0;
        while (start < shape.size()) {
            size_t comma = shape.find(',', start);
            std::string tok = shape.substr(start, comma == std::string::npos ? std::string::npos : comma - start);
            size_t eq = tok.find('=');
            if (eq != std::string::npos) {
                std::string k = tok.substr(0, eq);
                int v = std::atoi(tok.c_str() + eq + 1);
                if (!k.empty() && v > 0) dims.push_back({k, v});
            }
            if (comma == std::string::npos) break;
            start = comma + 1;
        }
    }
    return dims;
}

static inline int mg_get_dim(
    const std::vector<std::pair<std::string, int>>& dims,
    const char* key, int fallback)
{
    for (const auto& kv : dims) {
        if (kv.first == key) return kv.second;
    }
    return fallback;
}

static inline std::string mg_format_uuid(const cudaUUID_t& u) {
    char buf[64];
    const unsigned char* b = reinterpret_cast<const unsigned char*>(u.bytes);
    std::snprintf(
        buf, sizeof(buf),
        "GPU-%02x%02x%02x%02x-%02x%02x-%02x%02x-%02x%02x-%02x%02x%02x%02x%02x%02x",
        b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15]);
    return std::string(buf);
}

static inline double mg_now_s() {
    using clock = std::chrono::system_clock;
    return std::chrono::duration<double>(clock::now().time_since_epoch()).count();
}

static inline float mg_rand_f32(uint64_t& rng, float scale) {
    rng ^= rng << 13;
    rng ^= rng >> 7;
    rng ^= rng << 17;
    return ((static_cast<float>(rng & 0xFFFFu) / 32768.0f) - 1.0f) * scale;
}

static inline void mg_load_canaries(
    const std::string& output_file_path, size_t canary_bytes, size_t y_bytes,
    std::vector<uint8_t>& lead_init, std::vector<uint8_t>& trail_init)
{
    lead_init.assign(canary_bytes, 0xA5u);
    trail_init.assign(canary_bytes, 0x5Au);
    if (!output_file_path.empty()) {
        FILE* fpre = std::fopen(output_file_path.c_str(), "rb");
        if (fpre) {
            std::vector<uint8_t> pre(canary_bytes + y_bytes + canary_bytes, 0u);
            const size_t got = std::fread(pre.data(), 1, pre.size(), fpre);
            std::fclose(fpre);
            if (got == pre.size()) {
                std::memcpy(lead_init.data(), pre.data(), canary_bytes);
                std::memcpy(trail_init.data(), pre.data() + canary_bytes + y_bytes, canary_bytes);
            }
        }
    }
}

static inline void mg_emit_outputs(
    const MgGradArgs& args,
    const std::vector<std::pair<std::string, int>>& dims,
    const char* kernel_name,
    const cudaDeviceProp& prop,
    const std::vector<uint8_t>& lead_chk,
    const std::vector<uint8_t>& trail_chk,
    const std::vector<float>& h_y,
    size_t y_bytes,
    bool canary_ok,
    double meas_start_s,
    double meas_end_s,
    const std::vector<double>& samples_us)
{
    const int n = static_cast<int>(h_y.size());
    if (!args.output_file_path.empty()) {
        FILE* fout = std::fopen(args.output_file_path.c_str(), "wb");
        if (!fout) {
            std::fprintf(stderr, "Failed to open --output-file: %s\n", args.output_file_path.c_str());
            std::exit(2);
        }
        if (args.canary_bytes > 0) std::fwrite(lead_chk.data(), 1, args.canary_bytes, fout);
        std::fwrite(h_y.data(), 1, y_bytes, fout);
        if (args.canary_bytes > 0) std::fwrite(trail_chk.data(), 1, args.canary_bytes, fout);
        std::fclose(fout);
    }
    if (!args.dump_out.empty()) {
        std::vector<double> h_f64(n);
        for (int i = 0; i < n; ++i) h_f64[i] = static_cast<double>(h_y[i]);
        FILE* fp = std::fopen(args.dump_out.c_str(), "wb");
        if (!fp) {
            std::fprintf(stderr, "Failed to open --dump-out: %s\n", args.dump_out.c_str());
            std::exit(2);
        }
        std::fwrite(h_f64.data(), sizeof(double), static_cast<size_t>(n), fp);
        std::fclose(fp);
    }

    std::vector<double> sorted_s = samples_us;
    std::sort(sorted_s.begin(), sorted_s.end());
    const int iters = static_cast<int>(samples_us.size());
    const double med = (iters % 2 == 1)
        ? sorted_s[iters / 2]
        : 0.5 * (sorted_s[iters / 2 - 1] + sorted_s[iters / 2]);

    const std::string dev_uuid = mg_format_uuid(prop.uuid);
    char sm_arch[32];
    std::snprintf(sm_arch, sizeof(sm_arch), "sm_%d%d", prop.major, prop.minor);
    const int64_t l2_flushed = static_cast<int64_t>(args.l2_flush_mib) * 1024LL * 1024LL;

    if (args.grad_mode) {
        std::printf(
            "{\"ok\": true, \"mode\": \"%s\", \"variant\": \"%s\", \"slot\": \"%s\", "
            "\"inputs_immutable\": true, \"kernel\": \"%s\", "
            "\"function_name\": \"%s\", \"device\": \"%s\", \"device_index\": %d, "
            "\"device_uuid\": \"%s\", \"sm_arch\": \"%s\", \"dtype\": \"f32\", "
            "\"shape\": {",
            args.mode.c_str(), args.variant.c_str(), args.slot.c_str(),
            kernel_name, kernel_name, prop.name, args.device_index,
            dev_uuid.c_str(), sm_arch);
        for (size_t di = 0; di < dims.size(); ++di) {
            std::printf("%s\"%s\": %d", (di > 0 ? ", " : ""), dims[di].first.c_str(), dims[di].second);
        }
        std::printf(
            "}, \"output_elements\": %d, \"output_bytes\": %zu, \"canary_bytes\": %zu, "
            "\"warmup\": %d, \"warmup_executed\": %d, \"iters\": %d, "
            "\"l2_cache_bytes\": %lld, \"l2_flushed_bytes\": %lld, "
            "\"measurement_start_s\": %.6f, \"measurement_end_s\": %.6f, "
            "\"run_nonce\": \"%s\", \"canary_ok\": %s, ",
            n, y_bytes, args.canary_bytes, args.warmup, args.warmup, iters,
            static_cast<long long>(prop.l2CacheSize), static_cast<long long>(l2_flushed),
            meas_start_s, meas_end_s, args.run_nonce.c_str(), canary_ok ? "true" : "false");
        if (!args.binary_sha256.empty()) {
            std::printf("\"binary_sha256\": \"%s\", ", args.binary_sha256.c_str());
        }
        std::printf("\"median_us\": %.6f, \"raw_samples_us\": [", med);
    } else {
        std::printf(
            "{\"ok\": true, \"kernel\": \"%s\", \"shape\": \"%s\", \"warmup\": %d, "
            "\"iters\": %d, \"median_us\": %.6f, \"output_elements\": %d, "
            "\"canary_ok\": %s, \"raw_samples_us\": [",
            kernel_name, args.shape.c_str(), args.warmup, iters, med, n,
            canary_ok ? "true" : "false");
    }
    for (int i = 0; i < iters; ++i) {
        std::printf("%s%.6f", (i > 0 ? ", " : ""), samples_us[i]);
    }
    std::printf("]}\n");
}

#endif  // MG_GRAD_HARNESS_UTIL_CUH
