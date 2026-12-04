// Replay the two production cubins against finite, exactly cancelling IQ1_S inputs.
#include <cuda.h>
#include "ds_kernels.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

static void check(CUresult status) {
    if (status != CUDA_SUCCESS) {
        const char* reason = nullptr;
        cuGetErrorString(status, &reason);
        throw std::runtime_error(reason ? reason : "CUDA driver error");
    }
}

template <class T>
static CUdeviceptr upload(const std::vector<T>& host) {
    CUdeviceptr device;
    const size_t bytes = host.size() * sizeof(T);
    check(cuMemAlloc(&device, bytes));
    check(cuMemcpyHtoD(device, host.data(), bytes));
    return device;
}

// Values here are far from BF16 midpoints. Round a binary32 oracle to nearest even.
static unsigned bf16(double value) {
    const auto bits = std::bit_cast<uint32_t>(static_cast<float>(value));
    return (bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16;
}

struct MixWitness {
    std::string directory;
    unsigned expected;
    bool bounded;
};

static void readMatrix(const std::string& path, std::vector<uint8_t>& buffer) {
    std::ifstream file(path, std::ios::binary);
    if (!file.read(reinterpret_cast<char*>(buffer.data()), buffer.size()) || file.peek() != EOF)
        throw std::runtime_error("invalid witness matrix: " + path);
}

static void replay(const char* cubin, const char* entry, bool grouped, const MixWitness* mix) {
    CUmodule module;
    CUfunction kernel;
    check(cuModuleLoad(&module, cubin));
    check(cuModuleGetFunction(&kernel, module, entry));
    int width = 5120, rows = 2304, topK = 6, expertCount = 384;
    const int batch = grouped ? 6 : 1;
    int routes = batch * topK;
    size_t decodeRoutes = routes;
    float limit = 10;
    bool tensor = false;

    // Code zero, header zero: every ternary digit is -1, delta is +1/8.
    // The little-endian FP16 block scale is 4. Every weight equals -7/2.
    std::vector<uint8_t> weights(rows * (width / 256) * 50);
    for (size_t off = 0; off < weights.size(); off += 50) weights[off + 1] = 0x44;
    auto upWeights = weights;
    if (mix) {
        readMatrix(mix->directory + "/w1", weights);
        readMatrix(mix->directory + "/w3", upWeights);
    }
    std::vector<CUdeviceptr> matrices;
    std::vector<DsGgufExpertPtrs> experts(expertCount);
    for (int i = 0; i < topK; ++i) {
        const auto gate = upload(weights);
        const auto up = upload(upWeights);
        matrices.insert(matrices.end(), {gate, up});
        experts[i] = {reinterpret_cast<const uint8_t*>(gate), nullptr,
                      reinterpret_cast<const uint8_t*>(up), DS_GGUF_IQ1_S, 0, DS_GGUF_IQ1_S, 1};
    }
    auto descriptors = upload(experts);

    // Six distinct experts per token; each verifier group contains one row per token.
    std::vector<int32_t> plan;
    if (grouped) {
        plan.push_back(topK);
        for (int e = 0; e < topK; ++e)
            for (int token = 0; token < batch; ++token) plan.push_back(token * topK + e);
        for (int e = 0; e < topK; ++e) plan.insert(plan.end(), {e, e * batch, batch});
    } else {
        for (int e = 0; e < topK; ++e) plan.push_back(e);
    }
    auto routing = upload(plan);
    std::vector<uint16_t> activations(batch * width);
    std::vector<uint16_t> result(routes * rows);
    auto input = upload(activations);
    auto output = upload(result);
    void* decodeArgs[] = {&input, &routing, &descriptors, &output, &decodeRoutes,
                          &topK, &width, &rows, &expertCount, &limit};
    void* verifyArgs[] = {&input, &descriptors, &routing, &output, &routes,
                          &topK, &rows, &width, &limit, &tensor};

    auto launch = [&] {
        check(cuMemcpyHtoD(input, activations.data(), activations.size() * sizeof(uint16_t)));
        check(cuMemsetD16(output, 0x5555, result.size()));
        check(cuLaunchKernel(kernel, rows / 4, routes, 1, 128, 1, 1, 0, nullptr,
                             grouped ? verifyArgs : decodeArgs, nullptr));
        check(cuMemcpyDtoH(result.data(), output, result.size() * sizeof(uint16_t)));
    };
    if (mix && mix->bounded) {
        // Decode reads the first row of the six-token fixture.
        std::ifstream values(mix->directory + "/bounded-input.bf16", std::ios::binary);
        if (!values.read(reinterpret_cast<char*>(activations.data()), activations.size() * sizeof(uint16_t)))
            throw std::runtime_error("incomplete bounded input");
        launch();
        const std::string entryName = grouped ? "grouped" : "decode";
        std::ofstream dump(mix->directory + "/bounded-" + entryName + ".bf16", std::ios::binary);
        dump.exceptions(std::ios::badbit | std::ios::failbit);
        dump.write(reinterpret_cast<const char*>(result.data()), result.size() * sizeof(uint16_t));
        dump.close();
    } else {
        for (const std::string test : {"cancel_control", "cancel_overflow", "residual_control", "cancel_normal"}) {
            if (mix && (test == "cancel_control" || test == "cancel_overflow")) continue;
            std::fill(activations.begin(), activations.end(), 0);
            for (int t = 0; t < batch; ++t) {
                auto* x = activations.data() + t * width;
                if (test == "cancel_control" || test == "cancel_overflow") {
                    x[0] = test == "cancel_overflow" ? 0x7f00 : 0x7b80; // 2^127 or 2^120
                    x[256] = x[0] | 0x8000;
                } else {
                    x[1] = 0x3280; // 2^-26
                    if (test == "cancel_normal") {
                        x[0] = 0x3f80;
                        x[2] = 0xbf80;
                    }
                }
            }
            launch();
            const bool residual = test == "cancel_normal" || test == "residual_control";
            const double dot = residual ? std::ldexp(-3.5, -26) : 0.0;
            const unsigned reference = mix ? mix->expected : bf16(dot * dot / (1.0 + std::exp(-dot)));
            const unsigned bits = result.front();
            // The checkpoint oracle covers channel zero. The synthetic oracle covers every channel.
            const size_t stride = mix ? rows : 1;
            for (size_t i = 0; i < result.size(); i += stride)
                if (result[i] != bits) throw std::runtime_error("output cells disagree");
            std::printf("%s %s %s cells=%zu reference=0x%04x observed=0x%04x\n",
                        mix ? "Mix-128G" : "synthetic", grouped ? "grouped" : "decode", test.c_str(),
                        result.size() / stride, reference, bits);
            const bool nan = (bits & 0x7fff) > 0x7f80;
            if (test == "cancel_overflow") {
                if (!nan) throw std::runtime_error("overflow witness did not produce NaN");
            } else {
                const auto expected = test == "cancel_normal" && !grouped ? 0u : reference;
                if (bits != expected) throw std::runtime_error("unexpected BF16 output");
            }
        }
    }
    for (auto buf : {output, input, routing, descriptors}) check(cuMemFree(buf));
    for (auto buf : matrices) check(cuMemFree(buf));
    check(cuModuleUnload(module));
}

int main(int argc, char** argv) {
    if (argc != 5 && argc != 7) return 2;
    try {
        check(cuInit(0));
        CUdevice device;
        check(cuDeviceGet(&device, 0));
        CUcontext context;
        check(cuCtxCreate(&context, 0, device));
        MixWitness mix;
        if (argc == 7) {
            const bool bounded = std::string(argv[6]) == "bounded";
            mix = {argv[5], bounded ? 0u : static_cast<unsigned>(std::stoul(argv[6])), bounded};
        }
        replay(argv[1], argv[2], false, argc == 7 ? &mix : nullptr);
        replay(argv[3], argv[4], true, argc == 7 ? &mix : nullptr);
        check(cuCtxDestroy(context));
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
