#include "ExpertFrames.h"
#include "ds_kernels.h"
#include <cuda.h>

void check(CUresult rc) {
    if (rc == CUDA_SUCCESS)
        return;
    const char *reason = nullptr;
    cuGetErrorString(rc, &reason);
    throw std::runtime_error(reason ? reason : "CUDA driver error");
}
struct Buffers {
    std::vector<CUdeviceptr> owned;
    std::vector<void *> pinned;
    template <class T> CUdeviceptr upload(const std::vector<T> &src) {
        CUdeviceptr dst;
        const size_t bytes = src.size() * sizeof(T);
        check(cuMemAlloc(&dst, bytes));
        owned.push_back(dst);
        check(cuMemcpyHtoD(dst, src.data(), bytes));
        return dst;
    }
    const uint8_t *weight(const Tensor &t, bool mapped) {
        if (mapped) {
            void *host;
            CUdeviceptr device;
            check(cuMemHostAlloc(&host, t.bytes, CU_MEMHOSTALLOC_DEVICEMAP));
            pinned.push_back(host);
            readAt(t.file, t.offset, host, t.bytes);
            check(cuMemHostGetDevicePointer(&device, host, 0));
            return reinterpret_cast<const uint8_t *>(device);
        }
        std::vector<uint8_t> bytes(t.bytes);
        readAt(t.file, t.offset, bytes.data(), bytes.size());
        return reinterpret_cast<const uint8_t *>(upload(bytes));
    }
    ~Buffers() {
        for (auto p : owned)
            cuMemFree(p);
        for (auto p : pinned)
            cuMemFreeHost(p);
    }
};
int main(int argc, char **argv) {
    try {
        if (argc != 8)
            return 2;
        fs::path frames = argv[1], dest = argv[2];
        const std::string layout = argv[7];
        must(layout == "resident" || layout == "mixed", "unknown weight layout");
        fs::create_directories(dest);
        auto tensors = matrices("models/deepseek-4.1-flash-1017");
        check(cuInit(0));
        CUdevice gpu;
        CUcontext ctx;
        CUmodule mod, decodeModule;
        CUfunction kernel, decode;
        check(cuDeviceGet(&gpu, 0));
        check(cuCtxCreate(&ctx, CU_CTX_MAP_HOST, gpu));
        check(cuModuleLoad(&mod, argv[3]));
        check(cuModuleGetFunction(&kernel, mod, argv[4]));
        check(cuModuleLoad(&decodeModule, argv[5]));
        check(cuModuleGetFunction(&decode, decodeModule, argv[6]));
        int routes = 36, topK = 6, channels = rows, hidden = width;
        bool tensor = false;
        float limit = 10;
        int groupSizes[7] = {};
        size_t same = 0, total = 0, mappedRoutes = 0;
        for (int d = 0; d < 4; d++) {
            int ordinal = 0;
            for (int l = d * 10; l < d * 10 + 10; l++) {
                const auto prefix = "layers." + std::to_string(l) + ".ffn.experts.";
                if (!tensors.contains(prefix + "0.w1.weight"))
                    continue;
                std::string suffix =
                    "-d" + std::to_string(d) + "-s" + std::to_string(ordinal++) + ".bin";
                std::array<Frame, 6> f;
                std::vector<uint16_t> input;
                std::map<int, std::vector<int>> slots;
                for (int t = 0; t < 6; t++) {
                    const auto path = frames / ("p" + std::to_string(t + 1) + suffix);
                    must(fs::file_size(path) == sizeof(Frame), "bad frame");
                    readAt(path, 0, &f[t], sizeof(Frame));
                    input.insert(input.end(), std::begin(f[t].x), std::end(f[t].x));
                    for (int k = 0; k < 6; k++)
                        slots[f[t].ids[k]].push_back(t * 6 + k);
                }
                Buffers buffers;
                std::vector<DsGgufExpertPtrs> experts(384);
                // Native plan layout: group count, flattened token/slot indices,
                // then each expert's ID, starting offset and number of slots.
                std::vector<int> plan{static_cast<int>(slots.size())}, groups;
                for (const auto &[id, list] : slots) {
                    must(id >= 0 && id < 384 && list.size() <= 6, "bad routes");
                    groupSizes[list.size()]++;
                    auto base = prefix + std::to_string(id);
                    const bool mapped = layout == "mixed" && groups.size() / 3 % 3 == 0;
                    if (mapped)
                        mappedRoutes += list.size();
                    experts[id] = {buffers.weight(tensors.at(base + ".w1.weight"), mapped),
                                   nullptr,
                                   buffers.weight(tensors.at(base + ".w3.weight"), mapped),
                                   DS_GGUF_IQ1_S,
                                   0,
                                   DS_GGUF_IQ1_S,
                                   mapped ? 0 : 1};
                    groups.insert(groups.end(), {id, static_cast<int>(plan.size() - 1),
                                                 static_cast<int>(list.size())});
                    plan.insert(plan.end(), list.begin(), list.end());
                }
                plan.insert(plan.end(), groups.begin(), groups.end());
                std::vector<uint16_t> output(routes * rows, 0x7fc1);
                auto x = buffers.upload(input), desc = buffers.upload(experts),
                     routing = buffers.upload(plan), y = buffers.upload(output);
                size_t decodeRoutes = topK;
                int expertCount = experts.size();
                for (int t = 0; t < 6; ++t) {
                    auto token = x + t * width * sizeof(uint16_t);
                    auto ids =
                        buffers.upload(std::vector<int>(std::begin(f[t].ids), std::end(f[t].ids)));
                    auto tokenOutput = y + t * topK * rows * sizeof(uint16_t);
                    void *decodeArgs[] = {&token, &ids,    &desc,     &tokenOutput, &decodeRoutes,
                                          &topK,  &hidden, &channels, &expertCount, &limit};
                    check(cuLaunchKernel(decode, rows / 4, topK, 1, 128, 1, 1, 0, nullptr,
                                         decodeArgs, nullptr));
                }
                check(cuMemcpyDtoH(output.data(), y, output.size() * sizeof(uint16_t)));
                for (int t = 0; t < 6; ++t)
                    must(std::memcmp(output.data() + t * topK * rows, f[t].output,
                                     sizeof(f[t].output)) == 0,
                         "current decode differs from captured live output");
                check(cuMemsetD16(y, 0x7fc1, output.size()));
                void *args[] = {&x,    &desc,     &routing, &y,     &routes,
                                &topK, &channels, &hidden,  &limit, &tensor};
                check(cuLaunchKernel(kernel, rows / 4, routes, 1, 128, 1, 1, 0, nullptr, args,
                                     nullptr));
                check(cuMemcpyDtoH(output.data(), y, output.size() * sizeof(uint16_t)));
                for (int t = 0; t < 6; t++) {
                    for (int k = 0; k < 6; k++)
                        for (int j = 0; j < rows; j++) {
                            auto v = output[(t * 6 + k) * rows + j];
                            must(std::isfinite(bf(v)), "nonfinite or unwritten output");
                            same += f[t].output[k][j] == v;
                            total++;
                            f[t].output[k][j] = v;
                        }
                    std::ofstream file(dest / ("p" + std::to_string(t + 1) + suffix),
                                       std::ios::binary);
                    must(bool(file.write(reinterpret_cast<char *>(&f[t]), sizeof(Frame)).flush()),
                         "output write");
                }
            }
        }
        check(cuModuleUnload(decodeModule));
        check(cuModuleUnload(mod));
        check(cuCtxDestroy(ctx));
        std::cout << layout << " decode_bit_equal=" << total << " mapped_routes=" << mappedRoutes
                  << " grouped_compared=" << total << " bit_equal=" << same
                  << " groups_by_token_count:";
        for (int i = 1; i <= 6; i++)
            std::cout << " " << i << "=" << groupSizes[i];
        std::cout << "\n";
    } catch (const std::exception &e) {
        std::cerr << e.what() << "\n";
        return 1;
    }
}
