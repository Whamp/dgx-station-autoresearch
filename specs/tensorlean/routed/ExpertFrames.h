#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <vector>
namespace fs = std::filesystem;
constexpr int width = 5120, rows = 2304;
using Codes = std::array<std::array<int8_t, 8>, 4096>;
struct Frame {
    uint16_t x[width], output[6][rows];
    int ids[6];
};
static_assert(sizeof(Frame) == 37912);

double bf(uint16_t v) {
    uint32_t bits = uint32_t(v) << 16;
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}
void must(bool pass, const char *reason) {
    if (!pass)
        throw std::runtime_error(reason);
}
struct Tensor {
    fs::path file;
    size_t offset, bytes;
};
std::map<std::string, Tensor> matrices(const fs::path &model) {
    std::ifstream in(model / "maya-ds4/tensors.txt");
    std::map<std::string, Tensor> tensors;
    std::map<int, fs::path> files;
    std::string line;
    while (std::getline(in, line)) {
        std::istringstream s(line);
        std::string tag, name, kind;
        int shard;
        s >> tag;
        if (tag == "file") {
            s >> shard >> name;
            files[shard] = model / name;
        }
        if (tag == "t") {
            size_t off, len;
            int r, k;
            s >> name >> kind >> shard >> off >> len >> r >> k;
            if (kind == "IQ1_S" && (name.ends_with(".w1.weight") || name.ends_with(".w3.weight")) &&
                name.starts_with("layers.")) {
                must(len == 2304000 && r == rows && k == width, "GGUF shape");
                tensors[name] = {files.at(shard), off, len};
            }
        }
    }
    must(tensors.size() == 36 * 384 * 2, "expected 36 full Mix-128G IQ1_S layers");
    return tensors;
}
void readAt(const fs::path &f, size_t off, void *dest, size_t bytes) {
    std::ifstream src(f, std::ios::binary);
    src.seekg(off);
    must(bool(src.read(static_cast<char *>(dest), bytes)), "short input");
}
