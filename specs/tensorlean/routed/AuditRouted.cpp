#include "ExpertFrames.h"
struct Projection {
    std::array<double, rows> dot, mass;
    std::array<bool, rows> in32, in256, aboveFloor;
};
// Every finite FP16 scale is an integer times 2^-24. The ternary values
// (including their signed 1/8 offset) are integer eighths. Accumulate both
// signed products and absolute products with denominator 2^(27+shift).
Projection project(const Tensor &t, const Codes &lut, const int64_t *x, int shift) {
    std::vector<uint8_t> m(t.bytes);
    readAt(t.file, t.offset, m.data(), m.size());
    double divisor = std::ldexp(1., 27 + shift);
    Projection p;
    for (int r = 0; r < rows; r++) {
        __int128 value = 0, mass = 0;
        for (int b = 0; b < 20; b++) {
            auto ptr = m.data() + (r * 20 + b) * 50;
            int bits = ptr[0] + 256 * ptr[1], exp = (bits >> 10) & 31, mant = bits & 1023;
            must(exp != 31, "nonfinite scale");
            int64_t scale = exp ? int64_t(1024 + mant) << (exp - 1) : mant;
            if (bits >> 15)
                scale = -scale;
            for (int lane = 0; lane < 32; lane++) {
                auto head = ptr + 34 + 2 * (lane / 4);
                int h = head[0] + 256 * head[1];
                int code =
                    ptr[2 + lane] + (((h >> (3 * (lane % 4))) & 7) << 8) + ((h >> 15) * 2048);
                int64_t factor = scale * (1 + 2 * ((h >> 12) & 7)), sum = 0, mag = 0;
                for (int j = 0; j < 8; j++) {
                    int64_t term = int64_t(x[256 * b + 8 * lane + j]) * lut[code][j];
                    sum += term;
                    mag += std::abs(term);
                }
                value += __int128(factor) * sum;
                mass += __int128(std::abs(factor)) * mag;
            }
        }
        p.dot[r] = static_cast<double>(value) / divisor;
        p.mass[r] = static_cast<double>(mass) / divisor;
        p.in256[r] = mass <= (__int128(256) << (27 + shift));
        p.aboveFloor[r] = value >= -(__int128(31) << (27 + shift));
        p.in32[r] = mass <= (__int128(32) << (27 + shift));
    }
    return p;
}
int main(int argc, char **argv) {
    try {
        if (argc != 4 && argc != 5)
            return 2;
        fs::path dir = argv[1];
        int prompt = std::stoi(argv[3]);
        auto tensors = matrices("models/deepseek-4.1-flash-1017");
        std::ifstream grid(argv[2]);
        Codes lut;
        std::string line;
        for (int i = 0; i < 4096; i++) {
            must(bool(std::getline(grid, line)), "missing ternary code");
            uint32_t code;
            must(bool(std::istringstream(line) >> code), "invalid ternary grid row");
            for (int j = 0; j < 8; j++) {
                int q = (code >> (8 * (j % 4) + 4 * (j / 4))) & 15;
                must(q <= 2, "invalid code");
                lut[i][j] = 8 * (q - 1) + (i >= 2048 ? -1 : 1);
            }
        }
        std::ofstream stats(dir / ("audit-" + std::to_string(prompt) + ".tsv"));
        stats << "prompt\tlayer\troute\texpert\tchannels\tcovered\tmax_x\tmax_Sg\tmax_Su\tmax_"
                 "error\tmax_gate\tmin_gate\tmax_up\tmin_up\tmax_error_covered\tmaterial_"
                 "mismatches\tcovered_wide\n";
        int routesChecked = 0;
        for (int d = 0; d < 4; d++) {
            int ord = 0;
            for (int l = 10 * d; l < 10 * d + 10; l++) {
                auto prefix = "layers." + std::to_string(l) + ".ffn.experts.";
                if (!tensors.count(prefix + "0.w1.weight"))
                    continue;
                Frame f;
                auto path = dir / ("p" + std::to_string(prompt) + "-d" + std::to_string(d) + "-s" +
                                   std::to_string(ord++) + ".bin");
                must(fs::file_size(path) == sizeof(f), "incomplete frame");
                readAt(path, 0, &f, sizeof(f));
                Frame decode{};
                if (argc == 5) {
                    readAt(fs::path(argv[4]) / path.filename(), 0, &decode, sizeof(decode));
                    must(std::equal(std::begin(decode.x), std::end(decode.x), f.x) &&
                             std::equal(std::begin(decode.ids), std::end(decode.ids), f.ids),
                         "grouped input or routes differ from decode");
                }
                int shift = 0;
                double maxAct = 0;
                std::array<int64_t, width> x;
                for (auto bits : f.x) {
                    double v = bf(bits);
                    must(std::isfinite(v), "nonfinite activation");
                    maxAct = std::max(maxAct, std::abs(v));
                    if (v) {
                        int e;
                        std::frexp(v, &e);
                        shift = std::max(shift, 8 - e);
                    }
                }
                for (int i = 0; i < width; i++) {
                    double scaled = std::ldexp(bf(f.x[i]), shift);
                    must(std::abs(scaled) <= 0x1p48 && std::trunc(scaled) == scaled,
                         "activation representation");
                    x[i] = int64_t(scaled);
                }
                must(shift < 80, "wide activation exponent");
                for (int k = 0; k < 6; k++) {
                    auto base = prefix + std::to_string(f.ids[k]);
                    auto g = project(tensors.at(base + ".w1.weight"), lut, x.data(), shift);
                    auto u = project(tensors.at(base + ".w3.weight"), lut, x.data(), shift);
                    int covered = 0, wide = 0, mismatch = 0;
                    double maxErr = 0, coveredErr = 0;
                    for (int r = 0; r < rows; r++) {
                        double gc = std::min(10., g.dot[r]),
                               ref = gc / (1 + std::exp(-gc)) * std::clamp(u.dot[r], -10., 10.);
                        double observed = bf(f.output[k][r]);
                        must(std::isfinite(observed), "nonfinite output");
                        double err = std::abs(ref - observed);
                        if (maxAct <= 192 && g.in32[r] && u.in32[r]) {
                            covered++;
                            coveredErr = std::max(coveredErr, err);
                            must(err <= .45, "failed proved bound");
                        }
                        if (maxAct <= 192 && g.in256[r] && u.in256[r] && g.aboveFloor[r]) {
                            wide++;
                            must(err <= .316, "failed wide bound");
                        }
                        if (argc == 5 && decode.output[k][r] != f.output[k][r]) {
                            std::cout << std::setprecision(17) << "prompt=" << prompt
                                      << " layer=" << l << " expert=" << f.ids[k]
                                      << " channel=" << r << " decode=" << bf(decode.output[k][r])
                                      << " grouped=" << observed << " reference=" << ref << '\n';
                        }
                        mismatch += (err > .0008 + .004 * std::abs(ref));
                        maxErr = std::max(maxErr, err);
                    }
                    must(mismatch == 0, "stored result outside oracle tolerance");
                    must(wide == rows, "captured row outside the wide proof domain");
                    ++routesChecked;
                    stats << std::setprecision(12) << prompt << '\t' << l << '\t' << k << '\t'
                          << f.ids[k] << '\t' << rows << '\t' << covered << '\t' << maxAct << '\t'
                          << *std::max_element(g.mass.begin(), g.mass.end()) << '\t'
                          << *std::max_element(u.mass.begin(), u.mass.end()) << '\t' << maxErr
                          << '\t' << *std::max_element(g.dot.begin(), g.dot.end()) << '\t'
                          << *std::min_element(g.dot.begin(), g.dot.end()) << '\t'
                          << *std::max_element(u.dot.begin(), u.dot.end()) << '\t'
                          << *std::min_element(u.dot.begin(), u.dot.end()) << '\t' << coveredErr
                          << '\t' << mismatch << '\t' << wide << '\n';
                }
            }
        }
        must(routesChecked == 36 * 6, "missing captured layer or expert route");
        must(bool(stats.flush()), "summary write");
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
