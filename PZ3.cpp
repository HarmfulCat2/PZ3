#include <filesystem>
#include <fstream>
#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <exception>
#include <iostream>
#include <limits>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

struct ImageU8 {
    int w = 0, h = 0;
    std::vector<uint8_t> p; 
};

static inline int clampi(int v, int lo, int hi) {
    return std::max(lo, std::min(hi, v));
}

static inline uint8_t clampu8(int v) {
    return (uint8_t)clampi(v, 0, 255);
}

static void skip_ws_and_comments(std::istream& in) {
    while (true) {
        int c = in.peek();
        if (c == '#') {
            std::string dummy;
            std::getline(in, dummy);
            continue;
        }
        if (std::isspace(c)) {
            in.get();
            continue;
        }
        break;
    }
}

static std::string read_token(std::istream& in) {
    skip_ws_and_comments(in);
    std::string t;
    in >> t;
    return t;
}

static ImageU8 load_pnm_as_gray_u8(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("Cannot open file: " + path.string());

    std::string magic = read_token(in);
    if (magic != "P2" && magic != "P3" && magic != "P5" && magic != "P6") {
        throw std::runtime_error("Unsupported PNM magic: " + magic + " in " + path.string());
    }

    int w = std::stoi(read_token(in));
    int h = std::stoi(read_token(in));
    int maxv = std::stoi(read_token(in));
    if (w <= 0 || h <= 0) throw std::runtime_error("Bad size in " + path.string());
    if (maxv <= 0) throw std::runtime_error("Bad maxval in " + path.string());
    if (maxv > 65535) throw std::runtime_error("Too large maxval in " + path.string());

    if (magic == "P5" || magic == "P6") {
        int c = in.get();
        if (c == '\r' && in.peek() == '\n') in.get();
    }

    auto scale_to_u8 = [&](int v) -> uint8_t {
        double x = (double)v * 255.0 / (double)maxv;
        return clampu8((int)std::lround(x));
        };

    ImageU8 img;
    img.w = w; img.h = h;
    img.p.resize((size_t)w * h);

    if (magic == "P2") {
        for (int i = 0; i < w * h; i++) {
            int v = std::stoi(read_token(in));
            img.p[(size_t)i] = scale_to_u8(v);
        }
    }
    else if (magic == "P3") {
        for (int i = 0; i < w * h; i++) {
            int r = std::stoi(read_token(in));
            int g = std::stoi(read_token(in));
            int b = std::stoi(read_token(in));
            uint8_t R = scale_to_u8(r), G = scale_to_u8(g), B = scale_to_u8(b);
            int y = (int)std::lround(0.2126 * R + 0.7152 * G + 0.0722 * B);
            img.p[(size_t)i] = clampu8(y);
        }
    }
    else if (magic == "P5") {
        if (maxv <= 255) {
            in.read(reinterpret_cast<char*>(img.p.data()), img.p.size());
            if (!in) throw std::runtime_error("Unexpected EOF reading P5: " + path.string());
        }
        else {
            for (int i = 0; i < w * h; i++) {
                uint8_t hi = 0, lo = 0;
                in.read(reinterpret_cast<char*>(&hi), 1);
                in.read(reinterpret_cast<char*>(&lo), 1);
                if (!in) throw std::runtime_error("Unexpected EOF reading P5(16): " + path.string());
                int v = (hi << 8) | lo;
                img.p[(size_t)i] = scale_to_u8(v);
            }
        }
    }
    else if (magic == "P6") {
        if (maxv <= 255) {
            std::vector<uint8_t> rgb((size_t)w * h * 3);
            in.read(reinterpret_cast<char*>(rgb.data()), rgb.size());
            if (!in) throw std::runtime_error("Unexpected EOF reading P6: " + path.string());
            for (int i = 0; i < w * h; i++) {
                uint8_t R = rgb[(size_t)i * 3 + 0];
                uint8_t G = rgb[(size_t)i * 3 + 1];
                uint8_t B = rgb[(size_t)i * 3 + 2];
                int y = (int)std::lround(0.2126 * R + 0.7152 * G + 0.0722 * B);
                img.p[(size_t)i] = clampu8(y);
            }
        }
        else {
            for (int i = 0; i < w * h; i++) {
                auto read_u16be = [&]() -> int {
                    uint8_t hi = 0, lo = 0;
                    in.read(reinterpret_cast<char*>(&hi), 1);
                    in.read(reinterpret_cast<char*>(&lo), 1);
                    if (!in) throw std::runtime_error("Unexpected EOF reading P6(16): " + path.string());
                    return (hi << 8) | lo;
                    };
                int r = read_u16be(), g = read_u16be(), b = read_u16be();
                uint8_t R = scale_to_u8(r), G = scale_to_u8(g), B = scale_to_u8(b);
                int y = (int)std::lround(0.2126 * R + 0.7152 * G + 0.0722 * B);
                img.p[(size_t)i] = clampu8(y);
            }
        }
    }

    return img;
}

static void save_pgm_p5(const fs::path& path, const ImageU8& img) {
    std::ofstream out(path, std::ios::binary);
    if (!out) throw std::runtime_error("Cannot write file: " + path.string());
    out << "P5\n" << img.w << " " << img.h << "\n255\n";
    out.write(reinterpret_cast<const char*>(img.p.data()), img.p.size());
}

static ImageU8 add_salt_pepper(const ImageU8& src, double prob, std::mt19937& rng) {
    std::uniform_real_distribution<double> U(0.0, 1.0);
    ImageU8 out = src;
    for (size_t i = 0; i < out.p.size(); i++) {
        double r = U(rng);
        if (r < prob) {
            out.p[i] = (U(rng) < 0.5) ? 0 : 255;
        }
    }
    return out;
}

static ImageU8 add_gaussian_noise(const ImageU8& src, double sigma, std::mt19937& rng) {
    std::normal_distribution<double> N(0.0, sigma);
    ImageU8 out = src;
    for (size_t i = 0; i < out.p.size(); i++) {
        int v = (int)std::lround((double)src.p[i] + N(rng));
        out.p[i] = clampu8(v);
    }
    return out;
}

static ImageU8 mean_box_blur(const ImageU8& src, int radius) {
    int w = src.w, h = src.h;
    ImageU8 out{ w, h, std::vector<uint8_t>((size_t)w * h) };
    int d = 2 * radius + 1;
    int area = d * d;

    for (int y = 0; y < h; y++) {
        for (int x = 0; x < w; x++) {
            int sum = 0;
            for (int dy = -radius; dy <= radius; dy++) {
                int yy = clampi(y + dy, 0, h - 1);
                for (int dx = -radius; dx <= radius; dx++) {
                    int xx = clampi(x + dx, 0, w - 1);
                    sum += src.p[(size_t)yy * w + xx];
                }
            }
            out.p[(size_t)y * w + x] = (uint8_t)std::lround((double)sum / (double)area);
        }
    }
    return out;
}

static ImageU8 median_filter(const ImageU8& src, int radius) {
    int w = src.w, h = src.h;
    ImageU8 out{ w, h, std::vector<uint8_t>((size_t)w * h) };
    int d = 2 * radius + 1;
    std::vector<uint8_t> window;
    window.reserve((size_t)d * d);

    for (int y = 0; y < h; y++) {
        for (int x = 0; x < w; x++) {
            window.clear();
            for (int dy = -radius; dy <= radius; dy++) {
                int yy = clampi(y + dy, 0, h - 1);
                for (int dx = -radius; dx <= radius; dx++) {
                    int xx = clampi(x + dx, 0, w - 1);
                    window.push_back(src.p[(size_t)yy * w + xx]);
                }
            }
            auto mid = window.begin() + window.size() / 2;
            std::nth_element(window.begin(), mid, window.end());
            out.p[(size_t)y * w + x] = *mid;
        }
    }
    return out;
}

static std::vector<double> gaussian_kernel_1d(double sigma) {
    int radius = (int)std::ceil(3.0 * sigma);
    int size = 2 * radius + 1;
    std::vector<double> k((size_t)size);
    double sum = 0.0;
    for (int i = -radius; i <= radius; i++) {
        double v = std::exp(-(i * i) / (2.0 * sigma * sigma));
        k[(size_t)(i + radius)] = v;
        sum += v;
    }
    for (double& v : k) v /= sum;
    return k;
}

static ImageU8 gaussian_blur(const ImageU8& src, double sigma) {
    if (sigma <= 0.0) return src;
    int w = src.w, h = src.h;
    auto k = gaussian_kernel_1d(sigma);
    int radius = ((int)k.size() - 1) / 2;

    std::vector<double> tmp((size_t)w * h, 0.0);
    for (int y = 0; y < h; y++) {
        for (int x = 0; x < w; x++) {
            double sum = 0.0;
            for (int dx = -radius; dx <= radius; dx++) {
                int xx = clampi(x + dx, 0, w - 1);
                sum += k[(size_t)(dx + radius)] * (double)src.p[(size_t)y * w + xx];
            }
            tmp[(size_t)y * w + x] = sum;
        }
    }

    ImageU8 out{ w, h, std::vector<uint8_t>((size_t)w * h) };
    for (int y = 0; y < h; y++) {
        for (int x = 0; x < w; x++) {
            double sum = 0.0;
            for (int dy = -radius; dy <= radius; dy++) {
                int yy = clampi(y + dy, 0, h - 1);
                sum += k[(size_t)(dy + radius)] * tmp[(size_t)yy * w + x];
            }
            out.p[(size_t)y * w + x] = clampu8((int)std::lround(sum));
        }
    }
    return out;
}

static double mse(const ImageU8& a, const ImageU8& b) {
    if (a.w != b.w || a.h != b.h) throw std::runtime_error("MSE: size mismatch");
    double s = 0.0;
    for (size_t i = 0; i < a.p.size(); i++) {
        double d = (double)a.p[i] - (double)b.p[i];
        s += d * d;
    }
    return s / (double)a.p.size();
}

static double psnr_from_mse(double m) {
    if (m <= 0.0) return std::numeric_limits<double>::infinity();
    double maxI = 255.0;
    return 10.0 * std::log10((maxI * maxI) / m);
}

static double ssim_global(const ImageU8& x, const ImageU8& y) {
    if (x.w != y.w || x.h != y.h) throw std::runtime_error("SSIM: size mismatch");
    const double L = 255.0;
    const double C1 = (0.01 * L) * (0.01 * L);
    const double C2 = (0.03 * L) * (0.03 * L);

    const size_t n = x.p.size();
    double mx = 0.0, my = 0.0;
    for (size_t i = 0; i < n; i++) { mx += x.p[i]; my += y.p[i]; }
    mx /= (double)n; my /= (double)n;

    double vx = 0.0, vy = 0.0, cxy = 0.0;
    for (size_t i = 0; i < n; i++) {
        double dx = (double)x.p[i] - mx;
        double dy = (double)y.p[i] - my;
        vx += dx * dx;
        vy += dy * dy;
        cxy += dx * dy;
    }
    vx /= (double)(n - 1);
    vy /= (double)(n - 1);
    cxy /= (double)(n - 1);

    double num = (2.0 * mx * my + C1) * (2.0 * cxy + C2);
    double den = (mx * mx + my * my + C1) * (vx + vy + C2);
    if (den == 0.0) return 0.0;
    return num / den;
}

static bool is_pnm_ext(const fs::path& p) {
    std::string e = p.extension().string();
    std::transform(e.begin(), e.end(), e.begin(), [](unsigned char c) { return std::tolower(c); });
    return (e == ".pgm" || e == ".ppm" || e == ".pnm" || e == ".pbm" || e == ".p2" || e == ".p3" || e == ".p5" || e == ".p6");
}

static std::string stem_no_spaces(const fs::path& p) {
    std::string s = p.stem().string();
    for (char& c : s) if (std::isspace((unsigned char)c)) c = '_';
    return s;
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "Usage:\n"
            << "  " << argv[0] << " <input_dir> <output_dir> [seed]\n\n"
            << "Reads all PNM images (P2/P3/P5/P6) from input_dir, converts to grayscale PGM,\n"
            << "adds noise, denoises with several filters, computes MSE/PSNR/SSIM, writes CSV.\n";
        return 1;
    }

    fs::path input_dir = argv[1];
    fs::path output_dir = argv[2];
    uint32_t seed = (argc >= 4) ? (uint32_t)std::stoul(argv[3]) : 123456u;

    if (!fs::exists(input_dir) || !fs::is_directory(input_dir)) {
        std::cerr << "Input directory not found: " << input_dir << "\n";
        return 1;
    }
    fs::create_directories(output_dir);

    std::mt19937 rng(seed);

    const std::vector<double> sp_probs = { 0.02, 0.05, 0.10 };     
    const std::vector<double> gauss_sigmas = { 5.0, 10.0, 20.0 };   

    const std::vector<int> median_radii = { 1, 2, 3 };            
    const std::vector<int> mean_radii = { 1, 2 };                  
    const std::vector<double> blur_sigmas = { 0.8, 1.2 };          

    fs::path csv_path = output_dir / "results.csv";
    std::ofstream csv(csv_path);
    if (!csv) {
        std::cerr << "Cannot write CSV: " << csv_path << "\n";
        return 1;
    }

    csv << "file,noise_type,noise_param,filter,filter_param,mse,psnr,ssim\n";

    int file_count = 0;
    for (const auto& entry : fs::directory_iterator(input_dir)) {
        if (!entry.is_regular_file()) continue;
        fs::path path = entry.path();
        if (!is_pnm_ext(path)) continue;

        try {
            ImageU8 original = load_pnm_as_gray_u8(path);
            std::string base = stem_no_spaces(path);

            fs::path orig_out = output_dir / (base + "_orig.pgm");
            save_pgm_p5(orig_out, original);

            file_count++;

            auto process_case = [&](const ImageU8& noisy,
                const std::string& noise_type,
                const std::string& noise_param_str,
                const std::string& noisy_suffix) {
                    fs::path noisy_out = output_dir / (base + "_" + noisy_suffix + ".pgm");
                    save_pgm_p5(noisy_out, noisy);

                    for (int r : median_radii) {
                        ImageU8 den = median_filter(noisy, r);
                        double m = mse(original, den);
                        double p = psnr_from_mse(m);
                        double s = ssim_global(original, den);

                        fs::path den_out = output_dir / (base + "_" + noisy_suffix + "_median_r" + std::to_string(r) + ".pgm");
                        save_pgm_p5(den_out, den);

                        csv << base << "," << noise_type << "," << noise_param_str
                            << ",median," << r << ","
                            << m << "," << p << "," << s << "\n";
                    }

                    for (int r : mean_radii) {
                        ImageU8 den = mean_box_blur(noisy, r);
                        double m = mse(original, den);
                        double p = psnr_from_mse(m);
                        double s = ssim_global(original, den);

                        fs::path den_out = output_dir / (base + "_" + noisy_suffix + "_mean_r" + std::to_string(r) + ".pgm");
                        save_pgm_p5(den_out, den);

                        csv << base << "," << noise_type << "," << noise_param_str
                            << ",mean_box," << r << ","
                            << m << "," << p << "," << s << "\n";
                    }

                    for (double sigma : blur_sigmas) {
                        ImageU8 den = gaussian_blur(noisy, sigma);
                        double m = mse(original, den);
                        double p = psnr_from_mse(m);
                        double s = ssim_global(original, den);

                        std::ostringstream ss;
                        ss.setf(std::ios::fixed); ss.precision(2);
                        ss << sigma;

                        fs::path den_out = output_dir / (base + "_" + noisy_suffix + "_gaussblur_s" + ss.str() + ".pgm");
                        save_pgm_p5(den_out, den);

                        csv << base << "," << noise_type << "," << noise_param_str
                            << ",gaussian_blur," << ss.str() << ","
                            << m << "," << p << "," << s << "\n";
                    }
                };

            for (double pr : sp_probs) {
                ImageU8 noisy = add_salt_pepper(original, pr, rng);
                std::ostringstream ss;
                ss.setf(std::ios::fixed); ss.precision(3);
                ss << pr;
                process_case(noisy, "salt_pepper", ss.str(), "sp_p" + ss.str());
            }

            for (double sigma : gauss_sigmas) {
                ImageU8 noisy = add_gaussian_noise(original, sigma, rng);
                std::ostringstream ss;
                ss.setf(std::ios::fixed); ss.precision(1);
                ss << sigma;
                process_case(noisy, "gaussian", ss.str(), "gn_s" + ss.str());
            }

            std::cout << "Processed: " << path.filename().string()
                << " (" << original.w << "x" << original.h << ")\n";
        }
        catch (const std::exception& e) {
            std::cerr << "Skip " << path.filename().string() << " due to error: " << e.what() << "\n";
        }
    }

    if (file_count < 5) {
        std::cerr << "\nWARNING: Found only " << file_count
            << " images. Task says: at least 5 unique images.\n";
    }

    std::cout << "\nDone.\nCSV: " << csv_path << "\n";
    std::cout << "Output images in: " << output_dir << "\n";
    return 0;
}