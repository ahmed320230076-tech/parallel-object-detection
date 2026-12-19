#include "options.hpp"

#include <stdexcept>

namespace {

double parse_number(const std::string& flag, const std::string& text) {
    try {
        std::size_t used = 0;
        const double value = std::stod(text, &used);
        if (used == text.size()) return value;
    } catch (const std::exception&) {
    }
    throw std::invalid_argument(flag + " needs a number, got '" + text + "'");
}

int parse_count(const std::string& flag, const std::string& text, int minimum) {
    const double value = parse_number(flag, text);
    if (!(value >= minimum && value <= 1000000) || value != static_cast<int>(value)) {
        throw std::invalid_argument(flag + " needs a whole number of at least " +
                                    std::to_string(minimum));
    }
    return static_cast<int>(value);
}

}  // namespace

Options parse_options(int argc, char** argv, bool has_openmp) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        const std::string flag = argv[i];
        auto value = [&]() -> std::string {
            if (i + 1 >= argc) throw std::invalid_argument(flag + " needs a value");
            return argv[++i];
        };

        if (flag == "-h" || flag == "--help") o.help = true;
        else if (flag == "--input") o.input = value();
        else if (flag == "--model-dir") o.model_dir = value();
        else if (flag == "--threshold") {
            o.threshold = static_cast<float>(parse_number(flag, value()));
            if (!(o.threshold > 0 && o.threshold <= 1)) {
                throw std::invalid_argument("--threshold must be above 0 and at most 1");
            }
        }
        else if (flag == "--threads" && has_openmp) o.threads = parse_count(flag, value(), 1);
        else if (flag == "--opencv-threads") o.opencv_threads = parse_count(flag, value(), 1);
        else if (flag == "--max-frames") o.max_frames = parse_count(flag, value(), 1);
        else if (flag == "--csv") o.csv = value();
        else if (flag == "--json") o.json = value();
        else if (flag == "--annotate") o.annotate = value();
        else if (flag == "--fps") {
            o.fps = parse_number(flag, value());
            if (!(o.fps > 0 && o.fps <= 1000)) throw std::invalid_argument("--fps is out of range");
        }
        else throw std::invalid_argument("unknown option: " + flag);
    }
    return o;
}

std::string usage(const std::string& program, bool has_openmp) {
    std::string text = "Usage: " + program + " [options]\n\n"
        "  --input PATH         folder of images, or a video file (default: data/frames)\n"
        "  --model-dir DIR      folder with the model files (default: models)\n"
        "  --threshold X        minimum confidence, 0 to 1 (default: 0.55)\n"
        "  --max-frames N       stop after N frames (default: all)\n";
    if (has_openmp) {
        text += "  --threads N          OpenMP threads per process (default: OMP_NUM_THREADS)\n";
    }
    text +=
        "  --opencv-threads N   threads OpenCV may use internally (default: 1)\n"
        "  --csv FILE           save every detection\n"
        "  --json FILE          save timing and counts\n"
        "  --annotate FILE.mp4  save a video with the detections drawn on it\n"
        "  --fps X              frame rate of the annotated video (default: 25)\n"
        "  -h, --help           show this help\n";
    return text;
}
