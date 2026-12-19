// Baseline: one process, one thread, one frame at a time.

#include <chrono>
#include <iostream>

#include "detector.hpp"
#include "frames.hpp"
#include "options.hpp"
#include "report.hpp"

int main(int argc, char** argv) {
    try {
        const Options options = parse_options(argc, argv, false);
        if (options.help) {
            std::cout << usage("detect_sequential", false);
            return 0;
        }
        // OpenCV uses every core by default, which would make this baseline parallel.
        cv::setNumThreads(options.opencv_threads);

        const FrameSource source(options.input, options.max_frames);
        const ModelFiles model = ModelFiles::load(options.model_dir);

        RunResult result;
        result.version = "sequential";
        result.frames = static_cast<int>(source.paths().size());

        const auto start = std::chrono::steady_clock::now();
        Detector detector(model, options.threshold);
        for (int i = 0; i < result.frames; ++i) {
            if (!detector.detect(source.paths()[i], i, result.detections)) ++result.unreadable;
        }
        result.seconds =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();

        report(result, source.paths(), options);
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
}
