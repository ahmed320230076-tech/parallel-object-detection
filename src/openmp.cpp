// Shared memory: one process, many OpenMP threads.

#include <chrono>
#include <iostream>

#include <omp.h>

#include "frames.hpp"
#include "openmp_worker.hpp"
#include "options.hpp"
#include "report.hpp"

int main(int argc, char** argv) {
    try {
        const Options options = parse_options(argc, argv, true);
        if (options.help) {
            std::cout << usage("detect_openmp", true);
            return 0;
        }
        // The frames are already spread over threads; nested OpenCV threads would compete.
        cv::setNumThreads(options.opencv_threads);

        const FrameSource source(options.input, options.max_frames);
        const ModelFiles model = ModelFiles::load(options.model_dir);

        RunResult result;
        result.version = "openmp";
        result.threads = options.threads > 0 ? options.threads : omp_get_max_threads();
        result.frames = static_cast<int>(source.paths().size());

        const auto start = std::chrono::steady_clock::now();
        WorkerResult work = detect_with_openmp(source.paths(), 0, result.frames, result.threads,
                                               model, options);
        result.seconds =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();

        result.detections = std::move(work.detections);
        result.unreadable = work.unreadable;
        report(result, source.paths(), options);
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
}
