#include "openmp_worker.hpp"

#include <algorithm>
#include <atomic>
#include <exception>
#include <memory>

WorkerResult detect_with_openmp(const std::vector<std::string>& frames, int begin, int end,
                                int threads, const ModelFiles& model, const Options& options) {
    WorkerResult result;
    if (begin >= end) return result;

    // An exception must not leave a parallel region, so keep the first one and rethrow it later.
    std::exception_ptr error;
    std::atomic<bool> failed{false};
    auto remember_error = [&] {
        #pragma omp critical(remember_error)
        if (!error) error = std::current_exception();
        failed = true;
    };

    int unreadable = 0;
    #pragma omp parallel num_threads(threads) reduction(+ : unreadable)
    {
        std::unique_ptr<Detector> detector;
        std::vector<Detection> found;  // private to this thread, so no locking per frame
        try {
            detector = std::make_unique<Detector>(model, options.threshold);
        } catch (...) {
            remember_error();
        }

        // Frames take different amounts of time, so threads take the next one when free.
        #pragma omp for schedule(dynamic, 1)
        for (int i = begin; i < end; ++i) {
            if (failed) continue;
            try {
                if (!detector->detect(frames[i], i, found)) ++unreadable;
            } catch (...) {
                remember_error();
            }
        }

        #pragma omp critical(merge_detections)
        result.detections.insert(result.detections.end(), found.begin(), found.end());
    }
    if (error) std::rethrow_exception(error);

    // Restore frame order. Detections within a frame are already in order.
    std::stable_sort(result.detections.begin(), result.detections.end(),
                     [](const Detection& a, const Detection& b) { return a.frame < b.frame; });
    result.unreadable = unreadable;
    return result;
}
