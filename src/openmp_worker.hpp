#pragma once

#include <string>
#include <vector>

#include "detector.hpp"
#include "options.hpp"

struct WorkerResult {
    std::vector<Detection> detections;  // in frame order
    int unreadable = 0;
};

// Processes frames [begin, end) with a team of OpenMP threads.
WorkerResult detect_with_openmp(const std::vector<std::string>& frames, int begin, int end,
                                int threads, const ModelFiles& model, const Options& options);
