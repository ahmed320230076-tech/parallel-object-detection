#pragma once

#include <string>
#include <vector>

#include "detector.hpp"
#include "options.hpp"

struct RunResult {
    std::string version;
    int ranks = 1;
    int threads = 1;  // per rank
    int frames = 0;
    int unreadable = 0;
    double seconds = 0;
    std::vector<Detection> detections;  // in frame order
};

// Prints the summary and writes whichever output files were requested.
void report(const RunResult& result, const std::vector<std::string>& frames, const Options& options);
