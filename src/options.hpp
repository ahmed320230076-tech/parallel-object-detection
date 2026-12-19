#pragma once

#include <string>

struct Options {
    std::string input = "data/frames";
    std::string model_dir = "models";
    float threshold = 0.55f;
    int threads = 0;         // OpenMP threads per process; 0 = OpenMP's default
    int opencv_threads = 1;  // OpenCV's own thread pool
    int max_frames = 0;      // 0 = all
    double fps = 25.0;       // for the annotated video
    bool help = false;
    std::string csv;
    std::string json;
    std::string annotate;
};

// Throws std::invalid_argument on a bad command line.
Options parse_options(int argc, char** argv, bool has_openmp);
std::string usage(const std::string& program, bool has_openmp);
