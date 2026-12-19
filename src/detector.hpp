#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/dnn.hpp>

// One detected object. Plain data, so MPI can send it as raw bytes.
// Box corners are fractions of the frame size (0 to 1).
struct Detection {
    std::int32_t frame;
    std::int32_t class_id;
    std::int32_t colour;
    float confidence;
    float x1, y1, x2, y2;
};

const char* class_name(int class_id);
const char* colour_name(int colour);

// The model files, read from disk once and shared by every worker.
struct ModelFiles {
    std::vector<uchar> prototxt;
    std::vector<uchar> weights;

    static ModelFiles load(const std::string& directory);
};

// Owns one network. cv::dnn::Net is not thread-safe, so each thread needs its own Detector.
class Detector {
public:
    Detector(const ModelFiles& model, float threshold);

    // Appends the objects found in one image. Returns false if the image cannot be read.
    bool detect(const std::string& image_path, int frame_index, std::vector<Detection>& out);

private:
    cv::dnn::Net net_;
    float threshold_;
};
