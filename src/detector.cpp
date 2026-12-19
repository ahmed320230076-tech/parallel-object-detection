#include "detector.hpp"

#include <algorithm>
#include <fstream>
#include <iterator>
#include <stdexcept>

#include <opencv2/imgcodecs.hpp>

namespace {

// PASCAL VOC classes, in the order the model was trained with.
const char* const kClassNames[] = {
    "background", "aeroplane", "bicycle", "bird", "boat", "bottle", "bus",
    "car", "cat", "chair", "cow", "diningtable", "dog", "horse", "motorbike",
    "person", "pottedplant", "sheep", "sofa", "train", "tvmonitor"};
constexpr int kNumClasses = static_cast<int>(std::size(kClassNames));

enum Colour { Black, DarkGray, Gray, White, YellowOrange, Red, PinkMagenta,
              YellowGreen, Green, PurpleViolet, Blue };
const char* const kColourNames[] = {
    "black", "dark gray", "gray", "white", "yellow/orange", "red",
    "pink/magenta", "yellow/green", "green", "purple/violet", "blue"};

// Rough colour of a single BGR pixel.
Colour classify_colour(const cv::Vec3b& pixel) {
    const int b = pixel[0], g = pixel[1], r = pixel[2];
    const int brightest = std::max({r, g, b});
    const int spread = brightest - std::min({r, g, b});

    if (spread < 30) {
        if (brightest < 50) return Black;
        if (brightest < 100) return DarkGray;
        if (brightest < 170) return Gray;
        return White;
    }
    if (brightest == r) {
        if (g > 100 && b < 80) return YellowOrange;
        if (g < 80 && b < 80) return Red;
        return PinkMagenta;
    }
    if (brightest == g) return r > 120 ? YellowGreen : Green;
    return r > 120 ? PurpleViolet : Blue;
}

std::vector<uchar> read_file(const std::string& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) {
        throw std::runtime_error("cannot read " + path + " (run scripts/prepare_data.py first)");
    }
    return {std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
}

int to_pixel(float fraction, int size) {
    return std::clamp(static_cast<int>(fraction * size), 0, size - 1);
}

}  // namespace

const char* class_name(int class_id) { return kClassNames[class_id]; }
const char* colour_name(int colour) { return kColourNames[colour]; }

ModelFiles ModelFiles::load(const std::string& directory) {
    return {read_file(directory + "/deploy.prototxt"),
            read_file(directory + "/mobilenet_iter_73000.caffemodel")};
}

Detector::Detector(const ModelFiles& model, float threshold)
    : net_(cv::dnn::readNetFromCaffe(model.prototxt, model.weights)),
      threshold_(threshold) {
    net_.setPreferableBackend(cv::dnn::DNN_BACKEND_OPENCV);
    net_.setPreferableTarget(cv::dnn::DNN_TARGET_CPU);
}

bool Detector::detect(const std::string& image_path, int frame_index,
                      std::vector<Detection>& out) {
    const cv::Mat image = cv::imread(image_path);
    if (image.empty()) return false;

    // The model expects 300x300 input scaled to the range -1 to 1.
    net_.setInput(cv::dnn::blobFromImage(image, 0.007843, cv::Size(300, 300),
                                         cv::Scalar(127.5, 127.5, 127.5), false, false));
    const cv::Mat output = net_.forward();

    // Output shape is [1, 1, N, 7]: image id, class, confidence, x1, y1, x2, y2.
    const float* row = output.ptr<float>();
    for (int i = 0; i < output.size[2]; ++i, row += 7) {
        const int class_id = static_cast<int>(row[1]);
        const float confidence = row[2];
        if (confidence < threshold_ || class_id < 1 || class_id >= kNumClasses) continue;

        Detection d{};
        d.frame = frame_index;
        d.class_id = class_id;
        d.confidence = confidence;
        d.x1 = std::clamp(row[3], 0.0f, 1.0f);
        d.y1 = std::clamp(row[4], 0.0f, 1.0f);
        d.x2 = std::clamp(row[5], 0.0f, 1.0f);
        d.y2 = std::clamp(row[6], 0.0f, 1.0f);
        const int centre_x = (to_pixel(d.x1, image.cols) + to_pixel(d.x2, image.cols)) / 2;
        const int centre_y = (to_pixel(d.y1, image.rows) + to_pixel(d.y2, image.rows)) / 2;
        d.colour = classify_colour(image.at<cv::Vec3b>(centre_y, centre_x));
        out.push_back(d);
    }
    return true;
}
