#include "report.hpp"

#include <cstdio>
#include <fstream>
#include <iostream>
#include <map>
#include <stdexcept>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>

namespace {

std::ofstream open_for_writing(const std::string& path) {
    std::ofstream file(path);
    if (!file) throw std::runtime_error("cannot write " + path);
    return file;
}

void write_csv(const RunResult& result, const std::string& path) {
    std::ofstream file = open_for_writing(path);
    file << "frame,class,confidence,colour,x1,y1,x2,y2\n";
    for (const Detection& d : result.detections) {
        char line[160];
        std::snprintf(line, sizeof line, "%d,%s,%.4f,%s,%.4f,%.4f,%.4f,%.4f\n", d.frame,
                      class_name(d.class_id), d.confidence, colour_name(d.colour),
                      d.x1, d.y1, d.x2, d.y2);
        file << line;
    }
}

void write_json(const RunResult& result, const std::map<std::string, int>& counts,
                const Options& options) {
    std::ofstream file = open_for_writing(options.json);
    file << "{\n  \"version\": \"" << result.version << "\",\n"
         << "  \"ranks\": " << result.ranks << ",\n"
         << "  \"threads\": " << result.threads << ",\n"
         << "  \"opencv_threads\": " << options.opencv_threads << ",\n"
         << "  \"frames\": " << result.frames << ",\n"
         << "  \"seconds\": " << result.seconds << ",\n"
         << "  \"counts\": {";
    const char* separator = "";
    for (const auto& [name, count] : counts) {
        file << separator << "\"" << name << "\": " << count;
        separator = ", ";
    }
    file << "}\n}\n";
}

void write_annotated_video(const RunResult& result, const std::vector<std::string>& frames,
                           const Options& options) {
    cv::VideoWriter writer;
    cv::Size size;
    std::size_t next = 0;
    for (int i = 0; i < static_cast<int>(frames.size()); ++i) {
        cv::Mat image = cv::imread(frames[i]);
        if (image.empty()) {
            while (next < result.detections.size() && result.detections[next].frame == i) ++next;
            continue;
        }
        const double scale = image.rows / 1080.0;
        const int line = std::max(1, cvRound(3 * scale));

        for (; next < result.detections.size() && result.detections[next].frame == i; ++next) {
            const Detection& d = result.detections[next];
            const cv::Point top_left(cvRound(d.x1 * image.cols), cvRound(d.y1 * image.rows));
            const cv::Point bottom_right(cvRound(d.x2 * image.cols), cvRound(d.y2 * image.rows));
            const cv::Scalar green(80, 200, 60);
            cv::rectangle(image, top_left, bottom_right, green, line);

            char label[64];
            std::snprintf(label, sizeof label, "%s %.0f%%", class_name(d.class_id),
                          d.confidence * 100);
            int baseline = 0;
            const cv::Size text = cv::getTextSize(label, cv::FONT_HERSHEY_SIMPLEX, scale, line,
                                                  &baseline);
            const int text_y = std::max(top_left.y, text.height + baseline);
            cv::rectangle(image, {top_left.x, text_y - text.height - baseline},
                          {top_left.x + text.width, text_y}, green, cv::FILLED);
            cv::putText(image, label, {top_left.x, text_y - baseline / 2},
                        cv::FONT_HERSHEY_SIMPLEX, scale, cv::Scalar(0, 0, 0), line, cv::LINE_AA);
        }

        if (!writer.isOpened()) {
            size = image.size();
            if (!writer.open(options.annotate, cv::VideoWriter::fourcc('m', 'p', '4', 'v'),
                             options.fps, size)) {
                throw std::runtime_error("cannot write video " + options.annotate);
            }
        }
        if (image.size() != size) cv::resize(image, image, size);
        writer.write(image);
    }
}

}  // namespace

void report(const RunResult& result, const std::vector<std::string>& frames,
            const Options& options) {
    std::map<std::string, int> counts;
    for (const Detection& d : result.detections) ++counts[class_name(d.class_id)];

    std::printf("%s: %d rank(s) x %d thread(s)\n", result.version.c_str(), result.ranks,
                result.threads);
    std::printf("  %d frames in %.2f s (%.1f frames/s)\n", result.frames, result.seconds,
                result.frames / result.seconds);
    if (result.unreadable > 0) std::printf("  %d unreadable frame(s) skipped\n", result.unreadable);
    for (const auto& [name, count] : counts) std::printf("  %-12s %d\n", name.c_str(), count);

    if (!options.csv.empty()) write_csv(result, options.csv);
    if (!options.json.empty()) write_json(result, counts, options);
    if (!options.annotate.empty()) write_annotated_video(result, frames, options);
}
