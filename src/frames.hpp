#pragma once

#include <filesystem>
#include <string>
#include <vector>

// The sorted list of images to process. A video is first unpacked into a
// temporary folder of JPEGs, which is deleted when this object goes away.
class FrameSource {
public:
    // max_frames = 0 means no limit.
    FrameSource(const std::string& input, int max_frames);
    ~FrameSource();
    FrameSource(const FrameSource&) = delete;
    FrameSource& operator=(const FrameSource&) = delete;

    const std::vector<std::string>& paths() const { return paths_; }

private:
    void unpack_video(const std::string& video, int max_frames);
    void remove_temp_dir();

    std::vector<std::string> paths_;
    std::filesystem::path temp_dir_;
};
