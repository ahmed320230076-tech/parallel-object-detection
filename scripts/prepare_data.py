#!/usr/bin/env python3
"""Download the detection model and cut a video into frames.

    python3 scripts/prepare_data.py --video traffic.mp4 --frames 200
"""

import argparse
import hashlib
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODEL_URL = "https://raw.githubusercontent.com/djmv/MobilNet_SSD_opencv/master/"
MODEL_FILES = {
    "deploy.prototxt": (
        "MobileNetSSD_deploy.prototxt",
        "e781559c4f5beaec2a486ccd952af5b6fa408e9498761bf5f4fb80b4e9f0d25e",
    ),
    "mobilenet_iter_73000.caffemodel": (
        "MobileNetSSD_deploy.caffemodel",
        "761c86fbae3d8361dd454f7c740a964f62975ed32f4324b8b85994edec30f6af",
    ),
}


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fetch_model(folder):
    folder.mkdir(parents=True, exist_ok=True)
    for name, (remote_name, expected) in MODEL_FILES.items():
        target = folder / name
        if target.exists() and sha256(target) == expected:
            print(f"{name}: already there")
            continue
        print(f"{name}: downloading")
        partial = folder / (name + ".part")
        urllib.request.urlretrieve(MODEL_URL + remote_name, partial)
        if sha256(partial) != expected:
            partial.unlink()
            sys.exit(f"{name}: the download does not match the expected checksum")
        partial.replace(target)


def extract_frames(video, folder, count):
    if not video.is_file():
        sys.exit(f"video not found: {video}")
    if shutil.which("ffmpeg") is None:
        sys.exit("ffmpeg is needed to extract frames (sudo apt install ffmpeg)")
    if folder.exists() and any(folder.iterdir()):
        sys.exit(f"{folder} already has files in it; delete it first to replace the frames")
    folder.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(video), "-frames:v", str(count), "-q:v", "2",
         str(folder / "frame_%05d.jpg")],
        check=True,
    )
    print(f"{len(list(folder.glob('*.jpg')))} frames written to {folder}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--video", type=Path, help="video to cut into frames")
    parser.add_argument("--frames", type=int, default=200, help="how many frames (default: 200)")
    parser.add_argument("--frame-dir", type=Path, default=ROOT / "data" / "frames")
    parser.add_argument("--model-dir", type=Path, default=ROOT / "models")
    args = parser.parse_args()

    fetch_model(args.model_dir)
    if args.video:
        extract_frames(args.video, args.frame_dir, args.frames)


if __name__ == "__main__":
    main()
