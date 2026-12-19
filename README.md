# Parallel object detection with MPI and OpenMP

Finds cars, people and other objects in traffic video with a MobileNet SSD network, and
compares three ways of running it in C++:

| Program | Processes | Threads | Idea |
|---|---|---|---|
| `detect_sequential` | 1 | 1 | Baseline |
| `detect_openmp` | 1 | N | Threads share the frames of one process |
| `detect_hybrid` | M | N each | MPI splits the frames between processes, OpenMP splits each share between threads |

All three find exactly the same objects, and a test checks this.

![A street with boxes drawn around a taxi, a pedestrian and a mail truck labelled as a bus](docs/demo.jpg)

The "bus" is really a mail truck: the model was never taught trucks, so it picks the closest
type it knows.

## Results

200 Full HD frames on a 4-core, 8-thread laptop CPU (Intel Core i5-1135G7, Ubuntu on WSL 2,
OpenCV 4.10). Each setup ran 5 times, in random order.

![Bar chart of the speedup of each setup](results/speedup.svg)

| Setup | Median time | Range | Speedup |
|---|---|---|---|
| Sequential | 9.94 s | 9.78–10.15 s | 1.00x |
| OpenCV's own threads only (8) | 5.55 s | 4.49–6.59 s | 1.79x |
| OpenMP, 2 threads | 6.68 s | 6.23–6.96 s | 1.49x |
| OpenMP, 4 threads | 4.57 s | 3.68–4.84 s | 2.18x |
| **OpenMP, 8 threads** | **3.40 s** | 3.31–4.97 s | **2.92x** |
| Hybrid, 2 ranks x 2 threads | 4.16 s | 3.95–4.42 s | 2.39x |
| Hybrid, 2 ranks x 4 threads | 3.89 s | 3.19–4.38 s | 2.55x |
| Hybrid, 4 ranks x 2 threads | 4.20 s | 3.95–5.32 s | 2.37x |

Every run is in [results/benchmark.csv](results/benchmark.csv). Laptop timings vary between
runs, so setups whose ranges overlap should be read as roughly equal.

### What I learned

- **A "sequential" baseline can be parallel without you noticing.** OpenCV uses every core by
  default. My first version compared against that, which hid most of the speedup. The baseline
  now limits OpenCV to one thread.
- **Splitting by frame beats splitting inside each frame.** With 8 threads, giving each thread
  whole frames took 3.40 s. Letting OpenCV divide the work within each frame took 5.55 s.
- **Each thread needs its own network.** `cv::dnn::Net` is not thread-safe, and a lock around a
  shared one would make the threads take turns.
- **Check where MPI puts your processes.** With two ranks, Open MPI pinned each one to a single
  core by default, along with all of its threads. The commands here use `--bind-to none`.
- **On one machine, MPI did not beat plain OpenMP.** Its advantage is being able to use several
  machines, which I have not tested.

## Build

Needs a C++17 compiler, CMake, OpenCV 4, Open MPI and ffmpeg. On Ubuntu:

```bash
sudo apt install g++ cmake libopencv-dev libopenmpi-dev openmpi-bin ffmpeg python3
cmake -B build
cmake --build build -j4
```

## Run

Download the model (23 MB) and cut a video of your own into frames:

```bash
python3 scripts/prepare_data.py --video traffic.mp4 --frames 200
```

Then run any version:

```bash
build/detect_sequential
build/detect_openmp --threads 8
mpirun --bind-to none -np 2 build/detect_hybrid --threads 4
```

You can also pass a video directly and save an annotated copy:

```bash
build/detect_openmp --input traffic.mp4 --annotate detected.mp4
```

`--csv` saves every detection, `--json` saves the timing and counts, and `--help` lists the
other options.

To check that the versions agree, and to repeat the benchmark:

```bash
ctest --test-dir build --output-on-failure
python3 scripts/benchmark.py
python3 scripts/plot_results.py
```

## How it works

1. The list of frames is read and sorted. In the hybrid version, rank 0 does this and
   broadcasts the list, so every rank works from the same one.
2. Each MPI rank takes an equal block of frames. Within a rank, OpenMP threads take the next
   frame whenever they are free.
3. Each thread keeps its own network and its own list of results, so there is no locking per
   frame.
4. The results are merged back into frame order, and rank 0 gathers them from the other ranks.

The measured time covers building the networks, reading the images and running detection. It
leaves out reading the model file from disk and writing the output. For the hybrid version, the
clock stops when the slowest rank is done.

## Limitations

- The network is small and knows only the 20 PASCAL VOC object types. It misses many small or
  distant objects and mislabels types it does not know, such as trucks. This project measures
  speed, not detection accuracy.
- Objects are counted in each frame separately, not tracked. One car visible in 50 frames counts
  as 50 detections.
- To use several machines, the model and frames must be at the same path on all of them.

## Credits

- Model: [MobileNet-SSD](https://github.com/chuanqi305/MobileNet-SSD) by chuanqi305, downloaded
  from [this copy](https://github.com/djmv/MobilNet_SSD_opencv).
- Video in the demo image: free stock footage from [Pixabay](https://pixabay.com).

This began as my final project for a Parallel and Distributed Computing course.

## License

The code is under the [MIT License](LICENSE). The model and the video have their own terms.
