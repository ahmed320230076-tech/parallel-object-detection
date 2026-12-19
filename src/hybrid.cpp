// Distributed + shared memory: MPI splits the frames between processes, and each
// process splits its share between OpenMP threads.

#include <algorithm>
#include <iostream>
#include <memory>
#include <type_traits>

#include <mpi.h>
#include <omp.h>

#include "frames.hpp"
#include "openmp_worker.hpp"
#include "options.hpp"
#include "report.hpp"

namespace {

// Sends rank 0's list of paths to every rank as one block of '\0'-terminated strings.
void broadcast_paths(std::vector<std::string>& paths, int rank) {
    std::string packed;
    if (rank == 0) {
        for (const std::string& path : paths) packed.append(path).push_back('\0');
    }
    int size = static_cast<int>(packed.size());
    MPI_Bcast(&size, 1, MPI_INT, 0, MPI_COMM_WORLD);
    packed.resize(size);
    MPI_Bcast(packed.data(), size, MPI_CHAR, 0, MPI_COMM_WORLD);

    if (rank != 0) {
        for (std::size_t at = 0; at < packed.size(); at += paths.back().size() + 1) {
            paths.emplace_back(packed.c_str() + at);
        }
    }
}

// Collects every rank's detections on rank 0. Ranks own consecutive blocks of
// frames, so joining them in rank order keeps the frame order.
std::vector<Detection> gather_detections(const std::vector<Detection>& local, int rank, int ranks) {
    static_assert(std::is_trivially_copyable_v<Detection>);
    const int bytes = static_cast<int>(local.size() * sizeof(Detection));
    std::vector<int> sizes(ranks), offsets(ranks);
    MPI_Gather(&bytes, 1, MPI_INT, sizes.data(), 1, MPI_INT, 0, MPI_COMM_WORLD);

    std::vector<Detection> all;
    if (rank == 0) {
        int total = 0;
        for (int r = 0; r < ranks; ++r) {
            offsets[r] = total;
            total += sizes[r];
        }
        all.resize(total / sizeof(Detection));
    }
    MPI_Gatherv(local.data(), bytes, MPI_BYTE, all.data(), sizes.data(), offsets.data(), MPI_BYTE,
                0, MPI_COMM_WORLD);
    return all;
}

void run(const Options& options, int rank, int ranks) {
    cv::setNumThreads(options.opencv_threads);

    // Only rank 0 looks at the input, so every rank is sure to use the same list.
    std::unique_ptr<FrameSource> source;
    std::vector<std::string> frames;
    if (rank == 0) {
        source = std::make_unique<FrameSource>(options.input, options.max_frames);
        frames = source->paths();
    }
    broadcast_paths(frames, rank);
    const ModelFiles model = ModelFiles::load(options.model_dir);

    RunResult result;
    result.version = "hybrid";
    result.ranks = ranks;
    result.threads = options.threads > 0 ? options.threads : omp_get_max_threads();
    result.frames = static_cast<int>(frames.size());

    // Even blocks; the first `extra` ranks take one more frame.
    const int share = result.frames / ranks;
    const int extra = result.frames % ranks;
    const int begin = rank * share + std::min(rank, extra);
    const int end = begin + share + (rank < extra ? 1 : 0);

    // The barriers make the time cover the slowest rank.
    MPI_Barrier(MPI_COMM_WORLD);
    const double start = MPI_Wtime();
    const WorkerResult work =
        detect_with_openmp(frames, begin, end, result.threads, model, options);
    MPI_Barrier(MPI_COMM_WORLD);
    result.seconds = MPI_Wtime() - start;

    MPI_Reduce(&work.unreadable, &result.unreadable, 1, MPI_INT, MPI_SUM, 0, MPI_COMM_WORLD);
    result.detections = gather_detections(work.detections, rank, ranks);
    if (rank == 0) report(result, frames, options);
}

}  // namespace

int main(int argc, char** argv) {
    // Only the main thread of each process calls MPI.
    int provided = 0;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    int rank = 0, ranks = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &ranks);

    try {
        const Options options = parse_options(argc, argv, true);
        if (options.help) {
            if (rank == 0) std::cout << usage("mpirun -np N detect_hybrid", true);
        } else {
            run(options, rank, ranks);
        }
    } catch (const std::exception& e) {
        std::cerr << "error (rank " << rank << "): " << e.what() << std::endl;
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    MPI_Finalize();
    return 0;
}
