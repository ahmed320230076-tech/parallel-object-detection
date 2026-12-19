#!/usr/bin/env python3
"""Time every version several times and save each run to a CSV file.

    python3 scripts/benchmark.py --repeats 5

The setups run one at a time, in a new random order each round, so that a
laptop slowing down as it heats up does not always hurt the same setup.
"""

import argparse
import csv
import json
import os
import random
import statistics
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def setups(build, cores):
    """Yields (name, ranks, threads, command)."""
    sequential, openmp, hybrid = (
        str(build / f"detect_{name}") for name in ("sequential", "openmp", "hybrid")
    )
    yield "Sequential", 1, 1, [sequential]
    yield f"OpenCV threads only ({cores})", 1, cores, [sequential, "--opencv-threads", str(cores)]
    threads = 1
    while threads <= cores:
        yield f"OpenMP {threads}", 1, threads, [openmp, "--threads", str(threads)]
        threads *= 2
    ranks = 2
    while ranks <= cores // 2:
        threads = 1
        while ranks * threads <= cores:
            # Without --bind-to none, Open MPI may pin each rank, and all its threads, to one core.
            yield (f"Hybrid {ranks}x{threads}", ranks, threads,
                   ["mpirun", "--bind-to", "none", "--oversubscribe", "-np", str(ranks),
                    hybrid, "--threads", str(threads)])
            threads *= 2
        ranks *= 2


def run(command, input_dir, model_dir, json_path):
    subprocess.run([*command, "--input", str(input_dir), "--model-dir", str(model_dir),
                    "--json", str(json_path)], check=True, stdout=subprocess.DEVNULL)
    return json.loads(json_path.read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--build", type=Path, default=ROOT / "build")
    parser.add_argument("--input", type=Path, default=ROOT / "data" / "frames")
    parser.add_argument("--model-dir", type=Path, default=ROOT / "models")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "benchmark.csv")
    args = parser.parse_args()

    configs = list(setups(args.build.resolve(), os.cpu_count()))
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        json_path = Path(tmp) / "run.json"
        # Warm up the disk cache; not recorded.
        run(configs[0][3], args.input, args.model_dir, json_path)
        for repeat in range(1, args.repeats + 1):
            for name, ranks, threads, command in random.sample(configs, len(configs)):
                data = run(command, args.input, args.model_dir, json_path)
                rows.append([name, ranks, threads, repeat, data["frames"],
                             f"{data['seconds']:.3f}", sum(data["counts"].values())])
            print(f"round {repeat} of {args.repeats} done", flush=True)

    order = [config[0] for config in configs]
    rows.sort(key=lambda row: (order.index(row[0]), row[3]))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["setup", "ranks", "threads", "repeat", "frames", "seconds", "objects"])
        writer.writerows(rows)

    times = {name: [float(r[5]) for r in rows if r[0] == name] for name in order}
    baseline = statistics.median(times["Sequential"])
    print(f"\n{'setup':<28}{'median s':>9}{'min':>8}{'max':>8}{'speedup':>9}")
    for name in order:
        middle = statistics.median(times[name])
        print(f"{name:<28}{middle:>9.2f}{min(times[name]):>8.2f}{max(times[name]):>8.2f}"
              f"{baseline / middle:>8.2f}x")
    print(f"\nsaved {args.output}")


if __name__ == "__main__":
    main()
