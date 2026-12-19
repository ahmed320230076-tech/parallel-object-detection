#!/usr/bin/env python3
"""Draw the speedup chart from the benchmark results, using only the standard library.

    python3 scripts/plot_results.py
"""

import csv
import math
import statistics
from collections import defaultdict
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

STYLE = """
  text { font-family: system-ui, -apple-system, "Segoe UI", sans-serif; font-size: 13px; fill: #191919; }
  .title { font-size: 16px; font-weight: 600; }
  .quiet { fill: #666666; }
  .surface { fill: #ffffff; }
  .bar { fill: #257de0; }
  .grid { stroke: #e7e7e7; }
  .axis { stroke: #c2c2c2; }
  @media (prefers-color-scheme: dark) {
    text { fill: #efefef; }
    .quiet { fill: #9c9c9c; }
    .surface { fill: #191919; }
    .bar { fill: #338ced; }
    .grid { stroke: #303030; }
    .axis { stroke: #474747; }
  }"""


def main():
    times = defaultdict(list)
    with (ROOT / "results" / "benchmark.csv").open(newline="") as file:
        for row in csv.DictReader(file):
            times[row["setup"]].append(float(row["seconds"]))
    medians = {name: statistics.median(values) for name, values in times.items()}
    speedups = {name: medians["Sequential"] / value for name, value in medians.items()}

    left, top, row_height, bar, plot = 210, 78, 30, 18, 500
    width, bottom = left + plot + 60, top + row_height * len(speedups)
    limit = max(1, math.ceil(max(speedups.values())))
    scale = plot / limit

    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {bottom + 34}" '
        f'width="{width}" height="{bottom + 34}" role="img" aria-labelledby="title">',
        '<title id="title">Speedup of each setup over the sequential version</title>',
        f"<style>{STYLE}\n</style>",
        f'<rect class="surface" width="{width}" height="{bottom + 34}" rx="6"/>',
        '<text class="title" x="20" y="30">Speedup over one thread</text>',
        '<text class="quiet" x="20" y="51">'
        "Median of repeated runs; higher is better. Hybrid is MPI ranks x OpenMP threads.</text>",
    ]
    for tick in range(limit + 1):
        x = left + tick * scale
        svg.append(f'<line class="{"grid" if tick else "axis"}" x1="{x:.1f}" y1="{top}" '
                   f'x2="{x:.1f}" y2="{bottom}"/>')
        svg.append(f'<text class="quiet" x="{x:.1f}" y="{bottom + 20}" '
                   f'text-anchor="middle">{tick}x</text>')
    for i, (name, speedup) in enumerate(speedups.items()):
        y, w = top + i * row_height + (row_height - bar) / 2, speedup * scale
        svg.append(f'<text x="{left - 10}" y="{y + 13}" text-anchor="end">{escape(name)}</text>')
        # Rounded at the data end, square at the baseline.
        svg.append(f'<path class="bar" d="M{left} {y}h{w - 4:.1f}a4 4 0 0 1 4 4v{bar - 8}'
                   f'a4 4 0 0 1 -4 4H{left}z"/>')
        svg.append(f'<text x="{left + w + 7:.1f}" y="{y + 13}">{speedup:.2f}x</text>')
    svg.append("</svg>\n")

    output = ROOT / "results" / "speedup.svg"
    output.write_text("\n".join(svg), encoding="utf-8", newline="\n")
    print(f"saved {output}")


if __name__ == "__main__":
    main()
