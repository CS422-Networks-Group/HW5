"""Benchmark the Gloo broadcasts and save two plots.

Run with Python 3.12 and the dependencies in requirements.txt:
    python broadcast_plot.py --max-ranks 8 --max-size-mib 64
"""

import argparse
import statistics
import tempfile
from pathlib import Path
from time import perf_counter

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from src.broadcast import binarytree_broadcast, binomialtree_broadcast

KIB = 1024
MIB = KIB * KIB
ALGORITHMS = {
    "Binary tree": binarytree_broadcast,
    "Binomial tree": binomialtree_broadcast,
}


def benchmark_worker(rank, world_size, rendezvous, sizes, trials, results):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", init_method=rendezvous, rank=rank, world_size=world_size
    )
    try:
        measurements = {}
        for size in sizes:
            # One uint8 element per byte of payload. Reuse the buffer across trials.
            tensor = torch.full((size,), int(rank == 0), dtype=torch.uint8)
            for name, broadcast in ALGORITHMS.items():
                dist.barrier()
                broadcast(tensor)
                samples = []
                for _ in range(trials):
                    dist.barrier()
                    start = perf_counter()
                    broadcast(tensor)
                    samples.append(perf_counter() - start)

                # Reduce each trial separately so the median uses whole broadcasts.
                elapsed = torch.tensor(samples, dtype=torch.float64)
                dist.reduce(elapsed, dst=0, op=dist.ReduceOp.MAX)
                if rank == 0:
                    measurements[size, name] = statistics.median(elapsed.tolist()) * 1000
        if rank == 0:
            results.put(measurements)
    finally:
        dist.destroy_process_group()


def benchmark(world_size, sizes, trials):
    with tempfile.TemporaryDirectory() as temp_dir:
        rendezvous = (Path(temp_dir) / "gloo").as_uri()
        results = mp.get_context("spawn").SimpleQueue()
        try:
            mp.spawn(
                benchmark_worker,
                args=(world_size, rendezvous, sizes, trials, results),
                nprocs=world_size,
            )
            return results.get()
        finally:
            results.close()


def save_plot(path, x_values, series, xlabel, title, *, log_sizes=False):
    # Load Matplotlib only in the parent process and render without a display.
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    for name, values in series.items():
        ax.plot(x_values, values, marker="o", label=name)
    if log_sizes:
        ax.set_xscale("log", base=2)
        tick_sizes = x_values[::2]
        if tick_sizes[-1] != x_values[-1]:
            tick_sizes = [*tick_sizes, x_values[-1]]
        labels = [
            f"{size // MIB} MiB" if size >= MIB else f"{size // KIB} KiB"
            for size in tick_sizes
        ]
        ax.set_xticks(tick_sizes, labels, rotation=35, ha="right")
    else:
        ax.set_xticks(x_values)
    ax.set_yscale("log")
    ax.set(xlabel=xlabel, ylabel="Median completion time (ms)", title=title)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-ranks", type=int, default=8)
    parser.add_argument("--max-size-mib", type=int, default=64)
    parser.add_argument("--fixed-size-kib", type=int, default=1024)
    parser.add_argument("--trials", type=int, default=15)
    parser.add_argument("--output-dir", type=Path, default=Path("."))
    args = parser.parse_args()
    if args.max_ranks < 2:
        parser.error("--max-ranks must be at least 2")
    if not 0 < args.fixed_size_kib <= args.max_size_mib * KIB:
        parser.error("--fixed-size-kib must be positive and within --max-size-mib")
    if args.trials < 1:
        parser.error("--trials must be positive")

    max_size = args.max_size_mib * MIB
    sizes = [1 << exponent for exponent in range(10, max_size.bit_length())]
    if sizes[-1] < max_size:
        sizes.append(max_size)
    fixed_size = args.fixed_size_kib * KIB
    ranks = list(range(2, args.max_ranks + 1))
    results = {}
    for world_size in ranks:
        payloads = [fixed_size]
        if world_size == args.max_ranks:
            payloads = sorted({fixed_size, *sizes})
        print(f"Benchmarking {world_size} ranks ({len(payloads)} message sizes)", flush=True)
        results[world_size] = benchmark(world_size, payloads, args.trials)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    save_plot(
        args.output_dir / "broadcast_message_sizes.png",
        sizes,
        {
            name: [results[args.max_ranks][size, name] for size in sizes]
            for name in ALGORITHMS
        },
        "Message size",
        f"Broadcast by message size ({args.max_ranks} ranks)",
        log_sizes=True,
    )
    save_plot(
        args.output_dir / "broadcast_rank_counts.png",
        ranks,
        {name: [results[rank][fixed_size, name] for rank in ranks] for name in ALGORITHMS},
        "Number of ranks",
        f"Broadcast by rank count ({args.fixed_size_kib / KIB:g} MiB message)",
    )


if __name__ == "__main__":
    main()
