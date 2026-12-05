import argparse
import csv
import os
import statistics
import time
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from allgather import ring_allgather, recursive_doubling_allgather, swing_allgather, is_power_of_two
from broadcast import binarytree_broadcast, binomialtree_broadcast

ALLGATHERS = {
    "ring": ring_allgather,
    "recursive_doubling": recursive_doubling_allgather,
    "swing": swing_allgather,
}
BROADCASTS = {
    "binary_tree": binarytree_broadcast,
    "binomial_tree": binomialtree_broadcast,
}
POW2_ONLY = {"recursive_doubling", "swing"}

KB = 1024
MB = 1024 * KB

# Sweep 1: vary message size at a fixed number of ranks
SIZE_SWEEP_RANKS = 8
SIZE_SWEEP_BYTES = [2 ** i * KB for i in range(0, 17)]  # 1KB .. 64MB

# Sweep 2: vary number of ranks at a fixed message size
RANK_SWEEP_BYTES = 1 * MB
RANK_SWEEP_RANKS = list(range(2, 17))

FIELDS = ["sweep", "collective", "algorithm", "world_size", "message_bytes", "time_s"]

def repeats_for(size_bytes):
    # Fewer repetitions for large messages to keep the total runtime reasonable
    if size_bytes <= 64 * KB:
        return 20
    if size_bytes <= 4 * MB:
        return 10
    return 5

def time_collective(make_input, fn, reps):
    '''
    time one collective: warm up once, then for each repetition barrier, run, and
    take the slowest rank's time (completion time = when the last rank finishes)
    '''
    fn(*make_input())
    times = []
    for _ in range(reps):
        args = make_input()
        dist.barrier()
        start = time.perf_counter()
        fn(*args)
        elapsed = torch.tensor([time.perf_counter() - start], dtype=torch.float64)
        dist.all_reduce(elapsed, op=dist.ReduceOp.MAX)
        times.append(elapsed.item())
    return statistics.median(times)

def worker(rank, world_size, port, configs, results):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group("gloo", rank=rank, world_size=world_size)

    rows = []
    for sweep, collective, name, size_bytes in configs:
        n = size_bytes // 4  # float32 elements
        reps = repeats_for(size_bytes)

        if collective == "allgather":
            # message size = total gathered size, so each rank contributes 1/world_size of it
            block = max(1, n // world_size)
            fn = ALLGATHERS[name]
            t = time_collective(lambda: (torch.rand(block),), fn, reps)
        else:
            fn = BROADCASTS[name]
            t = time_collective(lambda: (torch.rand(n),), fn, reps)

        rows.append([sweep, collective, name, world_size, size_bytes, t])
        if rank == 0:
            print(f"  {collective:9s} {name:18s} p={world_size:2d} {size_bytes:>10d}B  {t * 1e3:9.3f} ms", flush=True)

    dist.barrier()
    dist.destroy_process_group()
    if rank == 0:
        results[world_size] = rows

def configs_for(world_size):
    configs = []
    sweeps = []
    if world_size == SIZE_SWEEP_RANKS:
        sweeps += [("size", s) for s in SIZE_SWEEP_BYTES]
    if world_size in RANK_SWEEP_RANKS:
        sweeps.append(("ranks", RANK_SWEEP_BYTES))

    for sweep, size_bytes in sweeps:
        for name in ALLGATHERS:
            if name in POW2_ONLY and not is_power_of_two(world_size):
                continue
            configs.append((sweep, "allgather", name, size_bytes))
        for name in BROADCASTS:
            configs.append((sweep, "broadcast", name, size_bytes))
    return configs

def main():
    parser = argparse.ArgumentParser(description="Benchmark the collective algorithms")
    parser.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "..", "results", "results.csv"))
    args = parser.parse_args()

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)

    world_sizes = sorted(set(RANK_SWEEP_RANKS) | {SIZE_SWEEP_RANKS})
    manager = mp.Manager()
    results = manager.dict()
    port = 29600
    for world_size in world_sizes:
        print(f"world_size={world_size}", flush=True)
        mp.spawn(worker, args=(world_size, port, configs_for(world_size), results), nprocs=world_size, join=True)
        port += 1

    with open(args.out, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(FIELDS)
        for world_size in world_sizes:
            writer.writerows(results[world_size])
    print(f"wrote {args.out}")

if __name__ == "__main__":
    main()
