import os
import sys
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

WORLD_SIZES = [1, 2, 3, 4, 5, 6, 7, 8, 16]
NUM_ELEMENTS = [1, 7, 1024, 256 * 1024]  # 4B up to 1MB of float32

def rank_data(rank, n):
    # Unique values per rank so a misplaced chunk is detected
    return torch.arange(n, dtype=torch.float32) + rank * 1_000_000

def worker(rank, world_size, port, results):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group("gloo", rank=rank, world_size=world_size)

    failures = []
    for n in NUM_ELEMENTS:
        expected = torch.stack([rank_data(r, n) for r in range(world_size)])
        for name, fn in ALLGATHERS.items():
            if name in POW2_ONLY and not is_power_of_two(world_size):
                continue
            out = fn(rank_data(rank, n))
            if not torch.equal(out, expected):
                failures.append(f"allgather {name} n={n}")

        for name, fn in BROADCASTS.items():
            for root in range(world_size):
                tensor = rank_data(root, n) if rank == root else torch.zeros(n)
                out = fn(tensor, root=root)
                if not torch.equal(out, rank_data(root, n)):
                    failures.append(f"broadcast {name} n={n} root={root}")

    dist.barrier()
    dist.destroy_process_group()
    results[rank] = failures

def main():
    port = 29500
    all_ok = True
    for world_size in WORLD_SIZES:
        results = mp.Manager().dict()
        mp.spawn(worker, args=(world_size, port, results), nprocs=world_size, join=True)
        port += 1

        failures = sorted({f for r in range(world_size) for f in results[r]})
        status = "OK" if not failures else "FAIL"
        print(f"world_size={world_size:2d}: {status}")
        for f in failures:
            print(f"    {f}")
        all_ok &= not failures

    print("all tests passed" if all_ok else "some tests FAILED")
    sys.exit(0 if all_ok else 1)

if __name__ == "__main__":
    main()
