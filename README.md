# CS 422 Assignment 5

# HW5 Collective Communication

## Algorithms

| Collective | Implementation |
| --- | --- |
| Binary tree broadcast | [`binarytree_broadcast` (line 4)](src/broadcast.py#L4) |
| Binomial tree broadcast | [`binomialtree_broadcast` (line 41)](src/broadcast.py#L41) |
| Ring all-gather | [`ring_allgather` (line 4)](src/allgather.py#L4) |
| Recursive doubling all-gather | [`recursive_doubling_allgather` (line 55)](src/allgather.py#L55) |
| Swing all-gather | [`swing_allgather` (line 127)](src/allgather.py#L127) |

## Benchmarking and plotting

| Task | Function |
| --- | --- |
| Run the collective algorithms | [`main` (line 54)](src/main.py#L54) |
| Run the collective benchmarks | [`main` (line 107)](src/benchmark.py#L107) |
| Run the broadcast benchmarks and generate both plots | [`main` (line 103)](broadcast_plot.py#L103) |
| Render and save a broadcast plot | [`save_plot` (line 73)](broadcast_plot.py#L73) |
| Plot all-gather timing by message size | [`plot_size_sweep` (line 24)](src/allgather_plot.py#L24) |
| Plot all-gather timing by rank count | [`plot_rank_sweep` (line 48)](src/allgather_plot.py#L48) |
