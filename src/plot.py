import argparse
import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

HERE = os.path.dirname(__file__)

LABELS = {
    "ring": "Ring",
    "recursive_doubling": "Recursive doubling",
    "swing": "Swing",
}

def format_bytes(x, _pos=None):
    for unit in ("B", "KB", "MB", "GB"):
        if x < 1024:
            return f"{x:g}{unit}"
        x /= 1024
    return f"{x:g}TB"

def plot_size_sweep(df, out_dir):
    data = df[df.sweep == "size"]
    world_size = data.world_size.iloc[0]

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for name, group in data.groupby("algorithm", sort=False):
        group = group.sort_values("message_bytes")
        ax.plot(group.message_bytes, group.time_s * 1e3, marker="o", markersize=4, label=LABELS[name])

    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.xaxis.set_major_formatter(FuncFormatter(format_bytes))
    ax.set_xlabel("Total gathered size")
    ax.set_ylabel("Completion time (ms)")
    ax.set_title(f"AllGather: completion time vs message size ({world_size} ranks)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()

    path = os.path.join(out_dir, "allgather_vs_size.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path

def plot_rank_sweep(df, out_dir):
    data = df[df.sweep == "ranks"]
    size_bytes = data.message_bytes.iloc[0]

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for name, group in data.groupby("algorithm", sort=False):
        group = group.sort_values("world_size")
        ax.plot(group.world_size, group.time_s * 1e3, marker="o", markersize=4, label=LABELS[name])

    ax.set_xticks(sorted(data.world_size.unique()))
    ax.set_xlabel("Number of ranks")
    ax.set_ylabel("Completion time (ms)")
    ax.set_title(f"AllGather: completion time vs ranks ({format_bytes(size_bytes)})")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()

    path = os.path.join(out_dir, "allgather_vs_ranks.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path

def main():
    parser = argparse.ArgumentParser(description="Plot AllGather benchmark results")
    parser.add_argument("--csv", default=os.path.join(HERE, "..", "results", "results.csv"))
    parser.add_argument("--out-dir", default=os.path.join(HERE, "..", "plots"))
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    df = pd.read_csv(args.csv)
    df = df[df.collective == "allgather"]

    print(plot_size_sweep(df, args.out_dir))
    print(plot_rank_sweep(df, args.out_dir))

if __name__ == "__main__":
    main()
