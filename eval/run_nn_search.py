from __future__ import annotations

import argparse
import os
import sys

ROOT = "/root/Agile_HW_Development"
if ROOT not in sys.path:
    sys.path.append(ROOT)

from config_evaluator.load_raw_graph import load_txt_from_dir
from HW_diff_1016_mlp.nn_search.searcher import nn_search


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample", type=int, default=1, help="How many task graphs to include")
    parser.add_argument("--T", type=int, default=30)
    parser.add_argument("--B", type=int, default=8)
    parser.add_argument("--M", type=int, default=4)
    parser.add_argument("--gpu", type=int, default=3)
    args = parser.parse_args()

    graphs = load_txt_from_dir("/root/Agile_HW_Development/config_evaluator/graph_dataset/", 1)
    Gs = graphs[: max(1, args.sample)]
    IIs = [min(6, g.number_of_nodes()) for g in Gs]
    start = [0 for _ in IIs]
    end = [8 for _ in IIs]
    task_mask = list(range(len(Gs)))

    print(f"[run_nn_search] Running NN search on {len(Gs)} tasks: sizes={[g.number_of_nodes() for g in Gs]}")
    ret = nn_search((0, Gs, IIs, start, task_mask, end, None), T=args.T, B=args.B, M=args.M, verbose=True, device_idx=args.gpu)
    _, [best_ind, area, _], gen = ret
    print(f"[run_nn_search] Done. gen={gen}, area={area}")


if __name__ == "__main__":
    main()
