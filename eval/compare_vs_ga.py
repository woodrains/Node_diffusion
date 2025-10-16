from __future__ import annotations

import argparse
import sys
import time
import os

ROOT = "/root/Agile_HW_Development"
if ROOT not in sys.path:
    sys.path.append(ROOT)

from config_evaluator.load_raw_graph import load_txt_from_dir

# Numpy compatibility shim before importing Agile modules that may use deprecated aliases
try:
    import numpy as _np
    if not hasattr(_np, "int"):
        setattr(_np, "int", int)
    if not hasattr(_np, "bool"):
        setattr(_np, "bool", bool)
    if not hasattr(_np, "float"):
        setattr(_np, "float", float)
    if not hasattr(_np, "object"):
        setattr(_np, "object", object)
except Exception:
    pass

import ga as ga_mod
from HW_diff_1016_mlp.nn_search.searcher import nn_search


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--num", type=int, default=3)
    parser.add_argument("--T", type=int, default=30)
    parser.add_argument("--B", type=int, default=8)
    parser.add_argument("--M", type=int, default=4)
    parser.add_argument("--max-nodes", type=int, default=None, help="Filter to graphs with <= max-nodes to tame GA runtime")
    parser.add_argument("--gpu", type=int, default=3)
    args = parser.parse_args()

    graphs = load_txt_from_dir("/root/Agile_HW_Development/config_evaluator/graph_dataset/", 1)
    # Sort by ascending node count to prioritize smaller real graphs
    graphs = sorted(graphs, key=lambda g: g.number_of_nodes())
    if args.max_nodes is not None:
        graphs = [g for g in graphs if g.number_of_nodes() <= args.max_nodes]

    for idx in range(min(args.num, len(graphs))):
        Gs = graphs[idx: idx + 1]
        IIs = [min(6, g.number_of_nodes()) for g in Gs]
        start = [0 for _ in IIs]
        end = [8 for _ in IIs]
        task_mask = list(range(len(Gs)))

        print(f"[compare_vs_ga] Case {idx+1}/{args.num}, nodes={[g.number_of_nodes() for g in Gs]}")
        t0 = time.time()
        nn_ret = nn_search((idx, Gs, IIs, start, task_mask, end, None), T=args.T, B=args.B, M=args.M, verbose=False, device_idx=args.gpu)
        t1 = time.time()
        # Ensure GA runs from Agile root so its relative cache/model paths resolve
        cwd = os.getcwd()
        try:
            os.chdir(ROOT)
            ga_ret = ga_mod.ga_search((idx, Gs, IIs, start, task_mask, end, None), verbose=False)
        finally:
            os.chdir(cwd)
        t2 = time.time()
        _, [nn_ind, nn_area, _], _ = nn_ret
        _, [ga_ind, ga_area, _], _ = ga_ret
        print(f"  NN: area={nn_area:.2f}, time={t1-t0:.2f}s")
        print(f"  GA: area={ga_area:.2f}, time={t2-t1:.2f}s")


if __name__ == "__main__":
    main()
