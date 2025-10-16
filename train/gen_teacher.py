from __future__ import annotations

import argparse
import os
import pickle
import random
import sys
from typing import List, Tuple

import networkx as nx

ROOT = "/root/Agile_HW_Development"
if ROOT not in sys.path:
    sys.path.append(ROOT)

from config_evaluator.load_raw_graph import load_txt_from_dir
from HW_diff_1016_mlp.nn_search.utils_agile import import_agile

# Numpy compatibility shim for Agile repo deprecated aliases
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


def sample_tasks(graphs: List[nx.DiGraph], max_tasks: int = 3, max_ii: int = 8, n_samples: int = 32):
    configs = []
    for _ in range(n_samples):
        n_t = random.randint(1, max_tasks)
        idxs = random.sample(range(len(graphs)), n_t)
        IIs = [random.randint(1, min(max_ii, graphs[i].number_of_nodes())) for i in idxs]
        Gs = [graphs[i] for i in idxs]
        start = [0 for _ in IIs]
        end = [8 for _ in IIs]
        task_mask = list(range(len(Gs)))
        configs.append((Gs, IIs, start, task_mask, end))
    return configs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="/root/HW_diff_1016_mlp/data/teacher.pkl")
    parser.add_argument("--num", type=int, default=8, help="Number of GA samples")
    parser.add_argument("--max-tasks", type=int, default=3)
    parser.add_argument("--max-ii", type=int, default=8)
    parser.add_argument("--max-nodes", type=int, default=None, help="Filter graphs by node count to keep GA runtime feasible")
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    graphs = load_txt_from_dir("/root/Agile_HW_Development/config_evaluator/graph_dataset/", 1)
    # Optional filter by size (real graphs only, no synthetic)
    if args.max_nodes is not None:
        graphs = [g for g in graphs if g.number_of_nodes() <= args.max_nodes]
    cfgs = sample_tasks(graphs, max_tasks=args.max_tasks, max_ii=args.max_ii, n_samples=args.num)

    dataset = []
    for i, (Gs, IIs, start, task_mask, end) in enumerate(cfgs):
        print(f"[gen_teacher] Running GA {i+1}/{len(cfgs)} with {len(Gs)} tasks")
        # Run GA from Agile root to resolve relative paths and caches
        cwd = os.getcwd()
        try:
            os.chdir(ROOT)
            # Warm import to patch LUT alias ('absd' -> 'abds') and numpy compat
            import_agile()
            ret = ga_mod.ga_search((i, Gs, IIs, start, task_mask, end, None), verbose=False)
        finally:
            os.chdir(cwd)
        # ret: (task_idx, [best_ind, area, connection], gen)
        dataset.append(((Gs, IIs, start, task_mask, end), ret))

    with open(args.out, "wb") as f:
        pickle.dump(dataset, f)
    print(f"[gen_teacher] Saved {len(dataset)} samples to {args.out}")


if __name__ == "__main__":
    main()
