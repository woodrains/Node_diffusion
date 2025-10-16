from __future__ import annotations

import argparse
import os
import pickle
import random
import sys
from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from HW_diff_1016_mlp.nn_search.models.gnn_mapper import GNNMapper, build_node_features
from HW_diff_1016_mlp.nn_search.energy import initial_partition_stats
from HW_diff_1016_mlp.nn_search.utils_agile import import_agile

ROOT = "/root/Agile_HW_1016" if os.path.exists("/root/Agile_HW_1016") else "/root/Agile_HW_Development"
AGILE_ROOT = "/root/Agile_HW_Development"
if AGILE_ROOT not in sys.path:
    sys.path.append(AGILE_ROOT)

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


def linear_schedule(T: int, high: float = 0.9, low: float = 0.1) -> List[float]:
    return [high - (high - low) * (t / max(1, T - 1)) for t in range(T)]


def build_global_ops(dataset) -> List[str]:
    ops = []
    seen = set()
    for (Gs, IIs, start, task_mask, end), ret in dataset:
        for G in Gs:
            for n in G.nodes():
                op = G.nodes()[n].get("op", "")
                if op not in seen:
                    seen.add(op)
                    ops.append(op)
    return ops


def local_idx_maps(stats, task_offsets: List[int]):
    maps = {}
    for ti, clist in stats.task_cluster_sets.items():
        maps[ti] = {int(c): i for i, c in enumerate(sorted(set([int(x) for x in clist])))}
    return maps


def make_dyn_feats(partition: np.ndarray, stats, t: int, T: int, task_offsets: List[int], mask: "np.ndarray|None" = None) -> torch.Tensor:
    N = partition.shape[0]
    dyn = np.zeros((N, 3), dtype=np.float32)
    maps = local_idx_maps(stats, task_offsets)
    for u in range(N):
        ti = stats.node_task[u]
        cmap = maps[ti]
        Ki = max(1, len(cmap))
        li = cmap[int(partition[u])]
        dyn[u, 0] = float(li) / max(1, Ki - 1)
        dyn[u, 1] = float(t) / float(max(1, T - 1))
        dyn[u, 2] = 0.0
    if mask is not None and mask.any():
        idx = np.where(mask)[0]
        dyn[idx, 2] = 1.0
    return torch.tensor(dyn, dtype=torch.float32)


def apply_noise(partition: np.ndarray, stats, mask_ratio: float, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
    """Return x_t and mask of noised nodes (bool array)."""
    N = partition.shape[0]
    m = max(1, int(N * mask_ratio))
    idxs = rng.choice(N, size=m, replace=False)
    x_t = partition.copy()
    mask = np.zeros((N,), dtype=bool)
    for u in idxs:
        ti = stats.node_task[int(u)]
        clist = stats.task_cluster_sets[ti]
        if len(clist) > 0:
            new_c = int(rng.choice(clist))
            x_t[int(u)] = new_c
            mask[int(u)] = True
    return x_t, mask


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--T", type=int, default=10)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--sched", choices=["linear"], default="linear")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    import_agile()  # ensure Agile imports ok for unpickle and LUT alias
    with open(args.data, "rb") as f:
        dataset = pickle.load(f)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    rng = np.random.default_rng(args.seed)
    mask_sched = linear_schedule(args.T) if args.sched == "linear" else linear_schedule(args.T)

    # Build global op list for stable static features
    global_ops = build_global_ops(dataset)

    model = None
    opt = None
    loss_fn = nn.CrossEntropyLoss()

    p_drop_cond = 0.1
    for epoch in range(args.epochs):
        total_loss = 0.0
        n_items = 0
        for (Gs, IIs, start, task_mask, end), ret in dataset:
            _, [best_ind, area, _], _ = ret
            part0 = best_ind.partition
            stats = initial_partition_stats(Gs, part0, best_ind.task_offset.tolist())
            # Static features
            # Condition vector (broadcast); drop with probability for CFG training
            cond = []
            for i, G in enumerate(Gs):
                Nn = max(1, G.number_of_nodes())
                cond.extend([float(IIs[i]) / float(Nn), float(start[i]) / 16.0, float(end[i]) / 16.0])
            cond.append(float(len(Gs)) / 8.0)
            cond.append(float(sum(g.number_of_nodes() for g in Gs)) / 1024.0)
            cond = np.array(cond, dtype=np.float32)
            use_cond = cond if (np.random.rand() > p_drop_cond) else np.zeros_like(cond)
            Xs = build_node_features(Gs, part0, stats.node_task, stats.out_edges, stats.in_edges, device=None, global_ops=global_ops, cond_vec=use_cond)
            # Choose a random time step and apply noise to x0
            t = rng.integers(low=0, high=max(1, args.T - 1))
            x_t, mask = apply_noise(part0, stats, mask_sched[int(t)], rng)
            dyn = make_dyn_feats(x_t, stats, int(t), args.T, best_ind.task_offset.tolist(), mask=mask)
            X = torch.cat([Xs, dyn], dim=1).to(device)

            # Labels: local class indices for x0
            labels = []
            for ti, (s, e) in enumerate(zip(best_ind.task_offset[:-1], best_ind.task_offset[1:])):
                clist = sorted(set(part0[s:e].tolist()))
                cmap = {c: i for i, c in enumerate(clist)}
                for u in range(s, e):
                    labels.append(cmap[int(part0[u])])
            labels = torch.tensor(labels, dtype=torch.long, device=device)
            K = int(labels.max().item() + 1)

            if model is None:
                model = GNNMapper(in_dim=X.shape[1]).to(device)
                opt = optim.Adam(model.parameters(), lr=args.lr)

            opt.zero_grad()
            logits = model(X, K=K, in_edges=stats.in_edges, out_edges=stats.out_edges)
            if mask.any():
                idx = torch.from_numpy(np.where(mask)[0]).long().to(device)
                loss = loss_fn(logits.index_select(0, idx), labels.index_select(0, idx))
            else:
                loss = loss_fn(logits, labels)
            loss.backward()
            opt.step()
            total_loss += float(loss.item())
            n_items += 1
        print(f"[train_diffusion] epoch {epoch} loss {total_loss / max(1, n_items):.4f}")

    os.makedirs("/root/HW_diff_1016_mlp/checkpoints", exist_ok=True)
    torch.save(model.state_dict(), "/root/HW_diff_1016_mlp/checkpoints/gnn_mapper_diff.pt")
    print("[train_diffusion] Saved model to HW_diff_1016_mlp/checkpoints/gnn_mapper_diff.pt")


if __name__ == "__main__":
    main()
