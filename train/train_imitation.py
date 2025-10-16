from __future__ import annotations

import argparse
import os
import pickle
import sys
from typing import List, Tuple

import torch
import torch.nn as nn
import torch.optim as optim

from HW_diff_1016_mlp.nn_search.models.gnn_mapper import GNNMapper, build_node_features
from HW_diff_1016_mlp.nn_search.cond import build_fixed_cond_vector
from HW_diff_1016_mlp.nn_search.energy import initial_partition_stats
from HW_diff_1016_mlp.nn_search.utils_agile import import_agile

ROOT = "/root/Agile_HW_Development"
if ROOT not in sys.path:
    sys.path.append(ROOT)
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--gpu", type=int, default=3, help="GPU index to use (e.g., 3 for GPU3)")
    args = parser.parse_args()

    # Ensure Agile modules are importable for unpickling
    import_agile()
    with open(args.data, "rb") as f:
        dataset = pickle.load(f)

    # Build a global op list across all graphs to keep feature dimension consistent
    global_ops = []
    seen = set()
    for (Gs, IIs, start, task_mask, end), ret in dataset:
        for G in Gs:
            for n in G.nodes():
                op = G.nodes()[n].get("op", "")
                if op not in seen:
                    seen.add(op)
                    global_ops.append(op)

    # Very lightweight imitation training: per-node cluster classification given teacher partition
    # Device selection: require CUDA and pin to requested GPU
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required; CPU fallback disabled by requirement.")
    torch.cuda.set_device(int(args.gpu))
    device = f"cuda:{int(args.gpu)}"
    model = None
    opt = None
    loss_fn = nn.CrossEntropyLoss()

    import numpy as np
    p_drop_cond = 0.1
    for epoch in range(args.epochs):
        total_loss = 0.0
        n_items = 0
        for (Gs, IIs, start, task_mask, end), ret in dataset:
            _, [best_ind, area, _], _ = ret
            part = best_ind.partition
            stats = initial_partition_stats(Gs, part, best_ind.task_offset.tolist())
            # Fixed-length condition vector; drop with prob p_drop_cond for CFG training
            cond = build_fixed_cond_vector(Gs, IIs, start, end, task_mask)
            use_cond = cond if (np.random.rand() > p_drop_cond) else np.zeros_like(cond)
            feats = build_node_features(Gs, part, stats.node_task, stats.out_edges, stats.in_edges, device=device, global_ops=global_ops, cond_vec=use_cond)
            in_dim = feats.shape[1]
            # Determine task-local cluster ids per node as labels 0..K_t-1
            labels = []
            for ti, (s, e) in enumerate(zip(best_ind.task_offset[:-1], best_ind.task_offset[1:])):
                cmap = {c: i for i, c in enumerate(sorted(set(part[s:e].tolist())))}
                for u in range(s, e):
                    labels.append(cmap[int(part[u])])
            labels = torch.tensor(labels, dtype=torch.long, device=device)
            K = int(labels.max().item() + 1)

            if model is None:
                model = GNNMapper(in_dim=in_dim).to(device)
                opt = optim.Adam(model.parameters(), lr=args.lr)

            opt.zero_grad()
            logits = model(feats, K=K, in_edges=stats.in_edges, out_edges=stats.out_edges)
            loss = loss_fn(logits, labels)
            loss.backward()
            opt.step()
            total_loss += float(loss.item())
            n_items += 1
        print(f"[train_imitation] epoch {epoch} loss {total_loss / max(1, n_items):.4f}")

    os.makedirs("/root/HW_diff_1016_mlp/checkpoints", exist_ok=True)
    torch.save(model.state_dict(), "/root/HW_diff_1016_mlp/checkpoints/gnn_mapper.pt")
    print("[train_imitation] Saved model to HW_diff_1016_mlp/checkpoints/gnn_mapper.pt")


if __name__ == "__main__":
    main()
