from __future__ import annotations

from typing import Dict, Optional, List
import torch
import torch.nn as nn


class NodeMLP(nn.Module):
    def __init__(self, in_dim: int, hidden: int, out_dim: int, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class GraphLayer(nn.Module):
    def __init__(self, hidden: int):
        super().__init__()
        self.lin_self = nn.Linear(hidden, hidden, bias=False)
        self.lin_in = nn.Linear(hidden, hidden, bias=False)
        self.lin_out = nn.Linear(hidden, hidden, bias=False)
        self.bn = nn.BatchNorm1d(hidden)
        self.act = nn.ReLU()

    def forward(self, h: torch.Tensor, in_edges: Dict[int, List[int]] | None, out_edges: Dict[int, List[int]] | None) -> torch.Tensor:
        N, H = h.shape
        hs = self.lin_self(h)
        if in_edges is None or out_edges is None:
            return self.act(self.bn(hs))
        device = h.device
        agg_in = torch.zeros_like(h)
        agg_out = torch.zeros_like(h)
        # Simple sum aggregators; normalize by degree
        for u, ins in in_edges.items():
            if len(ins) > 0:
                agg_in[u] = h[torch.tensor(ins, dtype=torch.long, device=device)].sum(0) / float(len(ins))
        for u, outs in out_edges.items():
            if len(outs) > 0:
                agg_out[u] = h[torch.tensor(outs, dtype=torch.long, device=device)].sum(0) / float(len(outs))
        h_msg = self.lin_in(agg_in) + self.lin_out(agg_out)
        out = self.act(self.bn(hs + h_msg))
        return out


class GNNMapper(nn.Module):
    """
    Lightweight graph encoder + cluster embedding head.
    - If in/out edge lists are provided, performs message passing.
    - Otherwise falls back to NodeMLP-only features.
    """

    def __init__(self, in_dim: int, hidden: int = 128, dropout: float = 0.1, max_K: int = 64, num_layers: int = 3):
        super().__init__()
        self.input = NodeMLP(in_dim, hidden, hidden, dropout)
        self.layers = nn.ModuleList([GraphLayer(hidden) for _ in range(max(1, num_layers))])
        self.proj = nn.Linear(hidden, hidden)
        self.cluster_emb = nn.Embedding(max_K, hidden)

    def forward(self, x: torch.Tensor, K: int, *, in_edges: Dict[int, List[int]] | None = None, out_edges: Dict[int, List[int]] | None = None) -> torch.Tensor:
        """
        Returns per-node, per-cluster logits of shape [N, K].
        The first K cluster embeddings are used (local class indices 0..K-1).
        If edge lists are provided, applies message passing before projection.
        """
        h = self.input(x)
        for layer in self.layers:
            h = layer(h, in_edges, out_edges)
        q = self.proj(h)                   # [N, H]
        E = self.cluster_emb.weight[:K, :] # [K, H]
        logits = torch.matmul(q, E.t())    # [N, K]
        return logits


def build_node_features(
    Gs,
    partition,
    node_task,
    out_edges,
    in_edges,
    device: Optional[str] = None,
    global_ops: Optional[List[str]] = None,
    cond_vec: Optional["np.ndarray"] = None,
):
    import numpy as np
    # Simple feature set: indeg, outdeg, task id (scaled), op one-hot if available
    if global_ops is None:
        ops = set()
        for G in Gs:
            for n in G.nodes():
                op = G.nodes()[n].get("op", "")
                ops.add(op)
        op_list = sorted(list(ops))
    else:
        op_list = list(global_ops)
    op_index = {op: i for i, op in enumerate(op_list)}

    N = sum(G.number_of_nodes() for G in Gs)
    cond_dim = 0 if cond_vec is None else int(len(cond_vec))
    F = 2 + 1 + len(op_list) + cond_dim
    X = np.zeros((N, F), dtype=float)
    offset = 0
    for ti, G in enumerate(Gs):
        for n in G.nodes():
            gid = offset + int(n)
            indeg = len(in_edges[gid])
            outdeg = len(out_edges[gid])
            X[gid, 0] = indeg
            X[gid, 1] = outdeg
            X[gid, 2] = float(ti) / max(1, len(Gs) - 1)
            op = G.nodes()[n].get("op", "")
            if op in op_index:
                X[gid, 3 + op_index[op]] = 1.0
            if cond_dim > 0:
                base = 3 + len(op_list)
                X[gid, base : base + cond_dim] = cond_vec
        offset += G.number_of_nodes()
    xt = torch.tensor(X, dtype=torch.float32)
    if device:
        xt = xt.to(device)
    return xt
