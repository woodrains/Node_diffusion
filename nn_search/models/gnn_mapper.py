from __future__ import annotations

from typing import Dict, Optional, List
import torch
import torch.nn as nn
import math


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


class GraphTransformerLayer(nn.Module):
    """
    Lightweight graph transformer layer with neighborhood attention.
    For each node u, attends over {u} ∪ N_in(u) ∪ N_out(u).
    """

    def __init__(self, hidden: int, num_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        assert hidden % num_heads == 0, "hidden must be divisible by num_heads"
        self.hidden = hidden
        self.num_heads = num_heads
        self.head_dim = hidden // num_heads
        self.q_proj = nn.Linear(hidden, hidden, bias=False)
        self.k_proj = nn.Linear(hidden, hidden, bias=False)
        self.v_proj = nn.Linear(hidden, hidden, bias=False)
        self.o_proj = nn.Linear(hidden, hidden, bias=False)
        self.attn_drop = nn.Dropout(dropout)
        self.ffn = nn.Sequential(
            nn.Linear(hidden, hidden * 4), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden * 4, hidden), nn.Dropout(dropout),
        )
        self.norm1 = nn.LayerNorm(hidden)
        self.norm2 = nn.LayerNorm(hidden)

    def _attend(self, h: torch.Tensor, in_edges: Dict[int, List[int]] | None, out_edges: Dict[int, List[int]] | None) -> torch.Tensor:
        N, H = h.shape
        device = h.device
        q = self.q_proj(h).view(N, self.num_heads, self.head_dim)
        k = self.k_proj(h).view(N, self.num_heads, self.head_dim)
        v = self.v_proj(h).view(N, self.num_heads, self.head_dim)
        scale = 1.0 / math.sqrt(self.head_dim)
        out = torch.zeros_like(q)
        # Fallback to full self-attention if edges are unavailable (small N recommended)
        if in_edges is None or out_edges is None:
            # [N, heads, d] x [N, heads, d] -> [heads, N, N]
            attn_scores = torch.einsum('nhd,mhd->hnm', q, k) * scale
            attn = torch.softmax(attn_scores, dim=-1)
            attn = self.attn_drop(attn)
            ctx = torch.einsum('hnm,mhd->nhd', attn, v)
            out = ctx
            return out.view(N, H)
        for u in range(N):
            neigh = set([u])
            if u in in_edges:
                neigh.update(int(x) for x in in_edges[u])
            if u in out_edges:
                neigh.update(int(x) for x in out_edges[u])
            idx = torch.tensor(sorted(neigh), dtype=torch.long, device=device)
            q_u = q[u]  # [heads, d]
            k_n = k.index_select(0, idx)  # [len, heads, d]
            v_n = v.index_select(0, idx)
            # [heads, d] · [len, heads, d] -> [heads, len]
            scores = (q_u.unsqueeze(0) * k_n).sum(-1).transpose(0, 1) * scale
            attn = torch.softmax(scores, dim=-1)
            attn = self.attn_drop(attn)
            # [heads, len] x [len, heads, d] -> [heads, d]
            ctx = torch.einsum('hl,lhd->hd', attn, v_n)
            out[u] = ctx
        return out.view(N, H)

    def forward(self, h: torch.Tensor, in_edges: Dict[int, List[int]] | None, out_edges: Dict[int, List[int]] | None) -> torch.Tensor:
        attn_out = self._attend(h, in_edges, out_edges)
        h = self.norm1(h + self.o_proj(attn_out))
        ff = self.ffn(h)
        h = self.norm2(h + ff)
        return h


class GNNMapper(nn.Module):
    """
    Lightweight graph encoder + cluster embedding head.
    - If in/out edge lists are provided, performs message passing.
    - Otherwise falls back to NodeMLP-only features.
    """

    def __init__(self, in_dim: int, hidden: int = 128, dropout: float = 0.1, max_K: int = 64, num_layers: int = 3, num_heads: int = 4):
        super().__init__()
        self.input = NodeMLP(in_dim, hidden, hidden, dropout)
        self.layers = nn.ModuleList([GraphTransformerLayer(hidden, num_heads=num_heads, dropout=dropout) for _ in range(max(1, num_layers))])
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
    lap_dim: int = 8,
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
    F = 2 + 1 + len(op_list) + cond_dim + (lap_dim if lap_dim and lap_dim > 0 else 0)
    X = np.zeros((N, F), dtype=float)
    offset = 0
    for ti, G in enumerate(Gs):
        # Structural positional encoding via Laplacian eigenvectors (on undirected version)
        lap_pe = None
        if lap_dim and lap_dim > 0:
            try:
                import numpy as _np
                import networkx as nx
                n = G.number_of_nodes()
                if n > 0:
                    nodes_sorted = list(sorted(int(x) for x in G.nodes()))
                    A = nx.to_numpy_array(G.to_undirected(), nodelist=nodes_sorted, dtype=float)
                    deg = A.sum(axis=1)
                    deg[deg <= 0.0] = 1.0
                    D_inv_sqrt = _np.diag(1.0 / _np.sqrt(deg))
                    L = _np.eye(n) - D_inv_sqrt @ A @ D_inv_sqrt
                    # Dense eigen-decomposition
                    evals, evecs = _np.linalg.eigh(L)
                    k = min(lap_dim, max(0, n - 1))
                    if k > 0:
                        # Skip the first trivial eigenvector (corresponding to eigenvalue ~0)
                        lap_pe = _np.asarray(evecs[:, 1: 1 + k], dtype=_np.float64)
                        if lap_pe.shape[1] < lap_dim:
                            pad = _np.zeros((n, lap_dim - lap_pe.shape[1]), dtype=_np.float64)
                            lap_pe = _np.concatenate([lap_pe, pad], axis=1)
                    else:
                        lap_pe = _np.zeros((n, lap_dim), dtype=_np.float64)
            except Exception:
                lap_pe = None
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
            if lap_dim and lap_dim > 0:
                base2 = 3 + len(op_list) + cond_dim
                if lap_pe is not None:
                    # Map local node id to row in lap_pe
                    # If node labels are contiguous from 0..n-1, use directly
                    # Otherwise compute local index via sorted order
                    try:
                        # fast path for contiguous labels
                        X[gid, base2 : base2 + lap_dim] = lap_pe[int(n)]
                    except Exception:
                        # fallback to map
                        nodes_sorted = list(sorted(int(x) for x in G.nodes()))
                        idx_map = {int(nid): i for i, nid in enumerate(nodes_sorted)}
                        X[gid, base2 : base2 + lap_dim] = lap_pe[idx_map[int(n)]]
        offset += G.number_of_nodes()
    xt = torch.tensor(X, dtype=torch.float32)
    if device:
        xt = xt.to(device)
    return xt
