from __future__ import annotations

import copy
from typing import Dict, List, Optional
import os
import numpy as np
import torch

from .energy import PartitionStats, initial_partition_stats, EnergyGuidance
from .models.gnn_mapper import GNNMapper, build_node_features


def linear_mask_schedule(T: int, high: float = 0.9, low: float = 0.1) -> List[float]:
    return [high - (high - low) * (t / max(1, T - 1)) for t in range(T)]


class DiffusionSampler:
    def __init__(self, Gs, base_partition: np.ndarray, task_offsets: List[int], cond_vec: Optional["np.ndarray"] = None, device: Optional[str] = None, device_idx: Optional[int] = None):
        self.Gs = Gs
        self.base_partition = base_partition
        self.task_offsets = task_offsets
        # Enforce GPU usage; default to GPU3 when available
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is required; no GPU detected. Disable CPU fallback as requested.")
        if device is not None:
            self.device = device
        elif device_idx is not None:
            self.device = f"cuda:{int(device_idx)}"
        else:
            idx = 3 if torch.cuda.device_count() > 3 else 0
            self.device = f"cuda:{idx}"
        torch.cuda.set_device(int(self.device.split(":")[1]))
        self._cond_vec = cond_vec

        # Build initial stats and features
        self._stats = initial_partition_stats(Gs, base_partition.copy(), task_offsets)
        # Use a fixed global op list so feature dimension is stable
        ops = set()
        for G in Gs:
            for n in G.nodes():
                op = G.nodes()[n].get("op", "")
                ops.add(op)
        self._op_list = sorted(list(ops))
        # Build static features for conditional and unconditional branches (CFG)
        self._static_features_cond = build_node_features(
            Gs, base_partition, self._stats.node_task, self._stats.out_edges, self._stats.in_edges, device=None, global_ops=self._op_list, cond_vec=self._cond_vec
        )
        zero_cond = None
        if self._cond_vec is not None:
            import numpy as np
            zero_cond = np.zeros_like(self._cond_vec)
        self._static_features_uncond = build_node_features(
            Gs, base_partition, self._stats.node_task, self._stats.out_edges, self._stats.in_edges, device=None, global_ops=self._op_list, cond_vec=zero_cond
        )
        in_dim = self._static_features_cond.shape[1] + 3  # +3 dynamic scalars per node (curr local idx, t, mask_flag)
        self.model = GNNMapper(in_dim=in_dim).to(self.device)
        # Load trained weights if present
        try:
            ckpt_diff = "/root/HW_diff_1016_mlp/checkpoints/gnn_mapper_diff.pt"
            ckpt = "/root/HW_diff_1016_mlp/checkpoints/gnn_mapper.pt"
            if os.path.exists(ckpt_diff):
                self.model.load_state_dict(torch.load(ckpt_diff, map_location=self.device))
            elif os.path.exists(ckpt):
                self.model.load_state_dict(torch.load(ckpt, map_location=self.device))
        except Exception:
            pass
        self.model.eval()

    def _candidate_clusters_for_node(self, stats: PartitionStats, u: int) -> List[int]:
        ti = stats.node_task[u]
        return stats.task_cluster_sets[ti]

    def _sample_step_block(
        self,
        partition: np.ndarray,
        stats: PartitionStats,
        energy: EnergyGuidance,
        mask_ratio: float,
        lam: float,
    ) -> None:
        """Block-parallel update: compute all choices on pre-step snapshot, then commit moves."""
        N = partition.shape[0]
        m = max(1, int(N * mask_ratio))
        idxs = np.random.choice(N, size=m, replace=False)

        # Compute base logits for all nodes once
        with torch.no_grad():
            # Build dynamic features with mask flag on selected nodes
            self._dyn_feats = self._make_dyn_features(partition, stats, t=self._cur_t, T=self._cur_T, masked=idxs)
            feats_c = torch.cat([self._static_features_cond, self._dyn_feats], dim=1).to(self.device)
            feats_u = torch.cat([self._static_features_uncond, self._dyn_feats], dim=1).to(self.device)
            # K varies per node; compute with max-K then slice
            Ks = []
            cand_lists = {}
            for u in idxs:
                cl = self._candidate_clusters_for_node(stats, int(u))
                cand_lists[int(u)] = cl
                Ks.append(len(cl))
            K_max = max(1, max(Ks))
            logits_c_allK = self.model(
                feats_c, K=K_max,
                in_edges=self._stats.in_edges, out_edges=self._stats.out_edges,
            ).detach().cpu().numpy()
            logits_u_allK = self.model(
                feats_u, K=K_max,
                in_edges=self._stats.in_edges, out_edges=self._stats.out_edges,
            ).detach().cpu().numpy()

        # Decide choices without altering stats
        choices = []
        for u in idxs:
            cand_clusters = cand_lists[int(u)]
            K = len(cand_clusters)
            if K == 0:
                continue
            # Classifier-free guidance combine
            logits_c = logits_c_allK[int(u)][:K]
            logits_u = logits_u_allK[int(u)][:K]
            logits = logits_c + lam * (logits_c - logits_u)
            deltaE = np.zeros((K,), dtype=float)
            for i, c_new in enumerate(cand_clusters):
                deltaE[i] = energy.delta_energy_for_node(stats, partition, int(u), int(c_new))
            adj_logits = energy.adjust_logits(logits, deltaE, lam)
            # Hard degree mask: invalidate classes that would violate degree constraint
            valid = np.ones((K,), dtype=bool)
            for i, c_new in enumerate(cand_clusters):
                if energy.would_violate_degree(stats, partition, int(u), int(c_new)):
                    valid[i] = False
            mlog = np.max(adj_logits)
            base = np.exp(adj_logits - mlog)
            base = base * valid.astype(base.dtype)
            s = base.sum()
            if s <= 1e-8:
                # Fallback: ignore hard mask if all invalid
                probs = np.exp(adj_logits - mlog)
                probs = probs / (probs.sum() + 1e-8)
            else:
                probs = base / s
            choice = int(np.random.choice(K, p=probs))
            c_sel = int(cand_clusters[choice])
            choices.append((int(u), c_sel))

        # Commit all moves after decisions are made
        for u, c_sel in choices:
            energy.apply_move(stats, partition, int(u), int(c_sel))

    def sample(
        self,
        T: int = 30,
        B: int = 16,
        mask_sched: Optional[List[float]] = None,
        cfg_scale: float = 1.5,
        energy_guidance: Optional[EnergyGuidance] = None,
    ) -> List[np.ndarray]:
        mask_sched = mask_sched or linear_mask_schedule(T)
        energy = energy_guidance or EnergyGuidance()
        out: List[np.ndarray] = []
        for _ in range(B):
            part = self.base_partition.copy()
            stats = copy.deepcopy(self._stats)
            for t in range(T):
                lam = cfg_scale  # guidance scale
                # Maintain current t/T for dyn feature construction inside block step
                self._cur_t = t
                self._cur_T = T
                self._sample_step_block(part, stats, energy, mask_sched[t], lam)
            out.append(part)
        return out

    def _make_dyn_features(self, partition: np.ndarray, stats: PartitionStats, t: int, T: int, masked: Optional[List[int]] = None) -> torch.Tensor:
        # Build task-local cluster index maps
        maps = {}
        for ti, clist in stats.task_cluster_sets.items():
            maps[ti] = {int(c): i for i, c in enumerate(sorted(set([int(x) for x in clist])))}
        N = partition.shape[0]
        import numpy as np
        dyn = np.zeros((N, 3), dtype=np.float32)
        for u in range(N):
            ti = stats.node_task[u]
            cmap = maps[ti]
            Ki = max(1, len(cmap))
            li = cmap[int(partition[u])]
            dyn[u, 0] = float(li) / max(1, Ki - 1)
            dyn[u, 1] = float(t) / float(max(1, T - 1))
            dyn[u, 2] = 0.0
        if masked is not None:
            idx = np.array(masked, dtype=np.int64)
            idx = idx[(idx >= 0) & (idx < N)]
            dyn[idx, 2] = 1.0
        return torch.tensor(dyn, dtype=torch.float32)
