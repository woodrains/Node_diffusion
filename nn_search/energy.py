from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple, Iterable
import numpy as np
import networkx as nx


@dataclass
class PartitionStats:
    # Mapping: cluster -> set of incoming neighbor clusters
    in_neighbors: Dict[int, set]
    # Mapping: cluster -> set of outgoing neighbor clusters
    out_neighbors: Dict[int, set]
    # Pair edge counts between clusters: (src, dst) -> count
    pair_counts: Dict[Tuple[int, int], int]
    # Cluster sizes: cluster -> |V_cluster|
    cluster_sizes: Dict[int, int]
    # Node → (task_id, local_id) and edges per node
    node_task: Dict[int, int]
    out_edges: Dict[int, List[int]]
    in_edges: Dict[int, List[int]]
    # Task-wise cluster id sets to restrict moves
    task_cluster_sets: Dict[int, List[int]]


def build_global_edges(Gs: List[nx.DiGraph]) -> Tuple[Dict[int, List[int]], Dict[int, List[int]], Dict[int, int]]:
    out_edges: Dict[int, List[int]] = {}
    in_edges: Dict[int, List[int]] = {}
    node_task: Dict[int, int] = {}
    offset = 0
    for ti, G in enumerate(Gs):
        for n in G.nodes():
            gid = offset + int(n)
            node_task[gid] = ti
            out_edges[gid] = []
            in_edges[gid] = []
        for u, v in G.edges():
            gu, gv = offset + int(u), offset + int(v)
            out_edges[gu].append(gv)
            in_edges[gv].append(gu)
        offset += G.number_of_nodes()
    return out_edges, in_edges, node_task


def initial_partition_stats(
    Gs: List[nx.DiGraph],
    partition: np.ndarray,
    task_offsets: List[int],
) -> PartitionStats:
    out_edges, in_edges, node_task = build_global_edges(Gs)
    in_neighbors: Dict[int, set] = {}
    out_neighbors: Dict[int, set] = {}
    pair_counts: Dict[Tuple[int, int], int] = {}
    cluster_sizes: Dict[int, int] = {}
    task_cluster_sets: Dict[int, List[int]] = {}

    # Build sizes and per-task cluster id sets
    uniq = np.unique(partition)
    for c in uniq:
        cluster_sizes[int(c)] = int((partition == c).sum())
        in_neighbors[int(c)] = set()
        out_neighbors[int(c)] = set()

    # Per task cluster id lists
    for ti in range(len(Gs)):
        s, e = task_offsets[ti], task_offsets[ti + 1]
        ids = np.unique(partition[s:e])
        task_cluster_sets[ti] = [int(x) for x in ids.tolist()]

    # Build pair counts and neighbor sets
    for u, outs in out_edges.items():
        cu = int(partition[u])
        for v in outs:
            cv = int(partition[v])
            pair_counts[(cu, cv)] = pair_counts.get((cu, cv), 0) + 1
            if cu != cv:
                out_neighbors[cu].add(cv)
                in_neighbors[cv].add(cu)

    return PartitionStats(
        in_neighbors=in_neighbors,
        out_neighbors=out_neighbors,
        pair_counts=pair_counts,
        cluster_sizes=cluster_sizes,
        node_task=node_task,
        out_edges=out_edges,
        in_edges=in_edges,
        task_cluster_sets=task_cluster_sets,
    )


class EnergyGuidance:
    def __init__(self, weights: Dict[str, float] | None = None, degree_constraint: int = 8):
        self.weights = weights or {
            "cut": 1.0,
            "deg": 2.0,
            "reg": 0.5,
            "instr": 0.3,
            "bal": 0.2,
            "ii": 0.0,
        }
        self.degree_constraint = degree_constraint

    def _delta_cut(self, stats: PartitionStats, partition: np.ndarray, u: int, c_new: int) -> int:
        c_old = int(partition[u])
        if c_new == c_old:
            return 0
        outs = stats.out_edges[u]
        ins = stats.in_edges[u]

        # Outgoing changes
        out_total = len(outs)
        num_out_to_old = sum(1 for v in outs if int(partition[v]) == c_old)
        num_out_to_new = sum(1 for v in outs if int(partition[v]) == c_new)
        d_out = (out_total - num_out_to_new) - (out_total - num_out_to_old)  # = old_same - new_same

        # Incoming changes
        in_total = len(ins)
        num_in_from_old = sum(1 for v in ins if int(partition[v]) == c_old)
        num_in_from_new = sum(1 for v in ins if int(partition[v]) == c_new)
        d_in = (in_total - num_in_from_new) - (in_total - num_in_from_old)

        return d_out + d_in

    def _deg_after(self, base: int) -> int:
        return max(0, base - self.degree_constraint)

    def _delta_deg(self, stats: PartitionStats, partition: np.ndarray, u: int, c_new: int) -> int:
        c_old = int(partition[u])
        if c_new == c_old:
            return 0
        # Estimate degree change by pair count transitions
        d = 0
        # Out neighbors changes for old and new cluster
        touched_out = set(int(partition[v]) for v in stats.out_edges[u] if int(partition[v]) != c_old)
        for s in touched_out:
            # old cluster losing (c_old -> s)
            cnt = stats.pair_counts.get((c_old, s), 0)
            if cnt == 1:
                before = len(stats.out_neighbors[c_old])
                after = before - 1
                d += self._deg_after(after) - self._deg_after(before)
        for s in set(int(partition[v]) for v in stats.out_edges[u] if int(partition[v]) != c_new):
            # new cluster gaining (c_new -> s)
            cnt = stats.pair_counts.get((c_new, s), 0)
            if cnt == 0:
                before = len(stats.out_neighbors[c_new])
                after = before + 1
                d += self._deg_after(after) - self._deg_after(before)

        # In neighbors changes for old and new cluster
        touched_in = set(int(partition[v]) for v in stats.in_edges[u] if int(partition[v]) != c_old)
        for r in touched_in:
            cnt = stats.pair_counts.get((r, c_old), 0)
            if cnt == 1:
                before = len(stats.in_neighbors[c_old])
                after = before - 1
                d += self._deg_after(after) - self._deg_after(before)
        for r in set(int(partition[v]) for v in stats.in_edges[u] if int(partition[v]) != c_new):
            cnt = stats.pair_counts.get((r, c_new), 0)
            if cnt == 0:
                before = len(stats.in_neighbors[c_new])
                after = before + 1
                d += self._deg_after(after) - self._deg_after(before)

        return d

    def _delta_balance(self, stats: PartitionStats, partition: np.ndarray, u: int, c_new: int) -> float:
        c_old = int(partition[u])
        if c_new == c_old:
            return 0.0
        # Use variance proxy: sum of squared sizes
        so = stats.cluster_sizes[c_old]
        sn = stats.cluster_sizes[c_new]
        before = so * so + sn * sn
        after = (so - 1) * (so - 1) + (sn + 1) * (sn + 1)
        return float(after - before)

    def _delta_reg_proxy(self, stats: PartitionStats, partition: np.ndarray, u: int, c_new: int) -> float:
        # Proxy with in-degree change on destination and source clusters
        c_old = int(partition[u])
        if c_new == c_old:
            return 0.0
        # Approximate by deg_in shifts
        reg_before = max(0, len(stats.in_neighbors[c_old]) - self.degree_constraint) + max(0, len(stats.in_neighbors[c_new]) - self.degree_constraint)
        # Predict after
        delta = 0
        # Leaving old: if only incoming from some r was 1 and u was the only contributor, it may drop. Hard to check without per-edge counts; approximate by 0.
        # Joining new: if some r has edges to u's neighbors, approximation as no change.
        reg_after = reg_before
        return float(reg_after - reg_before) + 0.0

    def _delta_instr_proxy(self, stats: PartitionStats, partition: np.ndarray, u: int, c_new: int) -> float:
        # Proxy: |V_j| + cross edges into/outof cluster
        c_old = int(partition[u])
        if c_new == c_old:
            return 0.0
        def cross_sum(c: int) -> int:
            # Sum of cross counts for cluster c
            s = 0
            for (p, q), cnt in stats.pair_counts.items():
                if p == c and q != c:
                    s += cnt
                if q == c and p != c:
                    s += cnt
            return s
        before = stats.cluster_sizes[c_old] + stats.cluster_sizes[c_new] + cross_sum(c_old) + cross_sum(c_new)
        # Approximate after as unchanged cross_sum; size changes are exact
        after = (stats.cluster_sizes[c_old] - 1) + (stats.cluster_sizes[c_new] + 1) + cross_sum(c_old) + cross_sum(c_new)
        return float(after - before)

    def delta_energy_for_node(self, stats: PartitionStats, partition: np.ndarray, u: int, c_new: int) -> float:
        w = self.weights
        d = 0.0
        if w.get("cut", 0) != 0:
            d += w["cut"] * float(self._delta_cut(stats, partition, u, c_new))
        if w.get("deg", 0) != 0:
            d += w["deg"] * float(self._delta_deg(stats, partition, u, c_new))
        if w.get("bal", 0) != 0:
            d += w["bal"] * float(self._delta_balance(stats, partition, u, c_new))
        if w.get("reg", 0) != 0:
            d += w["reg"] * float(self._delta_reg_proxy(stats, partition, u, c_new))
        if w.get("instr", 0) != 0:
            d += w["instr"] * float(self._delta_instr_proxy(stats, partition, u, c_new))
        # ii proxy currently disabled by default
        return d

    def adjust_logits(self, logits_node: np.ndarray, deltaE: np.ndarray, lam: float) -> np.ndarray:
        # logits' = logits - lam * deltaE
        return logits_node - lam * deltaE

    def apply_move(self, stats: PartitionStats, partition: np.ndarray, u: int, c_new: int):
        # Commit a move: update stats incrementally
        c_old = int(partition[u])
        if c_old == c_new:
            return
        # Update pair counts and neighbor sets
        for v in stats.out_edges[u]:
            cv = int(partition[v])
            if cv != c_old:
                # old losing edge
                key = (c_old, cv)
                old = stats.pair_counts.get(key, 0)
                if old == 1:
                    stats.out_neighbors[c_old].discard(cv)
                stats.pair_counts[key] = old - 1
            if cv != c_new:
                key2 = (c_new, cv)
                old2 = stats.pair_counts.get(key2, 0)
                if old2 == 0:
                    stats.out_neighbors[c_new].add(cv)
                stats.pair_counts[key2] = old2 + 1
        for v in stats.in_edges[u]:
            cv = int(partition[v])
            if cv != c_old:
                key = (cv, c_old)
                old = stats.pair_counts.get(key, 0)
                if old == 1:
                    stats.in_neighbors[c_old].discard(cv)
                stats.pair_counts[key] = old - 1
            if cv != c_new:
                key2 = (cv, c_new)
                old2 = stats.pair_counts.get(key2, 0)
                if old2 == 0:
                    stats.in_neighbors[c_new].add(cv)
                stats.pair_counts[key2] = old2 + 1

        # Update sizes
        stats.cluster_sizes[c_old] -= 1
        stats.cluster_sizes[c_new] = stats.cluster_sizes.get(c_new, 0) + 1
        # Apply partition change
        partition[u] = c_new

    def would_violate_degree(self, stats: PartitionStats, partition: np.ndarray, u: int, c_new: int) -> bool:
        """
        Predict whether moving node u to cluster c_new would make in/out neighbor degrees
        of c_new exceed the degree constraint. This is a local check that mirrors apply_move's
        pair_count transitions without mutating stats.
        """
        from_cluster = int(partition[u])
        if c_new == from_cluster:
            return False
        deg_lim = self.degree_constraint
        # Current degrees
        deg_out_new_before = len(stats.out_neighbors.get(c_new, set()))
        deg_in_new_before = len(stats.in_neighbors.get(c_new, set()))
        # Unique neighbor clusters touched by u
        touched_out = set(int(partition[v]) for v in stats.out_edges[u] if int(partition[v]) != c_new)
        touched_in = set(int(partition[v]) for v in stats.in_edges[u] if int(partition[v]) != c_new)
        # Predict increments: if pair_counts for (c_new -> s) is 0, adding one edge creates a new neighbor
        inc_out = 0
        for s in touched_out:
            if stats.pair_counts.get((c_new, s), 0) == 0:
                inc_out += 1
        inc_in = 0
        for r in touched_in:
            if stats.pair_counts.get((r, c_new), 0) == 0:
                inc_in += 1
        # Predicted degrees
        deg_out_new_after = deg_out_new_before + inc_out
        deg_in_new_after = deg_in_new_before + inc_in
        return (deg_out_new_after > deg_lim) or (deg_in_new_after > deg_lim)
