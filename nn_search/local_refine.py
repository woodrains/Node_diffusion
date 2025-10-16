from __future__ import annotations

from typing import List
import numpy as np

from .energy import initial_partition_stats, EnergyGuidance


def refine_partition_greedy(Gs, partition: np.ndarray, task_offsets: List[int], max_steps: int = 64) -> np.ndarray:
    """Simple greedy local search over energy proxy."""
    energy = EnergyGuidance()
    stats = initial_partition_stats(Gs, partition.copy(), task_offsets)
    N = partition.shape[0]
    improved = True
    steps = 0
    while improved and steps < max_steps:
        improved = False
        steps += 1
        order = np.random.permutation(N)
        for u in order:
            curr = int(partition[u])
            best_c = curr
            best_delta = 0.0
            for c in stats.task_cluster_sets[stats.node_task[u]]:
                if c == curr:
                    continue
                d = energy.delta_energy_for_node(stats, partition, int(u), int(c))
                if d < best_delta:
                    best_delta = d
                    best_c = c
            if best_c != curr:
                energy.apply_move(stats, partition, int(u), int(best_c))
                improved = True
    return partition

