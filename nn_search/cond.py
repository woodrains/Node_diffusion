from __future__ import annotations

from typing import List
import numpy as np


def build_fixed_cond_vector(Gs, IIs: List[int], start: List[int], end: List[int], task_mask: List[int] | None = None) -> np.ndarray:
    """
    Build a fixed-length conditioning vector summarizing a (possibly multi-task) case.
    Stats are pooled across tasks to avoid dimension changes with varying task count.
    Returns a float32 numpy array of length 12.
    """
    if task_mask is None:
        task_mask = list(range(len(Gs)))
    sizes = [max(1, Gs[i].number_of_nodes()) for i in task_mask]
    IIsn = [float(IIs[i]) / float(sizes[idx]) for idx, i in enumerate(task_mask)]
    starts = [float(start[i]) / 16.0 for i in task_mask]
    ends = [float(end[i]) / 16.0 for i in task_mask]

    def _moments(xs: List[float]):
        if len(xs) == 0:
            return 0.0, 0.0, 0.0
        m = float(np.mean(xs))
        v = float(np.var(xs))
        mx = float(np.max(xs))
        return m, v, mx

    m_ii, v_ii, mx_ii = _moments(IIsn)
    m_s, v_s, mx_s = _moments(starts)
    m_e, v_e, mx_e = _moments(ends)
    num_tasks = float(len(task_mask)) / 8.0
    total_nodes = float(sum(Gs[i].number_of_nodes() for i in task_mask)) / 1024.0
    # Compose fixed-length vector
    feats = [
        num_tasks, total_nodes,
        m_ii, v_ii, mx_ii,
        m_s, v_s, mx_s,
        m_e, v_e, mx_e,
        1.0,  # bias
    ]
    return np.array(feats, dtype=np.float32)

