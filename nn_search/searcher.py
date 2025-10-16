from __future__ import annotations

import os
import copy
from typing import Dict, List, Optional, Tuple
import numpy as np

from .sampler import DiffusionSampler, linear_mask_schedule
from .energy import EnergyGuidance
from .local_refine import refine_partition_greedy
from .utils_agile import import_agile, set_single_thread, load_agile_cache, dump_local_cache
from .cond import build_fixed_cond_vector


ArgsType = Tuple[int, List["nx.DiGraph"], List[int], List[int], List[int], List[int], Optional[str]]


def _build_base_individual(Gs, start, end, target_performance, debug_partition=None, degree_constraint=8, st_allocation=None):
    individual_mod, evaluate_mod, train_mod = import_agile()
    ind = individual_mod.Individual(Gs, K_Min=start, K_Max=end, target_perf=target_performance,
                                    debug_partition=debug_partition, degree_constraint=degree_constraint,
                                    st_allocation=st_allocation)
    return ind


def predict_partition(
    Gs: List["nx.DiGraph"],
    target_performance: List[int],
    start: List[int],
    end: List[int],
    task_mask: List[int],
    st_allocation: Optional[List[str]] = None,
    T: int = 30,
    B: int = 16,
    cfg_scale: float = 1.5,
    energy_weights: Dict[str, float] | None = None,
    device_idx: Optional[int] = 3,
) -> List[np.ndarray]:
    base_ind = _build_base_individual(Gs, start, end, target_performance, st_allocation=st_allocation)
    # Partition and task offsets
    partition = base_ind.partition.copy()
    task_offsets = base_ind.task_offset.copy().tolist()
    cond_vec = _make_cond_vector(Gs, target_performance, start, end, task_mask)
    sampler = DiffusionSampler(Gs, partition, task_offsets, cond_vec=cond_vec, device_idx=device_idx)
    energy = EnergyGuidance(weights=energy_weights)
    parts = sampler.sample(T=T, B=B, mask_sched=linear_mask_schedule(T), cfg_scale=cfg_scale, energy_guidance=energy)
    return parts


def _evaluate_individual(ind, task_mask, loop_detection=False):
    import os
    individual_mod, evaluate_mod, train_mod = import_agile()
    cwd = os.getcwd()
    try:
        os.chdir("/root/Agile_HW_Development")
        area_tuple = evaluate_mod.evaluate(ind, task_mask, loop_detection=loop_detection)
    finally:
        os.chdir(cwd)
    # evaluate returns (area,) tuple
    area = area_tuple[0] if isinstance(area_tuple, tuple) else area_tuple
    return float(area)


def _wrap_return(task_idx: int, ind, area: float, gen: int):
    connection = 0
    return task_idx, [ind, area, connection], gen


def nn_search(
    args: ArgsType,
    seed: Optional[int] = None,
    verbose: bool = True,
    loop_detection: bool = False,
    T: int = 30,
    B: int = 16,
    M: int = 4,
    cfg_scale: float = 1.5,
    energy_weights: Dict[str, float] | None = None,
    refine_steps: int = 32,
    device_idx: Optional[int] = 3,
) -> Tuple[int, List[object], int]:
    # 1) Unpack and environment setup
    task_idx, Gs, target_performance, start, task_mask, end, logdir = args
    if seed is not None:
        np.random.seed(seed)
    set_single_thread()
    _, _, train_mod = import_agile()
    load_agile_cache(train_mod)

    # 2) Generate candidate partitions by diffusion sampling
    parts = predict_partition(
        Gs=Gs, target_performance=target_performance, start=start, end=end, task_mask=task_mask,
        T=T, B=B, cfg_scale=cfg_scale, energy_weights=energy_weights, device_idx=device_idx,
    )

    # 3) Build Individuals, optional local refine by proxy, and quick pre-screen by proxy size (cluster variance)
    cands: List[Tuple[float, object]] = []
    for p in parts:
        ind = _build_base_individual(Gs, start, end, target_performance, debug_partition=p)
        if refine_steps and refine_steps > 0:
            # Proxy-only refinement (energy); Individual.optimize_degree() already applied in constructor
            refined = refine_partition_greedy(Gs, ind.partition.copy(), ind.task_offset.tolist(), max_steps=refine_steps)
            ind = _build_base_individual(Gs, start, end, target_performance, debug_partition=refined)
        # simple proxy: variance of cluster sizes
        uniq, counts = np.unique(ind.partition, return_counts=True)
        proxy = float(np.var(counts))
        cands.append((proxy, ind))

    cands.sort(key=lambda x: x[0])
    cands = cands[: max(1, min(M, len(cands)))]

    # 4) Truth evaluation
    best = None
    for _, ind in cands:
        area = _evaluate_individual(ind, task_mask, loop_detection=loop_detection)
        if verbose:
            print(f"[nn_search] Candidate area={area:.4f} (proxy sorted)")
        if best is None or area < best[0]:
            best = (area, ind)

    # 5) Dump cache locally and return
    dump_local_cache(train_mod, os.getpid())
    area, best_ind = best if best is not None else (float("inf"), cands[0][1])
    gen = T
    return _wrap_return(task_idx, best_ind, area, gen)


def _make_cond_vector(Gs, target_performance, start, end, task_mask) -> "np.ndarray":
    # Fixed-length pooled condition vector to avoid shape changes across samples
    return build_fixed_cond_vector(Gs, target_performance, start, end, task_mask)
