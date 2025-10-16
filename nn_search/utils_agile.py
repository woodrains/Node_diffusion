import os
import sys
from typing import Any, List, Tuple


def import_agile():
    root = "/root/Agile_HW_Development"
    if root not in sys.path:
        sys.path.append(root)
    import importlib
    # Compatibility shim for deprecated numpy aliases used in Agile repo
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
    # Warm imports
    individual = importlib.import_module("individual")
    evaluate = importlib.import_module("evaluate")
    train = importlib.import_module("area_predictor.single_pe.train")
    # Patch op lut alias if needed
    try:
        power_area_model = importlib.import_module("power_area_model")
        lut = getattr(power_area_model, "op_area_lut", None)
        plut = getattr(power_area_model, "op_power_lut", None)
        if isinstance(lut, dict):
            if "absd" not in lut and "abds" in lut:
                lut["absd"] = lut["abds"]
        if isinstance(plut, dict):
            if "absd" not in plut and "abds" in plut:
                plut["absd"] = plut["abds"]
    except Exception:
        pass
    return individual, evaluate, train


def set_single_thread():
    import os
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    try:
        import torch
        torch.set_num_threads(1)
    except Exception:
        pass


def ensure_local_cache_dir(base_dir: str = "/root/HW_diff_1016_mlp/eda_cache/temp") -> str:
    os.makedirs(base_dir, exist_ok=True)
    return base_dir


def load_agile_cache(train_mod: Any, baseline: str = "/root/Agile_HW_Development/eda_cache/temp/eda_cache.pkl"):
    # Mirror GA behavior: load baseline cache if present
    if os.path.exists(baseline):
        try:
            train_mod.load_cache(baseline)
        except Exception:
            # Cache may be large or incompatible; proceed without fatal
            pass


def dump_local_cache(train_mod: Any, pid: int, base_dir: str = "/root/HW_diff_1016_mlp/eda_cache/temp"):
    ensure_local_cache_dir(base_dir)
    out = os.path.join(base_dir, f"{pid}.pkl")
    try:
        train_mod.dump_cache(out)
    except Exception:
        pass


def to_ga_args(
    task_idx: int,
    Gs: List["nx.DiGraph"],
    target_performance: List[int],
    start: List[int],
    task_mask: List[int],
    end: List[int],
    logdir: str | None,
) -> Tuple:
    return (task_idx, Gs, target_performance, start, task_mask, end, logdir)
