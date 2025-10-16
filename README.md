HW Diffusion NN Search (1016)

Overview
- Implements a diffusion-style neural searcher to generate partition candidates for Agile_HW_Development’s DSE flow without modifying its source.
- Evaluates all candidates via Agile’s real EDA/scheduler/area model to ensure faithful metrics.
- Provides training data generation (via GA), imitation training (optional), and comparison scripts.

Environment
- Conda env: `llmulator` (Python 3.9+ recommended).
- GPU: set `CUDA_VISIBLE_DEVICES=2` to use GPU3 (0-indexed).
- Dependencies: same as Agile project; plus PyTorch if available. If network-restricted, use CPU fallback. No torch_geometric is required.

Project Layout
- `nn_search/`: diffusion sampler, energy guidance, GNN mapper, integration searcher.
- `train/`: teacher data generation (via GA) and imitation training.
- `eval/`: runners to test NN search and compare with GA.
- `eda_cache/`: local cache mirror to avoid writing into Agile repo.

Quick Start
1) Activate env and GPU
   - `conda activate llmulator`
   - `export CUDA_VISIBLE_DEVICES=2; export OMP_NUM_THREADS=1`
2) Run NN search on a small sample (uses Agile evaluate):
   - `python -m HW_diff_1016_mlp.eval.run_nn_search --sample 1`
3) Compare GA vs NN on a small set:
   - `python -m HW_diff_1016_mlp.eval.compare_vs_ga --num 3`

Data & Training (optional)
- Generate teacher data using Agile GA:
  - `python -m HW_diff_1016_mlp.train.gen_teacher --out HW_diff_1016_mlp/data/teacher.pkl`
- Train GNN mapper by imitation:
  - `python -m HW_diff_1016_mlp.train.train_imitation --data HW_diff_1016_mlp/data/teacher.pkl`

Notes
- We do not modify `/root/Agile_HW_Development`. All integrations import its modules.
- All data and caches are stored under `HW_diff_1016_mlp/`.

Chinese Docs
- See `HW_diff_1016_mlp/README_CN.md` for a full Chinese guide covering design, usage, environment, evaluation, and branch push instructions.
