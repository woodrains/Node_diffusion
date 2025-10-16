# Diffusion 神经搜索器集成方案 v1（2025-10-16）

本文面向 Agile_HW_Development 的 DSE 流程，提供“离散扩散式搜索器（Diffusion）”替代/增强遗传算法（GA）的可落地设计：实现清单、接口原型、`nn_search` 伪代码、能量项定义，以及训练与实验计划。方案遵循现有评估链（evaluate/eda/调度/面积模型）不变，仅替换候选生成。

---

## 1. 目标与范围

- 目标：以条件离散扩散模型生成分区解（partition），在同等/较少的 EDA 调用预算下，获得不劣于 GA 的面积/功耗解，提升搜索速度与可行性（端口/寄存器约束）。
- 不改动评估主链：严格复用 `evaluate.evaluate(...) → eda.get_area_from_dc(...) → power_area_model` 的统计口径与断言约束。
- 接口对齐：提供 `nn_search(args)`，签名/返回值与 `ga.py:552 ga_search(args)` 一致，便于在 `dse.py:448` 切换。

---

## 2. 总体架构与数据流

1) 输入：多任务 DFG 列表 `Gs`、II/性能约束、分割范围（2^k）、任务掩码等（与 GA 相同）。
2) 扩散搜索：以图条件的离散扩散模型，从纯噪声/部分已知分区逐步去噪，采样 B 个候选分区；每步用“能量引导”偏置到低割边、低端口压力、低寄存器代理的解。
3) 约束修复：对每个候选，用 `individual.Individual(..., debug_partition=...)` 构造个体并调用 `optimize_degree()` 兜底端口度约束（≤8）。
4) 预筛与评估：先以快代理指标筛选 Top-M，再调用真值评估 `evaluate.evaluate(ind, task_mask)`，取最优返回。
5) 可选精修：用小预算“本地 move/swap”邻域搜索微调分区后再评估。

---

## 3. 实现清单（模块与文件）

为降低对源仓库侵入，推荐新增 `HW_1015` 风格的旁路目录（名称可按实际日期定）：

- `HW_1015/nn_search/models/gnn_mapper.py`
  - Graph Backbone（GCN/GAT/GraphTransformer）+ 时间步嵌入（t embedding）+ 条件融合（目标性能/II范围/任务级全局特征）。
  - 输出：每节点在 K 个聚类的 logits（动态/静态 K），以及（可选）任务级 K 预测头。

- `HW_1015/nn_search/sampler.py`
  - 离散扩散前向日程（掩码/均匀替换）与反向采样器。
  - 支持 classifier-free guidance、能量引导（见第6节）。

- `HW_1015/nn_search/energy.py`
  - 能量项/代理指标的计算与增量更新（割边、端口入/出度、寄存器/指令代理、均衡/容量、II代理）。
  - 提供 `adjust_logits(logits, delta_energy, lambda_)` 接口。

- `HW_1015/nn_search/searcher.py`
  - 对外导出 `nn_search(args)`（与 GA 对齐），内部组织采样→修复→（可选）精修→评估流水。
  - `predict_partition(...)`：仅生成/返回分区向量（供调试/试验）。

- `HW_1015/nn_search/local_refine.py`
  - 小预算邻域搜索（move/swap k 步），目标为面积最小；对 `individual.Individual` 操作。

- 训练与评测管线（可选落地）：
  - `HW_1015/train/gen_teacher.py`：从 `config_evaluator/graph_dataset` 采样多任务组合，用 GA 生成教师分区标签与评估统计，序列化为训练集。
  - `HW_1015/train/train_imitation.py`：模仿学习（监督）训练扩散/骨干。
  - `HW_1015/train/rl_finetune.py`：基于评估面积的 PPO/REINFORCE 微调（可选）。
  - `HW_1015/eval/compare_vs_ga.py`：统一跑 (NN/GA) 并输出面积/功耗/用时图。

- 源仓库最小改动（可选）：
  - 在 `Agile_HW_Development/dse.py:448` 处加开关：`pool.map(nn_search, ga_subtask)`；或在 `ga.py` 内新增 `nn_search` 并由 dse 切换。

---

## 4. 模块与接口原型（Python 伪签名）

```python
# searcher.py
from typing import Tuple, List, Optional, Dict
import numpy as np

ArgsType = Tuple[int, List["nx.DiGraph"], List[int], List[int], List[int], List[int], Optional[str]]

def nn_search(
    args: ArgsType,
    seed: Optional[int] = None,
    verbose: bool = True,
    loop_detection: bool = False,
    T: int = 30,
    B: int = 16,
    M: int = 4,
    cfg_scale: float = 1.5,
    energy_weights: Dict[str, float] = None,
    refine_steps: int = 0,
) -> Tuple[int, List[object], int]:
    """
    Returns (task_idx, [best_ind, area, connection], gen)
    gen 可返回 T 或 1（NN无代际），为兼容建议返回 T。
    """

def predict_partition(
    Gs: List["nx.DiGraph"],
    target_performance: List[int],
    start: List[int], end: List[int], task_mask: List[int],
    st_allocation: Optional[List[str]] = None,
    T: int = 30, B: int = 16, cfg_scale: float = 1.5,
    energy_weights: Dict[str, float] = None,
) -> List[np.ndarray]:
    """返回长度为B的候选全局partition数组列表（按 individual.task_offset 拼接）。"""

# sampler.py
class DiffusionSampler:
    def __init__(self, model, K_max: int, schedule: str = "cosine"): ...
    def sample(self, cond_graph, T: int, B: int, mask_ratio_sched, cfg_scale: float,
               energy_guidance=None) -> List[np.ndarray]: ...

# energy.py
class EnergyGuidance:
    def __init__(self, weights: Dict[str, float], degree_constraint: int = 8): ...
    def delta_energy_for_node(
        self, node: int, to_cluster: int, cur_partition: np.ndarray, stats: dict
    ) -> float: ...
    def adjust_logits(self, logits_node: np.ndarray, deltaE: np.ndarray, lam: float) -> np.ndarray: ...

# local_refine.py
def refine_individual(ind, task_mask, max_steps: int, objective: str = "area") -> object: ...
```

---

## 5. `nn_search` 伪代码（含评估与精修）

```text
function nn_search(args, seed=None, verbose=True, loop_detection=False,
                   T=30, B=16, M=4, cfg_scale=1.5,
                   energy_weights, refine_steps=0):
    # 1) 解包与准备
    (task_idx, Gs, target_perf, start, task_mask, end, logdir) = args
    set_num_threads(1); load_cache("eda_cache/temp/eda_cache.pkl")
    cond = build_conditional_features(Gs, target_perf, start, end, task_mask)

    # 2) 采样B个候选分区（扩散 + 能量引导）
    sampler = DiffusionSampler(model=GNNMapper, K_max=estimate_Kmax(Gs, start, end))
    energy = EnergyGuidance(weights=energy_weights, degree_constraint=8)
    partitions = sampler.sample(cond_graph=cond, T=T, B=B,
                                mask_ratio_sched=cosine, cfg_scale=cfg_scale,
                                energy_guidance=energy)

    # 3) 构造个体，度约束修复，代理预筛
    cands = []
    for p in partitions:
        ind = Individual(Gs, K_Min=start, K_Max=end,
                         target_perf=target_perf, debug_partition=p,
                         degree_constraint=8)
        # optimize_degree() 在 Individual 内部已调用
        score_proxy = quick_proxy_score(ind)  # 如割边、端口压力、均衡
        cands.append((score_proxy, ind))
    cands = select_top_M_by_proxy(cands, M)

    # 4) 可选本地精修
    if refine_steps > 0:
        for i in range(len(cands)):
            _, ind = cands[i]
            ind = refine_individual(ind, task_mask, max_steps=refine_steps,
                                    objective="area")
            cands[i] = (None, ind)

    # 5) 真值评估并取最优
    best = None
    for _, ind in cands:
        area = evaluate(ind, task_mask, loop_detection=loop_detection)
        if (best is None) or (area < best.area):
            best = Record(ind=ind, area=area)

    dump_cache(f"eda_cache/temp/{os.getpid()}.pkl")
    connection = 0; gen = T
    return task_idx, [best.ind, best.area, connection], gen
```

---

## 6. 能量项定义（采样时 logits 引导）

扩散每步对每个节点 i 的类别 logits 进行能量校正：

```
logits'_i(c) = logits_i(c) - λ · ΔE_i(c)
ΔE_i(c) = Σ_k w_k · ΔE_k(i, c)
```

建议能量项：

- 割边（Cut）
  - 定义：`Cut(part) = # { (u→v) ∈ E | part[u] ≠ part[v] }`（有向边计数）。
  - 增量：将节点 i 从 a→c，`ΔCut = (out_cross_to_all + in_cross_from_all)` 的变化。预先维护每簇的入/出邻接簇集合近似，O(1)～O(deg(i)) 更新。

- 端口度约束（Port-Degree）
  - TG 有向图上每簇的 `deg_in`, `deg_out`（来自不同源/目的簇的去重计数），约束≤8。
  - 近似能量：
    - `ΔDeg = max(0, deg_in(c)_new - 8) - max(0, deg_in(c)_old - 8)`
      加上 `deg_out` 对称项；或对超过阈值的单元施加线性/二次罚。

- 寄存器代理（Reg-Proxy）
  - 直观近似：对簇 j，寄存器峰值与“活跃值/路由扇入”正相关。
  - 代理：`Reg_j ≈ α·max_in_fanin(j) + β·routable_inputs(j)`，其中 `routable_inputs(j)` 由入边唯一源簇数近似。
  - 增量：将 i→c 后对目标簇 j 的 `max_in_fanin` 与 `routable_inputs` 的变化求和。

- 指令代理（Instr-Proxy）
  - 直观近似：`Instr_j ≈ γ·|V_j| + δ·cross_edges_into(j) + ζ·cross_edges_outof(j)`。
  - 增量：对 i 所属簇及其相邻的变化项累加。

- 均衡/容量（Balance/Capacity）
  - `Balance = Var({|V_j|}_j)` 或 `Σ_j max(0, |V_j| - cap_j)`（若有容量上限）。
  - 增量：对被影响的两个簇（a,c）更新 size 即可。

- II 代理（II-Proxy，可选）
  - 直观近似：每任务的 `II_i ≈ max_j topo_span_j`，其中 `topo_span_j` 近似簇内最长拓扑层跨度或节点数。
  - 增量：对受影响簇的 `topo_span` 重新近似，惩罚 `max(II_i - target_perf_i, 0)`。

权重建议（起点）：

```
{ cut: 1.0, deg: 2.0, reg: 0.5, instr: 0.3, bal: 0.2, ii: 0.5 }
```

说明：能量引导仅在采样阶段近似，不调用 EDA；最终以 `optimize_degree()` 与 `evaluate()` 真值兜底。

---

## 7. 训练数据与流程

- 数据来源：`config_evaluator/graph_dataset` 的真实结构图；采样多任务组合（每条≤3–5 个子图），构造 `(Gs, IIs, start, end, task_mask)`。
- 教师标签：对小/中型组合调用 GA 生成 `partition` 与评估统计；存 `HW_1015/data/teacher/*.pkl`，含 `task_offset` 便于还原局部标签。
- 模型训练：
  - 阶段A（模仿学习）：交叉熵/一致性损失（需解决簇标签置换，可用 Hungarian 对齐或成对一致性矩阵）；加结构先验惩罚（cut/deg/balance）。
  - 阶段B（策略微调，可选）：以面积为回报的 PPO/REINFORCE，动作为空间中的 move/swap，小预算评估（启用 `eda_cache`）。

---

## 8. 评测方案与实验计划

- 指标：
  - 主：面积（sum over PEs）；辅：功耗、调度成功率、端口/寄存器溢出率、搜索时间、EDA 调用次数。
- 对照：同一 `(Gs, IIs)` 空间，`dse.py:448` 切 `ga_search` vs `nn_search`；保留后续聚合逻辑不变。
- 预算：
  - NN：一次前向 + B×M 次评估（可选精修 ≤100 步）；
  - GA：仓库默认 `NGEN=10000, MU=500`（或按可承受预算设置）。
- 消融：
  - 无引导 vs 能量引导；是否启用 `optimize_degree()`；是否启用本地精修；两阶段（hint）增益。
- 报告：均值/分位数/最坏值对比曲线与表格；典型案例可视化（TG分区/端口度/指令峰值）。

---

## 9. 超参数建议（起点）

- 扩散步数 `T=30`；候选 `B=16`；评估保留 `M=4`；CFG `1.5–2.0`。
- 能量权重：`cut=1.0, deg=2.0, reg=0.5, instr=0.3, bal=0.2, ii=0.5`。
- GNN：隐藏维度 128，层数 4–6（GAT/GIN 任选），dropout 0.1–0.2。
- 训练：批大小按图规模自适应（总节点数限制），余弦退火学习率，标签置换对齐启用。

---

## 10. 里程碑与交付

- 里程碑1（1–2天）：
  - `nn_search` 最小可用版（扩散 + GNN骨干 + 能量引导），可稳定生成可行分区并跑通 `evaluate()`。
  - 小规模对比基线（随机+修复 vs NN）。

- 里程碑2（1–2天）：
  - 本地精修 + 更完整消融；与 GA 在代表性基准上对比面积/用时；形成初版曲线。

- 里程碑3（1天）：
  - 两阶段扩散 hint（端口/寄存器/指令预算提示）；完善报告与脚本。

---

## 11. 风险与缓解

- 可行性风险（端口/寄存器）：采样期硬掩码 + 终态 `optimize_degree()` + 小邻域修复；评估失败回退策略。
- 动态 K 难题：最大K填充 + 空簇惩罚；或 K 预测头 + 均衡正则。
- 教师成本：先小图/代表集，混合无教师（能量引导）与代理损失，分阶段扩充。
- 评估瓶颈：启用 `eda_cache`、先代理预筛后评估、控制 B×M 在小常数。

---

## 12. 环境与依赖

- 依赖：与仓库一致（`requirements.txt`）。扩展（若可装）：`torch`、`torch_geometric/torch_scatter`；若网络受限，首版用纯 PyTorch GCN。
- 系统：Graphviz 可选（不跑 DOT 可跳过）。
- 线程：与 GA 一致，设置 `OMP/MKL/NUMEXPR` 等到 1，保证评估一致性。

---

## 13. 后续扩展（Diffusion2）

- 两阶段扩散：阶段1 生成分区；阶段2 生成时序/端口/寄存器“hint”以减少调度溢出，间接优化面积。
- 组合搜索：与 GFlowNet/自回归候选组成 committee，多样性采样 + Top-M 评估。
- 可微代理：将更精细的面积/功耗代理嵌入能量引导或训练损失，进一步贴近真值评估。

---

参考接口与代码位置（供实现时查阅）：

- GA 入口与返回：`Agile_HW_Development/ga.py:552`
- DSE 调用点：`Agile_HW_Development/dse.py:448`
- 个体与修复：`Agile_HW_Development/individual.py:14, 62`
- 评估链：`Agile_HW_Development/evaluate.py:251` → `Agile_HW_Development/eda.py:1`

