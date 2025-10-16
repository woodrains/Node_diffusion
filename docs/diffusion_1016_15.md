项目名称：基于掩码扩散 + 注意力图骨干的神经搜索器（Node Diffusion, Block-Parallel, Energy-Guided）

一、项目目标与基本原则
- 目标：以“掩码式离散扩散 + 分类器自由引导（CFG）+ 能量引导”的神经候选生成器，替代或增强 /root/Agile_HW_Development 项目中的遗传算法（GA）候选生成能力，在相同或更少的 EDA 调用预算下，获得更优的面积指标（真实 evaluate）。
- 原则与约束：
  - 不允许修改 /root/Agile_HW_Development 源代码；如需复用/调整逻辑，复制到本项目路径下再改。
  - 全部评估与数据均基于真实 Agile evaluate/EDA/面积模型，不造假、不使用简化仿真。
  - 训练/评测使用真实图集（Agile 内置 graph_dataset）；教师数据由 GA 生成。
  - 采样“时间步内同时生成”：对被掩码节点在同一步中并行决策并统一提交，避免顺序依赖。
  - 统一路径前缀为 `HW_diff_1016_mlp`，避免硬编码和导入路径遗漏。


二、目录结构与关键文件
- 模型与采样
  - `HW_diff_1016_mlp/nn_search/models/gnn_mapper.py:22`：`GraphTransformerLayer` 轻量图注意力层（邻域注意力，{u}∪N_in(u)∪N_out(u)），支持无边时退化为全连接自注意；`GNNMapper` 为整体骨干（输入 NodeMLP + 多层 GraphTransformer + 簇嵌入点积头），并在 `build_node_features` 中构造静态节点特征（入/出度、任务id、op one-hot、条件向量、Laplacian 位置编码）。
  - `HW_diff_1016_mlp/nn_search/sampler.py:17`：`DiffusionSampler` 扩散采样器（块并行 masked 去噪 + CFG + 能量引导 + 硬约束掩码），步内“先决策后统一提交”。
  - `HW_diff_1016_mlp/nn_search/energy.py:1`：能量项与增量统计，包含割边、端口度、均衡、指令代理等项；提供 `delta_energy_for_node`、`apply_move`、`would_violate_degree`（端口度硬约束预测）。
  - `HW_diff_1016_mlp/nn_search/cond.py:1`：固定长度条件向量构造（跨任务池化，维度稳定，便于 CFG）。
  - `HW_diff_1016_mlp/nn_search/local_refine.py:1`：能量贪心本地精修，作为采样后的可选小预算 refine。
  - `HW_diff_1016_mlp/nn_search/searcher.py:69`：`nn_search` 外部接口，组装“扩散采样 → 预筛与可选精修 → 真实 evaluate 选优”。
- 训练与数据
  - `HW_diff_1016_mlp/train/gen_teacher.py:1`：基于 Agile 的 GA 生成教师数据（真实 evaluate），保存为 pickle 数据集。
  - `HW_diff_1016_mlp/train/train_imitation.py:1`：监督模仿训练（全节点 CE，带条件向量 drop 以支持 CFG）。
  - `HW_diff_1016_mlp/train/train_diffusion.py:1`：掩码扩散训练（随机 t、替换/掩码噪声、masked CE，仅对被掩码节点做损失）。
- 评测与对比
  - `HW_diff_1016_mlp/eval/run_nn_search.py:1`：在真实图集上运行 NN 搜索，打印面积与用时。
  - `HW_diff_1016_mlp/eval/compare_vs_ga.py:1`：同一图集上对比 NN 与 GA 的面积与用时。
- 其他
  - `HW_diff_1016_mlp/docs/README_CN.md:1`：中文使用说明（概览版）。
  - `HW_diff_1016_mlp/.gitignore:1`：排除 checkpoints、eda_cache、数据等大文件不入库。


三、模型架构与特征设计
- 骨干网络（GNNMapper）
  - 输入端：`NodeMLP`（线性-激活-丢弃）对节点静态 + 动态特征进行升维表征，`HW_diff_1016_mlp/nn_search/models/gnn_mapper.py:9`。
  - 图注意力：`GraphTransformerLayer` 多头邻域注意，聚合自节点及其入/出邻居，`HW_diff_1016_mlp/nn_search/models/gnn_mapper.py:22`。边集缺失时退化为全连接注意（小图推荐）。
  - 输出头：线性投影 `q` 与 K 个簇嵌入 `E[0..K-1]` 点积得到 per-node, per-cluster logits，`HW_diff_1016_mlp/nn_search/models/gnn_mapper.py:104`。
  - 变量 K：不同任务/节点本地可行簇数不同，前向以最大 K_max 计算后再按各节点截取对应长度。
- 静态节点特征（build_node_features）
  - 基本属性：入度、出度、归一化任务 id。
  - 操作 one-hot：从 `global_ops` 统一抽取，维度稳定。
  - 条件向量：使用固定长度（跨任务池化的 II/K 范围等统计），避免任务数变化导致维度漂移，`HW_diff_1016_mlp/nn_search/cond.py:1`。
  - 结构位置编码：图 Laplacian 特征（跳过第一个特征向量），不足则 0 补齐，`HW_diff_1016_mlp/nn_search/models/gnn_mapper.py:149`。
- 动态节点特征（时间步相关）
  - 三元组 `[本地簇索引比例, t/T, mask_flag]`，见 `HW_diff_1016_mlp/nn_search/sampler.py:170` 与 `HW_diff_1016_mlp/train/train_diffusion.py:55`。其中 `mask_flag` 在被掩码节点上置 1。


四、扩散采样（同时生成/块并行）
- 步内并行决策：每步先随机选取按比例的被掩码节点 idxs，统一前向计算条件/无条件 logits（用于 CFG），叠加能量引导与硬约束掩码，然后对所有 idxs 同步采样类别；最后一次性提交到分区与统计（避免顺序依赖）。参见 `HW_diff_1016_mlp/nn_search/sampler.py:73`。
- 掩码日程：线性调度 `α_t`（高→低），训练与采样一致（linear schedule），`HW_diff_1016_mlp/nn_search/sampler.py:13`、`HW_diff_1016_mlp/train/train_diffusion.py:34`。
- Classifier-Free Guidance（CFG）：
  - 训练端：以概率 p≈0.1 将条件向量置零，形成条件/无条件分支的混合训练。
  - 推理端：合成 `logits = logits_c + s·(logits_c - logits_u)`，`s=cfg_scale`，见 `HW_diff_1016_mlp/nn_search/sampler.py:116`。
- 能量引导与硬约束：
  - 能量校正：`logits' = logits - λ·ΔE`，ΔE 包含割边、端口度、均衡、指令代理等项，`HW_diff_1016_mlp/nn_search/energy.py:108`。
  - 端口度硬掩码：若预测 move 将使目标簇的入/出邻接度超过阈值（默认 ≤8），则对应类别直接置为无效，见 `HW_diff_1016_mlp/nn_search/energy.py:286` 与 `HW_diff_1016_mlp/nn_search/sampler.py:124`。
- 结果返回：每个 batch 生成一个完整的全局 partition（按 `Individual.task_offset` 拼接），总共 B 份，外部再做预筛与真值评估。


五、能量函数与增量统计（energy.py）
- 增量统计（`initial_partition_stats`）：
  - 全局边表、节点→任务映射、各簇入/出邻接簇集合、簇间 pair edge 计数、簇大小、任务内簇 id 列表，`HW_diff_1016_mlp/nn_search/energy.py:27`。
- 能量项（`EnergyGuidance`）：
  - `ΔCut` 切割边变化（出入边各自变化求和）。
  - `ΔDeg` 端口度惩罚（对超过阈值的超额度进行惩罚差分，近似增量）。
  - `ΔBalance` 簇大小方差代理的差分（两簇 size^2 和的变化）。
  - `ΔReg/ΔInstr` 代理项（粗近似，采样偏置用，最终以真实 evaluate 兜底）。
  - `adjust_logits` 能量-引导 logits 调整；`apply_move` 以 O(deg(u)) 更新 pair_counts、邻接簇集与簇大小。
- 硬约束预测（`would_violate_degree`）：不修改状态，基于当前统计预测该 move 是否导致目标簇入/出邻接度超限，`HW_diff_1016_mlp/nn_search/energy.py:286`。


六、训练流程
- 教师数据（真值来自 GA）
  - 生成：`python -m HW_diff_1016_mlp.train.gen_teacher --out HW_diff_1016_mlp/data/teacher.pkl --num 8 --max-nodes 20`，每条样本为 `((Gs, IIs, start, task_mask, end), ret)`，其中 `ret` 为 GA 的 `(task_idx, [best_ind, area, connection], gen)`。
  - 说明：完全使用 Agile 的 GA 与 evaluate，不修改其代码，不造假；可通过 `--max-nodes` 控制单图规模，分批生成并合并。
- 模仿训练（imitation）
  - 输入：静态特征（含固定长度条件向量）拼接任务内动态本地簇索引比例等，标签为任务内本地簇 id（0..K_t-1）。
  - 目标：全节点 CE；训练时以小概率丢弃条件向量（uncond）以配合 CFG，`HW_diff_1016_mlp/train/train_imitation.py:70`。
  - 保存：`/root/HW_diff_1016_mlp/checkpoints/gnn_mapper.pt`。
- 扩散去噪训练（diffusion）
  - 噪声：随机时间步 t，按照 mask ratio 对节点集合做“掩码/随机替换”，仅对被掩码节点计算 CE 损失，保证训练/采样日程一致，`HW_diff_1016_mlp/train/train_diffusion.py:64`、`:101`。
  - 保存：`/root/HW_diff_1016_mlp/checkpoints/gnn_mapper_diff.pt`。
- 设备与环境：两类训练脚本均强制要求 CUDA，默认 GPU 参数 `--gpu`；如需固定物理 GPU3，可 `export CUDA_VISIBLE_DEVICES=3` 并传 `--gpu 0`。


七、搜索与评估流水（与 GA 对齐）
- 外部接口：`nn_search(args, T, B, M, cfg_scale, ...)` 返回 `(task_idx, [best_ind, area, connection], gen)`，其中 `gen` 建议返回 T 以保持与 GA 的代际语义兼容，`HW_diff_1016_mlp/nn_search/searcher.py:69`。
- 过程：
  1) `predict_partition` 以扩散采样得到 B 份候选 partitions（含硬约束与能量引导），`HW_diff_1016_mlp/nn_search/searcher.py:26`。
  2) 代理预筛：按簇大小方差的简单代理选 Top-M（可替换为学习型代理 E_hat）。
  3) 可选本地精修：基于能量的贪心小步 refine，`HW_diff_1016_mlp/nn_search/local_refine.py:1`。
  4) 真实评估：调用 Agile evaluate，选择面积最优者作为返回。
- 脚本：
  - 快速单例：`python -m HW_diff_1016_mlp.eval.run_nn_search --sample 1 --T 40 --B 16 --M 8 --gpu 0`。
  - GA 对比：`python -m HW_diff_1016_mlp.eval.compare_vs_ga --num 3 --T 40 --B 64 --M 16 --gpu 0 --max-nodes 40`。


八、环境、GPU 与复现
- Conda 环境：建议 `llmulator`（Python 3.10+），与 Agile 依赖基本一致；本项目额外需要 `torch`、`deap`、`pydot`（`pygraphviz` 可选）。
- GPU 使用（GPU3）：
  - 方案 A：不设置环境变量，命令行传 `--gpu 3`（物理 GPU3）即可；采样与训练内部会 `torch.cuda.set_device(args.gpu)`。
  - 方案 B：`export CUDA_VISIBLE_DEVICES=3` 后，命令行传 `--gpu 0`；此时逻辑 0 即物理 GPU3。
  - 监控：`watch -n 0.5 nvidia-smi`；若步内计算很短，nvidia-smi 采样可能未命中峰值，可适当加大 `T/B` 或缩短监控间隔。
- 路径与缓存：
  - 模型：`/root/HW_diff_1016_mlp/checkpoints/`。
  - 数据：`/root/HW_diff_1016_mlp/data/teacher_*.pkl`。
  - EDA 缓存：`/root/HW_diff_1016_mlp/eda_cache/temp/`（避免写入 Agile 仓库内），`HW_diff_1016_mlp/nn_search/utils_agile.py:36`。
- 复现与随机性：
  - `nn_search` 支持传入 `seed`（当前仅设定 numpy 随机种子），未来可补充 `torch.manual_seed` 与 cudnn 选项以增强一致性。


九、典型运行命令（GPU3）
- 教师数据（分批生成并合并）：
  - `CUDA_VISIBLE_DEVICES=3 python -m HW_diff_1016_mlp.train.gen_teacher --out HW_diff_1016_mlp/data/teacher_part1.pkl --num 8 --max-nodes 20`
  - `CUDA_VISIBLE_DEVICES=3 python -m HW_diff_1016_mlp.train.gen_teacher --out HW_diff_1016_mlp/data/teacher_part2.pkl --num 8 --max-nodes 32`
- 监督模仿训练：
  - `CUDA_VISIBLE_DEVICES=3 python -m HW_diff_1016_mlp.train.train_imitation --data HW_diff_1016_mlp/data/teacher_small.pkl --epochs 30 --gpu 0`
- 扩散训练：
  - `CUDA_VISIBLE_DEVICES=3 python -m HW_diff_1016_mlp.train.train_diffusion --data HW_diff_1016_mlp/data/teacher_small.pkl --epochs 40 --T 40 --gpu 0`
- NN 搜索与 GA 对比：
  - `CUDA_VISIBLE_DEVICES=3 python -m HW_diff_1016_mlp.eval.compare_vs_ga --num 3 --T 40 --B 64 --M 16 --gpu 0 --max-nodes 40`


十、当前状态与效果（摘要）
- 已实现：
  - 块并行（同一步统一提交）掩码扩散采样；条件/无条件 CFG 合成；端口度硬约束掩码；能量引导（割边/端口度/均衡/代理）。
  - 轻量 GraphTransformer 骨干 + Laplacian 位置编码；固定长度条件向量（跨任务池化）。
  - 端到端在真实 Agile evaluate 上训练/评测（小图集），NN 搜索速度快于 GA；面积仍取决于教师规模与采样/能量参数。
- 待提升：
  - 需要更大教师数据与更长训练轮数（保持真实 evaluate）；
  - 采样器的“置信度调度 + 冲突检测/回退”以进一步降低并发 move 的约束冲突；
  - 学习型面积代理 `E_hat` 用于 Top-M 预筛；可选 II 代理能量项；
  - 图注意力实现的向量化/邻接张量化，降低 Python 循环开销；
  - 强化随机种子与 deterministic 配置，提升复现性。


十一、与 GA 的比较与整合
- 接口与返回值对齐：`nn_search` 与 GA 的 `ga_search` 使用相同的入/出参协议，便于在上层流程一键切换。
- 预算对比：
  - NN：约 `T × B` 次模型前向 + `M` 次真实 evaluate（可选 refine 小预算）。
  - GA：典型 `NGEN × MU` 量级的候选评估，真实 evaluate 调用更重。
- 目标：在相同/更少 evaluate 次数下，NN 的平均/分位面积优于 GA；首先在小/中规模图上体现优势，再扩展到更大图。


十二、后续工作（实现清单）
- 采样器改进：
  - 置信度排序（如 top-1 概率或 softmax gap）+ 分阶段提交，先提交高置信节点，降低并发冲突风险（`HW_diff_1016_mlp/nn_search/sampler.py`）。
  - “同簇拥挤”冲突检测：对同一步目标相同且导致端口度/容量冲突的 move，在提交前做一致性校验，必要时丢弃或重采样该子集。
- 预筛代理：
  - 新增 `HW_diff_1016_mlp/nn_search/proxy_area.py`（学习型面积代理），在 `searcher.py` 中替换简单方差代理，提升 Top-M 命中率。
- 能量项扩展：
  - 可选 II 代理项，加入 `EnergyGuidance.weights["ii"]`；强化端口/寄存器代理的校准。
- 性能工程：
  - 向量化邻域注意力（避免 Python for 循环），或基于预构建稀疏邻接张量做批量 attention。
- 复现性与参数暴露：
  - 在 eval 脚本中完整暴露 CFG/能量权重/掩码日程；在 `nn_search` 中设置 `torch.manual_seed` 等。
- 文档与分支：
  - 在 `README_CN.md` 补充 GraphTransformer + LapPE 及 GPU 强制执行说明；推送到远程分支并附详细中文说明。


十三、约定与注意事项
- 不得修改 `/root/Agile_HW_Development` 源码；如需调整，复制到本项目命名空间下再改。
- 所有训练与评测必须使用真实图与真实 evaluate；严禁简化/伪造数据与指标。
- 代码组织需按模块拆分（模型/采样/能量/训练/评测/工具/文档），避免堆积在单一文件夹；路径命名统一 `HW_diff_1016_mlp` 前缀以避免导入错误。
- GPU3 使用需明确（见“八、环境、GPU 与复现”）；禁止主动降级为 CPU。


附：文件快速索引（部分）
- 模型与特征：
  - `HW_diff_1016_mlp/nn_search/models/gnn_mapper.py:9`（NodeMLP）、`:22`（GraphTransformerLayer）、`:104`（GNNMapper.forward）、`:119`（build_node_features）。
- 采样器：
  - `HW_diff_1016_mlp/nn_search/sampler.py:17`（DiffusionSampler）、`:73`（_sample_step_block）、`:147`（sample）。
- 能量与统计：
  - `HW_diff_1016_mlp/nn_search/energy.py:27`（initial_partition_stats）、`:108`（delta_energy_for_node）、`:286`（would_violate_degree）。
- 条件与精修：
  - `HW_diff_1016_mlp/nn_search/cond.py:1`（build_fixed_cond_vector）、`HW_diff_1016_mlp/nn_search/local_refine.py:1`（refine_partition_greedy）。
- 搜索与评测：
  - `HW_diff_1016_mlp/nn_search/searcher.py:69`（nn_search）、`HW_diff_1016_mlp/eval/run_nn_search.py:1`、`HW_diff_1016_mlp/eval/compare_vs_ga.py:1`。

