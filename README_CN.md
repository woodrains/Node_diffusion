项目名称：基于严格掩码扩散的神经搜索器（Node Diffusion, Block-Parallel, Energy-Guided）

一、项目简介
- 目的：用“掩码式离散扩散 + 分类器自由引导（CFG）+ 能量引导”的神经候选生成器，替代/增强 /root/Agile_HW_Development 中的 GA 候选生成，力争在相同/更少的 EDA 调用数下获得更小面积。
- 原则：
  - 不修改 Agile 源码；所有评估均调用 Agile 的真实 evaluate/EDA/面积模型；不造假、不简化。
  - 训练/评估使用真实图集（Agile 内置 graph_dataset），教师由 GA 生成。
  - 同时生成：时间步内对被掩码节点“同步决策、统一提交”，避免逐节点顺序依赖。

二、核心改进（相对初版）
- 同步块并行去噪：一步内先决定所有掩码节点的类别，再统一提交（MaskGIT 式）；参见 nn_search/sampler.py。
- 严格掩码扩散：动态特征加入 mask 标志；训练与采样日程对齐；掩码/替换噪声训练（train/train_diffusion.py）。
- 分类器自由引导（CFG）：条件/无条件两条支路，推理用 logits_c + s·(logits_c - logits_u) 合成（sampler.py）。
- 图感知骨干：由 NodeMLP 升级为轻量消息传递骨干（in/out 聚合）+ 簇嵌入头（models/gnn_mapper.py）。
- 硬约束掩码：对会导致端口度>8 的候选直接 hard mask；同时保留 ΔE 软偏置（energy.py）。
- 条件向量：将每任务 II / K范围 等全局条件拼接到静态节点特征，支持 CFG 训练与推理（searcher.py / models/gnn_mapper.py）。

三、目录结构（关键文件）
- nn_search/
  - models/gnn_mapper.py：图感知编码器 + 簇嵌入头，支持传入 in/out 边；构造静态特征（含条件向量）。
  - sampler.py：扩散采样器（块并行 + CFG + 硬约束 mask + 能量引导）。
  - energy.py：割边/端口度/均衡/代理能量项与增量统计；would_violate_degree 硬掩码检查。
  - searcher.py：对外接口 nn_search/predict_partition；组装采样→（可选）精修→评估流水。
  - local_refine.py：小预算能量贪心本地精修（可选）。
  - utils_agile.py：Agile 导入与兼容（np 别名、LUT 修补、EDA cache 落盘）。
- train/
  - gen_teacher.py：用 GA 生成教师数据（真实 evaluate）。
  - train_imitation.py：监督模仿（带条件向量的 CE，启用 CFG 的条件 drop）。
  - train_diffusion.py：掩码扩散去噪训练（随机 t、mask CE、条件 drop）。
- eval/
  - run_nn_search.py：快速跑单例 NN 搜索（真实 evaluate）。
  - compare_vs_ga.py：在同一图集上对比 NN 与 GA（真实 evaluate）。

四、环境与运行（必须）
- Conda 环境：llmulator（Python 3.10+）。
- GPU：GPU3（导出 CUDA_VISIBLE_DEVICES=2）；CPU 也可运行但较慢。
- 依赖：与 Agile 基本一致；额外需 torch、deap、pydot（pygraphviz 可选）。

快速开始
1) 激活环境与 GPU
   - conda activate llmulator
   - export CUDA_VISIBLE_DEVICES=2; export OMP_NUM_THREADS=1
2) 先准备（可选）教师小样本并做一次快速训练
   - python -m HW_diff_1016_mlp.train.gen_teacher --out HW_diff_1016_mlp/data/teacher_small.pkl --num 4 --max-nodes 16
   - python -m HW_diff_1016_mlp.train.train_imitation --data HW_diff_1016_mlp/data/teacher_small.pkl --epochs 3
   - python -m HW_diff_1016_mlp.train.train_diffusion --data HW_diff_1016_mlp/data/teacher_small.pkl --epochs 3 --T 10
3) 跑 NN 搜索（真实 evaluate）
   - python -m HW_diff_1016_mlp.eval.run_nn_search --sample 1 --T 30 --B 16 --M 4
4) 小规模对比 GA
   - python -m HW_diff_1016_mlp.eval.compare_vs_ga --num 3 --T 30 --B 16 --M 4 --max-nodes 20

五、算法细节（摘要）
- 扩散与噪声：按 α_t 对节点集合加掩码（可混合替换），训练以 masked CE 拟合 x0；采样与训练日程一致。
- CFG：训练时随机丢条件支路（p≈0.1）；推理以 s∈[1.0,2.0] 合成无/有条件 logits。
- 能量项：ΔE = Σ w_k·ΔE_k，含割边/端口度/均衡/代理等；logits' = logits - λ·ΔE；对会触发端口度超限的类硬掩码。
- 同步提交：步内先算所有被掩码节点的选择，再统一 apply_move 更新增量统计，避免顺序依赖。
- 精修：能量贪心 move/swap 小步收敛；最终一律以 evaluate 真值为准。

六、与 GA 的对比策略
- 预算：NN 仅需 1×前向/步 × T × B + M 次真实评估（可选精修小预算）；GA 通常 NGEN×MU 更慢。
- 兼容：返回值、接口与 GA 对齐，便于在上层一键切换。
- 目标：在相同/更少 EDA 调用下，平均/分位面积优于 GA，尤其在小中图规模更有优势。

七、注意事项
- 严禁修改 /root/Agile_HW_Development 源码；本项目仅导入其模块。
- 数据与缓存写入 HW_diff_1016_mlp/ 路径下；避免写入 Agile 仓库内。
- 若需要更大规模教师集，请分批运行 GA（--max-nodes 控制图规模），避免时间过长。

八、分支与提交说明（推送到 Node_diffusion）
- 建议分支名：strict-diffusion-block-parallel-gnn
- 提交说明：
  - 引入同步掩码扩散 + CFG + 硬约束掩码 + 图感知骨干；
  - 修正包名/路径为 HW_diff_1016_mlp；
  - 提供训练/评测脚本与中文文档；
  - 所有评估走 Agile 真实链路，未改其源码。

九、后续路线（可选）
- 将骨干升级为轻量 GraphTransformer（注意力 + 结构位置编码）。
- 增加学习型面积代理 E_hat，用于 Top-M 预筛。
- Consistency Distillation 降低 T 步数，保持解质量。

