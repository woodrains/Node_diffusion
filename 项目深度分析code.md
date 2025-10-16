项目综述

  - 目标与场景：面向可重构阵列（CGRA/DSA）类专用加速器的“应用→架构”自动化设计空间探索（DSE）与评估，支持将应用的数据流图（DFG/TG）在面积/功耗/性能约束下映射到PE
    资源，并导出硬件架构与配置。
  - 输入/输出：
      - 输入：应用 DFG/TG，性能/面积等约束，算法/端口/互联限制。
      - 输出：任务到PE的分区/映射、估计的面积/功耗/利用率，及可被下游工具消费的架构描述与配置。
  - 推荐先读：docs/项目说明.md:1、docs/设计文档.md:1，内含高层目标、流程与术语。

  目录与关键文件

  - DSE与评估核心
      - ga.py:552 遗传算法搜索（DEAP），封装个体初始化、选择/交叉/变异与进化循环。
      - individual.py:10 个体定义与图拼接、分区（partition）表征、连通图构造。
      - task.py:12 单任务划分（Kernighan–Lin二分递归+offset），生成每任务的TG。
      - evaluate.py:247 汇总评估（面积/功耗/II/核数），集成 EDA 调度估计。
      - eda.py:21 基于调度器的面积/功耗/寄存器/指令条数估计（按PE聚合）。
      - power_area_model.py:1 面积/功耗查表与聚合模型（算子+寄存器+指令存储）。
      - area_predictor/single_pe/train.py:1 单PE面积回归器（当前预测接口落回到 power_area_model.get_area）。
  - 指令调度与导出
      - instruction_scheduler.py:46 指令调度器（依赖分析→端口分配→延迟寄存器分配→跨PE路由→指令生成→可选二进制编码）。
      - Scheduling_Rules.md:1 调度与编码规则（端口/FIFO/去重/断言/HEX注释规范）。
      - hw_gen.py:76 硬件架构生成器（由GA或ST结果生成PE配置、互连、控制路径；保留8端口键并标注unused）。
  - 应用级DSE与导出
      - dse.py:293 应用级时空分配求解：在目标时延下枚举合法II组合，估计面积/功耗并筛选；批量调用GA求解组合内最优映射。
      - ExportToDSAGEN.py:1 / ExportToMorpher.py:1 应用转下游工具的DFG/DFX格式。
      - export_hw_main.py:1 一体化探索与架构/配置导出（含与RTL-Generator集成的脚手架）。
  - 工具与测试
      - utils.py:1 DFG加载/清洗（dot/pkl→nx.DiGraph，节点正则归一化）。
      - test_cross_pe_scheduler.py:1、test_three_pe_scheduler.py:1 调度器跨PE/多PE用例与二进制/HEX导出示例。
  - 其他
      - requirements.txt:1 依赖列表（networkx、deap、pydot、numpy、scipy 等）。
      - web/ 简易前后端（可视化/服务端编排），后端依赖调度与导出。

  核心数据结构

  - 个体（Individual）
      - 字段：partition（全局节点→TG节点ID）、way_size（TG节点数）、tasks（每任务子图/分区）、task_offset（全局索引偏移）。
      - 图构造：get_task_graph() 将多任务TG聚合成全局无向TG与有向TG（去重边、去自环）。
      - 约束修复：optimize_degree() 针对TG入/出度超过阈值（默认8）尝试将冲突边两端的DFG节点迁移到新分区以降低端口压力（牺牲共享以满足路由端口约束）。
  - 评估中间量
      - get_area_from_dc() 输出：每PE指令数峰值、寄存器峰值（Rmax）、II（每任务最大执行长度）、分PE面积/功耗分解与利用率估计。

  核心流程（端到端）

  - DSE搜索
      - 初始化：将每个DFG分割为若干TG节点（PE候选），生成个体的全局 partition。
      - 评估：对个体调用 evaluate() → get_area_from_dc() → 按II与目标性能决定“核数”倍乘（复制PE）。
      - GA循环：NSGA2选择、两点交叉+随机变异（在partition上），代际停止条件；输出 best 个体与面积指标（ga.py:552）。
  - 调度估计（EDA）
      - 依赖与端口：分析intra/inter-PE边，构造有向互联（从TG边+外部端口定义），为每PE推断可用外部输入/输出端口。
      - 延迟寄存器分配：按全局拓扑序投影执行顺序，仅对“有内部后继”的节点延迟分配输出寄存器（空闲池优先，超限即断言）。
      - 跨PE路由：ROUTE_IN（一次传递+去重，保序/FIFO），ROUTE_OUT/EXT_OUT（多目标去重）。
      - 指令生成：端口直连+必要时预取（同端口双读先”端口→寄存器”一次，再参与计算），并释放无用寄存器。
      - 计量统计：每PE指令条数峰值、寄存器峰值（next_reg-1或显式映射最大值），折算成 ins_buf/reg_size 喂给面积模型。
  - 面积/功耗模型
      - 输入特征：(instr_cache_depth, reg_file_size, op_list, in_degree, out_degree)。
      - 组成：算子面积/功耗 LUT + 输入/输出端口mux LUT + 寄存器文件 LUT + 指令存储 LUT（按深度阶梯取整，超416上限裁剪）。
      - 聚合：分PE累加，若II>目标性能则按核数（max over tasks）等比放大。
  - 应用级DSE（多子图/流水线）
      - 枚举子任务组合与合法II解（满足总时延），可选用DFG元信息估计面积/功耗上界进行剪枝。
      - 对每个组合下的II解批量跑GA，选最小面积作为该组合代价，进而得到全局最优解（dse.py:293）。

  调度器要点

  - 入口：schedule_instructions()（instruction_scheduler.py:46）
  - 关键子过程：
      - _analyze_dependencies() 划分 intra/inter-PE 依赖。
      - _allocate_external_ports() 基于互联与占用自动分配外部 IO 端口（严格有向，未声明报错；端口复用需 ROUTE 标记）。
      - _allocate_registers() 延迟输出寄存器分配策略（仅记录需要输出寄存器的节点，实际在生成阶段结合空闲池分配）。
      - _schedule_routing() 按互联与寄存器分配生成路由计划（ROUTE_IN / external IO）。
      - _generate_instructions() 生成带注释的计算/路由指令序列，维护使用计数释放寄存器；支持同端口双读的拆分策略与多目标外发去重。
      - generate_binary_config() 可按PE编码OP/RD/RS等，生成ConfigController友好HEX（详见 Scheduling_Rules.md:1）。
  - 断言/规则：
      - 缺少 from→to 的有向连接或外部输出端口 → 断言。
      - 寄存器溢出（next_reg>reg_file_size）→ 断言。
      - 同一源对同一目的PE只传一次（ROUTE_IN去重）；多目标外发按目的PE去重（ROUTE_OUT）。

  硬件架构生成

  - GA路径：HardwareArchitectureGenerator._generate_ga_architecture()（hw_gen.py:88）
      - 从best个体生成每PE操作集、指令/寄存器配置（优先采用 get_area_from_dc(..., return_detailed_config=True) 返回的细化值），并根据TG边生成互联。
      - _prune_ports_by_interconnections()（hw_gen.py:182）按占用标注端口 connected/unused，同时按需求补齐8个端口键（解析器依赖）。
  - ST/Hybrid路径：_generate_st_architecture()（hw_gen.py:136），并保留spatial/temporal分配信息用于配置。

  测试与示例

  - test_cross_pe_scheduler.py:1 复杂跨PE DFG（两PE），展示端口/路由/寄存器输出与二进制/HEX生成流程。
  - test_three_pe_scheduler.py:1 三PE复杂组网验证。
  - export_hw_main.py:1 提供“单DFG→探索→架构→HEX→（可选）RTL集成（Scala入口）”的一体化样例。

  依赖与运行提示

  - 依赖：requirements.txt:1（networkx 2.6.x、deap、pydot、pygraphviz、numpy/scipy、matplotlib 等）。
  - 运行建议：
      - 仅测试调度器：python3 test_cross_pe_scheduler.py（注意当前仓库未找到 binary_config_gen.py，生成HEX/Verilog时可能需补齐该模块）。
      - GA/DSE 可能较慢且依赖大量图实例；ga.py 内存在 debug 打印与 ipdb 断点，跑批前可关闭。

  已知限制/注意

  - binary_config_gen.py 未在仓库内找到，但在多处被引用（export_hw_main/web后端/tests），导出HEX/Verilog需要补充该模块或替代实现。
  - GA实现中存在重复定义与较多调试代码（例如多个 temporal/tradeoff/hybrid 方法），建议后续清理统一接口。
  - area_predictor/single_pe/train.py 中 DNN 模型未在预测路径启用（预测回退到 power_area_model.get_area）；如需用学习模型，需切换 predict() 中的路径。
  - 某些脚本（main.py:1）使用特定数据集/模型文件（如 pkl、pth），默认环境未必齐备。

  扩展建议

  - 更强的搜索器：可在 GA 的提案位置接入离散扩散模型做候选映射生成，再由调度/EDA评估与微调（详见 docs/设计文档.md 中 diffusion 方案）。
  - 多目标评估：将面积/功耗/利用率/带宽/端口压力整合为可配置权重，提供Pareto前沿输出。
  - 端口/路由容量建模：在调度与架构生成阶段加入“端口带宽、link容量、拓扑冲突”的求解与校验。
  - 测试完善：为调度器与面积模型补充更多规模与形态的DFG回归测试；补全 binary_config_gen.py 并提供端到端流水案例。