# 慧眼小组合作

比赛红方算法的小组私有开发仓库。每人使用独立的本地副本，在自己的功能分支开发，通过 Pull Request（PR）合入稳定主线 `main`。

开始工作前先读[AGENTS.md](AGENTS.md)，继续开发前按其中规则保护未提交成果。

当前功能分支红方入口：`src/swarm_rescue/solutions/my_drone_eval.py` → `ControlExplorationADrone`。它按实际五图运行的顺序组合`BaselineV3Drone`、MPC R2、第二轮探索协同和布弹预算适配，固定质量倍率0.90、前期后续弹倍率1.15。蓝方入口不变，历史v1/v2/v3及旧控制器保留。直接从当前仓库`src/`运行，不依赖本地实验源码覆盖；是否合入正式主线由PR审阅决定。

## 本轮：预测控制、开局分兵与任务执行适配

- **运动控制**：轻量Shooting MPC，36条候选序列、10步预测，只执行首步；使用当前F1前向状态而非96步滞后历史。沿可执行路径评价进展，以实际路径收益判断恢复。局部接触是官方动力学的有界近似，不宣称精确复现Pymunk多点碰撞。
- **开局与动态探索协同**：依据出生点相对公开边界的潜在空间和可见入口成本计算人数分配，经真实通信同步。地图展开后依原Frontier/BFS通路与观测重叠估计临时工作簇的新增人力收益，不硬过滤区域。保留首个实际探索任务的开局约定；推进中的路径不因周期刷新反复重置；任务重叠时，确认有可达替代且切换成本可接受才让步。
- **布弹与接口**：保留ContactBudget原墙体收益、意图去重和脉冲/库存确认，在贴墙释放前恢复原PortfolioTiming经济门槛。质量倍率在选点硬下限和最终经济门槛同步使用。0.90/1.15是本轮已测参数，非全局最优或稳定性保证。失效Frontier路径及时回报Mission，MPC失败与真实贴墙停靠继续经原接口处理。

继承底座的F1建图、原Frontier候选/BFS、事实融合、ContactBudget收益模型与S1提交公式保持不变。本轮五图使用同一版本、seed2026102503、Competition五机各2弹，每图一次；成绩写入本轮PR，原始日志和回放保留本地。Map01剩余1弹，不能宣称所有地图均十弹完成。

```bash
.venv/bin/python -B -m swarm_rescue.solutions.component_checks
.venv/bin/python -B -m swarm_rescue.solutions.team_checks
.venv/bin/python -B -m swarm_rescue.solutions.planner_checks
.venv/bin/python -B -m swarm_rescue.solutions.baseline_contract_checks
.venv/bin/python -B -m swarm_rescue.solutions.integration_checks
.venv/bin/python -B scripts/check_submission.py
# 正式物理评测需图形环境；使用新的本地输出目录。
.venv/bin/python -B -m swarm_rescue.solutions.baseline_validation --map Map04 --seed 2026102503 --output local_artifacts/control_exploration_a_review
```


## 继承底座Baseline v3：F1、贴墙布弹与S1时序

本版在原控制架构内整合三个部分，五张地图共用同一配置：

- **F1动态滤波建图**：使用已执行命令、GPS、罗盘与合法LiDAR测量进行位姿估计，保留96步平滑窗口；原四态事实地图、NON_WALL_OBSTACLE语义、来源证据和A组提交输出继续生效。
- **贴近墙体布弹**：复用CoopRole和ContactBudget，在合法测量及已确认墙面支持下执行有界贴墙任务；放弹仍为0→1脉冲，使用后续库存减少确认。普通探索沿用原Frontier、MissionManager、BFS和Motion。
- **S1提交与时间策略**：比较新增地图、具体布弹及可交付信息收益与官方时间成本，保留步数/墙钟截止兜底。信息交接使用已确认会合、实际tile融合和来源回执；不设新的Known硬门槛。

参数映射在`release_parameters.py`，只调整现有Frontier排序与交付调度权重。没有RouteRanker或unknown_regions区域任务层。接口与分工见[组件说明](src/swarm_rescue/solutions/components/README.md)。本版正式验证采用Map01～Map05、seed2026101601和2026101602、五机各2弹；单次与双次均值明细写入对应PR，原始结果保留在本地。

## 历史Baseline v2：统一整合版

保留原exp001倍率1.0的四态概率建图、Frontier/BFS/Mission/Motion、TeamRadio、局部两弹机会规划及动态提交，新增：

- **地图提交输出优化（此前本地实验简称“A组”，旧版未发布）**：Baseline v1直接提交原地图的WALL像素。新版仅在最终提交副本上膨胀6个全分辨率像素，恢复由公开场地尺寸确定的外边框，再排除NON_WALL_OBSTACLE，以补偿部分表面漏命中和小幅偏移；误报Penalty仍计入净分。这不增加观测，也不改内部概率地图、导航、通信、Known比例或投弹判断。
- **B组顺路复核**：附近弱墙经分离视点的真实LiDAR反证累积；短时私有导航放行，并在证据掩膜变化时触发路径重检查。实时Motion安全优先级保持原样。
- **区域探索势能**：以爆炸半径组织剩余覆盖潜力，H1密度外推和H2围合仅影响相近探索候选；前16、评分差≤48、加分≤40。假说不写事实地图、不通信为WALL、不进入最终放弹收益或未来库存等待。

静态小墙删除、错误自适应反馈和精细贴墙接近未集成。当前所有地图使用同一策略，不按地图编号切换。依赖在根`req.txt`，不需要离线数据。

本版本以**上一份已发布的Baseline v1**为主对照，补跑相同地图/种子/官方限制的配对Competition：五图均分**55.85→64.93/80（+9.08）**，Map01/04额外新种子分别+6.98/+11.61。七场两版均69/70弹确认，无崩溃、非法动作或墙钟截断。为拆分来源，未发布的“v1＋仅提交输出优化”五图均分63.09；A输出阶段先贡献7.24，后续控制整合再贡献1.84，后者不是整个版本的增益。**Map02虽高于v1，但低于仅提交优化4.17且剩一弹；H1/H2独立收益尚未证明。** 蓝方难度pending。详细分项和同条件说明见本版本PR，历史不同种子成绩不混作算法差分。

```bash
.venv/bin/python -B -m swarm_rescue.solutions.integration_checks
.venv/bin/python -B -m swarm_rescue.solutions.baseline_contract_checks
.venv/bin/python -B -m swarm_rescue.solutions.baseline_validation --map Map04 --seed 2026101601 --output local_artifacts/baseline_v2_review
```

源码/工厂入口和提交工具说明见[组件说明](src/swarm_rescue/solutions/components/README.md)。每次新比赛使用新输出目录；原始日志、ZIP、图表和实验报告不随代码提交。

## 历史Baseline v1：团队阶段基线

发布v1时的工厂返回`BaselineV1Drone`；当前功能分支默认采用上文ControlExplorationADrone，v3作为继承底座，v2能力见上一节。该类直接继承完整实测v11c；没有混合各实验的最好参数，也没有按地图编号设定策略。默认选择exp001原始证据倍率1.0（WALL +0.90、FREE −0.35、赔率限幅±4、阈值+1.25/−0.80），不启用后续网块引导、递归/形态重建或扫描匹配。

- 探索与执行：Frontier候选、已知自由空间BFS、目标持续性、低增益局部循环退出；Mission协调探索、有限布弹调整和有界信息交接，Motion保留避障/脱困及物理反馈。
- 建图与通信：四态概率地图，稀疏合法语义识别非墙障碍；单扫描去重、相关视点限频、语义保护、带时间/来源的LWW合并。通信外层仍为10项`team-v2`，地图编码为`four-state-v1`，本机事件有保底发送机会。概率不跨机直接求和；五机应统一运行本基线，不能与旧三态地图策略直接混编。
- 布弹：局部均匀/几何候选、逐像素加权新增墙体覆盖和有限两弹并集评价，已确认炸弹与有效意图只扣已覆盖墙体。内部墙1、外框0.5，爆炸半径取运行时尺寸；不扣自由空间爆炸圆重叠。接近核验、短BFS调整、0→1脉冲与库存减少确认形成执行闭环。
- 提交：本机绝对Known≥97%后，结合有限窗口内的新增地图/墙体信息和时间成本收尾，保留确定性时隙、库存/任务的有界宽限及真实截止兜底。该机制不保证全队库存清零，正式成绩会单列剩余库存。

**来源与贡献**

控制、Frontier/BFS/Mission/Motion适配、四态语义、通信调度/意图与动态提交、局部布弹执行由dyesyn侧完成。队友成果使用如下：

| 来源 | 实际使用方式 | 未采用内容 |
|---|---|---|
| qiyazhong57-png（ray），[1d1f300](https://github.com/dyesyn/huiyan-team-collaboration/commit/1d1f300240a6f063b7126aa1951fe10c676657c4) | 提取exp001单机有界log-odds与滞回分类主体，适配为`ProbabilityMapping`；四态/LWW/去相关保护由本方补齐 | 整套mapping.py、概率块通信、exp006扫描匹配；exp007无膨胀导出与现有严格WALL导出重复 |
| zboheng53-jpg，[183f7ff](https://github.com/dyesyn/huiyan-team-collaboration/commit/183f7ff80f8bbc70d16c19697e636aea057645c0) | 参考墙体密度、覆盖集合去重、贪心边际及短序列并集思想，重写为`PixelWallValue`、`local_portfolio`、`weighted_pair`并接入原执行链 | 未直接运行`ClusterAssignmentPlacement`/`TaskGraphTourScheduler`整类；未集成全图任务分配、POMCP或Pareto原型 |

**五图双轮正式验证**

固定种子`2026101801`和`2026101802`，每图5机、每机2弹，官方原时间/资源上限，competition模式。地图与时间列均为/100，炸墙为/20，小计为/80（0.5×地图＋炸墙＋0.1×时间）；蓝方难度pending，不填0，不报告虚构的/100总分。

| 地图（两轮均值） | 地图 /100 | 炸墙 /20 | 时间 /100 | 小计 /80 | 投放均数 /10 |
|---|---:|---:|---:|---:|---:|
| Map01 | 72.53 | 9.70 | 79.75 | 53.94 | 8.5 |
| Map02 | 70.22 | 11.09 | 100.00 | 56.20 | 10.0 |
| Map03 | 76.37 | 11.67 | 100.00 | 59.85 | 10.0 |
| Map04 | 68.69 | 6.19 | 78.52 | 48.39 | 10.0 |
| Map05 | 66.35 | 8.91 | 100.00 | 52.09 | 10.0 |
| ALL | 70.83 | 9.51 | 91.65 | 54.09 | 9.7 |

十轮小计范围48.13～60.81/80，标准差3.89；10/10轮正常提交，9/10轮十弹完成，真实放弹和确认共97枚，剩余3枚。

已知限制：部分种子会在有界提交收尾时残留库存；墙体偏位/漏面、失联后的地图交付与局部运动仍有提升空间。当前阶段基线用于继续协作，不代表已优于所有旧候选或完成蓝方难度优化。

```bash
# 已有项目环境继续使用，不重建；首次安装见后文。
.venv/bin/python -B -m swarm_rescue.solutions.baseline_validation --map Map04 --seed 2026101801 --output local_artifacts/my_baseline_review
.venv/bin/python -B -m swarm_rescue.solutions.baseline_contract_checks
```

每个种子使用独立进程，输出目录不能复用；需要可用显示环境，Linux可使用现有`DISPLAY=:0`或适当的Xvfb。回退时显式选择旧类并保留当前默认发布版本；历史本地研究与原始日志不随主线上传。

## 成员加入

向仓库所有者 dyesyn 提供 **GitHub 用户名或个人主页链接**。真实姓名、显示昵称或 README 中的成员名单不能代替仓库授权。

所有者在仓库 `Settings → Collaborators → Add people` 邀请对应账号；成员接受邀请后，才能访问私有仓库、拉取代码、推送自己的分支和提交 PR。成员还需在自己的电脑完成 GitHub HTTPS 或 SSH 登录。

`git config user.name/user.email` 只设置提交署名；`CODEOWNERS` 只描述审阅负责人，都不会授予仓库访问权限。

## 分工与修改范围

以下文件路径均相对于 `src/swarm_rescue/solutions/`：

| 课题 | 主要修改入口 |
|---|---|
| 雷达探索／感知建图 | `components/command_pose.py`、`command_pose_adapter.py`；原四态与概率证据保持 |
| 布弹策略 | `wall_contact_drone.py`、`contact_budget_drone.py`；原脉冲与库存确认 |
| 控制规划 | `experiment_motion.py::Motion`、`team_behavior.py::TeamBehavior` |
| 通信与集成（dyesyn） | `team_radio.py`、`cooperative_place_drone.py`、`components/submission.py`、默认入口与共享参数 |

组件的输入、输出和替换约定见 [组件说明](src/swarm_rescue/solutions/components/README.md)。

- 算法改动限定在 `src/swarm_rescue/solutions/`；新增算法依赖写根目录 `req.txt`。
- 协作说明和检查规则可维护在 `README.md`、`GIT_QUICKSTART.md`、`.gitignore`、`.github/`，这不属于比赛算法修改。
- 框架、地图、官方配置和评分逻辑保留原样；只使用合法测量及收到的消息，不使用真值或队友对象的真实位置。
- 修改共享参数、地图编码、消息格式、主入口或其他课题接口前，先与对应成员确认。
- 仓库包含完整运行代码、官方地图/配置/资源、检查工具和必要开发资料。测试结果、汇报、临时配置放在 `local_artifacts/` 或 `results_swarm_rescue/`，不提交。
- 虚拟环境、缓存、凭据、旧交接包和 `swarm-eod-main/` 备用存档也不提交。不要使用 `git add -f` 上传忽略内容。

## 获取项目与安装

接受邀请并完成 GitHub 登录后：

```bash
git clone https://github.com/dyesyn/huiyan-team-collaboration.git
cd huiyan-team-collaboration
python3.11 -m venv .venv
.venv/bin/python -m pip install -e .
.venv/bin/python -m pip install -r req.txt
git config user.name "你的名字或GitHub用户名"
git config user.email "GitHub设置中的提交邮箱或noreply邮箱"
```

已有可用环境时直接使用。系统图形依赖与平台配置见 [INSTALL.md](INSTALL.md)。比赛接口见 [红方接口调用规范.md](红方接口调用规范.md)，调试注意事项见 [红方代码调试指南.md](红方代码调试指南.md)。不要向其他成员发送密码、Token 或私钥。

## 日常开发

常用指令见 [小组 Git 操作速查](GIT_QUICKSTART.md)，包括首次拉取、建分支、提交推送、同步主线、PR 合并和冲突处理。

每个任务单独建分支，例如 `feature/mapping-ray-update`、`feature/placement-site-rule`、`feature/control-exploration`。切换分支前先提交或保存未完成修改；不要多人同时写同一个远程工作分支。优先通过主线取得队友已合并的代码，需要依赖队友未合并分支时先约定接口和合并顺序。

## 检查与合并

```bash
.venv/bin/python -B -m swarm_rescue.solutions.component_checks
.venv/bin/python -B -m swarm_rescue.solutions.team_checks
.venv/bin/python -B scripts/check_submission.py

# 默认算法，Map01 一轮，5机，正式竞赛模式
.venv/bin/python -B -m swarm_rescue.solutions.baseline_validation --map Map01 --seed 2026101801 --output results_swarm_rescue/local_validation
```

组件检查无需图形环境；整轮评测需要可用的显示服务，`headless` 不等于无需图形依赖。成绩对比使用相同地图、种子、机数和评测模式；布局难度 pending 时不把占位 0 当成有效分数。静态检查可能提示独立离线绘图工具的 `imshow`，这些工具不进入正式控制入口。

在 GitHub 发起自己的分支 → `main` 的 PR。说明修改内容、接口影响、验证结果；涉及算法行为变化时附分项成绩、实际放弹数、结束原因和控制耗时。完整本地结果不随代码提交。

`main` 由 dyesyn 审阅并使用 Squash merge 合入。成员只推自己的功能分支，不直接推主线、不强推。当前私有仓库没有平台强制的分支保护，这些是小组共同遵守的约定；GitHub 自动检查会报告违规变更或测试失败，但不会单独阻止所有主线写入。

PR 合并后，所有人更新本地主线；下个任务从最新主线建立新分支。
