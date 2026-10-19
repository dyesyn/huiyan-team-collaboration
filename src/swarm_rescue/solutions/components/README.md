# Baseline v1组件使用

2026-10-19 新增：[独立雷达层接口与实验候选](RADAR_LAYER.md)。`RadarLayer` 不依赖决策，`HighRecallRadarMapping` 为官方评分向候选，供 `MAP_CLASS` 显式替换（不代表严格像素精度更高）；默认生产入口和四态通信协议不变。

默认工厂：`my_drone_eval.py::drone_class_for_mode("place")` → `BaselineV1Drone`，继承完整v11c。历史版本类名作为兼容适配层保留，不能据此认定所有旧策略同时生效。

| 关注点 | 当前有效入口 |
|---|---|
| 建图 | `probability_mapping.py::ProbabilityMapping` → `FourStateMapping`；exp001倍率1.0 |
| 导航 | `frontier_planner.py`、`fused_v2_navigation.py`、`fused_v5_navigation.py`、`path_navigation.py` |
| Mission及协同 | `mission_manager.py`、`mission_navigation.py`、`mission_handoff.py`、`local_cycle.py` |
| 地图/意图通信 | `FairMapRadio` → `FourStateRadio`；`placement_intents.py` |
| 布弹与物理确认 | `opportunity_portfolio.py`、`geometric_placement.py`；`BombDeployment`仍为物理执行器 |
| 收尾与提交 | `adaptive_submission.py`；绝对Known≥97%、有界延后和实际截止 |

四态值为0未知、1自由、2计分墙、3非墙障碍；只有1可导航，只有2进入墙体收益和二值提交。团队地图块保留four-state-v1语义版本，不发送概率和、不将重复中继算新证据。替换建图时应继承当前四态接口，不能用队友三态完整mapping.py直接覆盖。

正式评分：`python -B -m swarm_rescue.solutions.baseline_validation --map Map04 --seed 2026101801 --output local_artifacts/review`。贡献、正式成绩及环境要求见根README。

---

## 旧反应式组件接口（保留参考）

默认入口 `my_drone_eval.py` → `BaselineV1Drone`（完整v11c）。`CooperativePlaceDrone`保留为旧反应式组件。主控制器编排模块；组件各机独立实例化，没有跨无人机共享地图。

| 负责人方向 | 类和文件 | 输入与输出 |
|---|---|---|
| 雷达探索／感知建图 | `mapping.py::RadarMapping` | `update()` 接收测量、射线角、时间和已通信的炸弹位置；`build_submission()` 返回 `(H,W)` 二值墙图 |
| 布弹策略 | `placement.py::AlongRoutePlacement` | `choose_site()` 接收测量、时间、参数与已知炸弹位置，返回是否允许沿途放弹 |
| 布弹执行 | `placement.py::BombDeployment` | 独立维护脉冲、库存确认和成功事件；策略优化时保留这部分可靠性约定 |
| 收尾规则 | `submission.py::SubmissionPolicy` | 从本机已知信息决定结束原因；原候选排序与硬兜底不变 |
| 控制规划 | `../experiment_motion.py::Motion`、`../team_behavior.py::TeamBehavior` | 底层速度反馈／避障，加重访、有限合群和条件性同向疏开 |
| 通信 | `../team_radio.py::TeamRadio`、`../team_evidence.py::WallEvidence` | 分块补传、接收确认与独立观测来源记录 |

建图类继承原 `ExplorationMap`，默认仍使用原三态射线算法。研究射线处理可以在 `RadarMapping` 中重写 `observe()`，研究墙体输出可以重写 `submission()` 或 `build_submission()`。保留粗地图的 `state/stamp/source`、计数、坐标、块编码等契约，现有控制和通信依赖它们；如需改变分辨率或编码，应一起讨论接口。

布弹策略默认仍使用原安全距离判定。主流程的 `_choose_bomb_site()` 委托给该策略，`_try_place_bomb()` 委托给执行器。不要把“发出指令”当成成功，也不要让策略绕过执行器直接连续写 1。需要布弹绕路时先协调控制接口。

替换整个类时只需在 `CooperativePlaceDrone` 中设置 `MAP_CLASS` 或 `PLACEMENT_CLASS`。原 `MyPlaceDrone` 仍可作为旧基线评测；它的默认地图、布弹和运动行为不变。

共同约束：只用合法传感器和收到的消息；不用真值或发送方对象位置；保留观测原时间与原来源；临时实体不要永久画墙；地图输出严格二值；被移除无人机停止更新；所有指令有限且合法。团队动作继续让紧急避碰、脱困和普通避障优先。扫墙合作与小墙岛过滤仍默认关闭。
