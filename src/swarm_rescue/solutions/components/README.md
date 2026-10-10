# 合作修改入口与可插拔架构（Pluggable Architecture）

默认入口 `my_drone_eval.py` → `CooperativePlaceDrone`。主控制器采用严格模块化与即插即拔架构；组件各机独立实例化，没有跨无人机非法共享地图或真值。

## 模块与决策方向表

| 负责人方向 | 接口类与文件 | 输入与输出契约 | 现役候选算法类 |
|---|---|---|---|
| **感知建图** | `mapping.py::RadarMapping` | `update()` 接收测量、射线角、时间和通信炸弹点；`build_submission()` 返回 `(H,W)` 二值墙图 | `RadarMapping`（基础射线三态建图） |
| **地图探索（三层复合调度）** | `exploration.py::ExplorationStrategy` | `select_target(drone_id, obs, grid, peers, now)` 返回全局引导目标点 `(x, y)` 或 `None` | **`HierarchicalExploration`（三层复合调度综合模型）**：<br>• 【顶层：元决策 / 风险仲裁】`VoIArbitrator` (POMCP/VoI)：仲裁 Probe 侦察还是 Commit 锁定<br>• 【中层：时序调度 / 路由规划】`TaskGraphTourScheduler` (Task Graph)：2~3 步前瞻、边际并集去重、滚动 TSP<br>• 【底层：候选生成与几何感知】`NBVCandidateGenerator` (NBV)：360° 视场光线投射，消除局部死角<br>另备选：`ReactiveExploration`、`FrontierExploration`、`NextBestViewExploration` |
| **布弹选址决策（三步完整流水线）** | `placement.py::PlacementStrategy` | `choose_site(obs, now, parameters, known_bombs, grid, identifier, peers)` 返回是否允许放弹 | **`ClusterAssignmentPlacement`（三步标准流水线）**：<br>• 步骤 1：加权贪心聚类（96px 半径内墙 1.0 vs 外墙 0.5 权重，重叠抑制）<br>• 步骤 2：多机 Min-Makespan 时序分配（5 机各 2 枚，最小化最大耗时保住 10.0 时间分）<br>• 步骤 3：多族 Pareto 选优（覆盖优先、内墙优先、近程、均衡）<br>另备选：`AlongRoutePlacement`（默认基线）、`DensityValuePlacement`（轻量局部密度）、`HeterogeneousRolePlacement`（角色解耦） |
| **布弹执行** | `placement.py::BombDeployment` | 维护单脉冲、库存扣减确认与成功事件，避免重放与并发紊乱 | `BombDeployment` |
| **任务收尾规则** | `submission.py::SubmissionPolicy` | 从本机已知信息计算收尾触发原因，兼顾时间与覆盖率上限 | `SubmissionPolicy` |
| **避障与低层控制** | `../experiment_motion.py::Motion`、`../team_behavior.py::TeamBehavior` | 底层速度反馈、紧急避碰、脱困和同向疏开 | `Motion`, `TeamBehavior` |
| **通信与证据分发** | `../team_radio.py::TeamRadio`、`../team_evidence.py::WallEvidence` | 分块瓦片补传、接收确认与独立观测来源记录 | `TeamRadio`, `WallEvidence` |

## 即插即拔使用规范（Pluggable Replacement）

所有决策模块均继承统一抽象基类并遵循标准化参数契约。在主控制器 `CooperativePlaceDrone` 或派生类中，无需侵入主控制循环，只需通过类属性注入即可完成消融与对比评测：

```python
from swarm_rescue.solutions.cooperative_place_drone import CooperativePlaceDrone
from swarm_rescue.solutions.components.placement import ClusterAssignmentPlacement, DensityValuePlacement
from swarm_rescue.solutions.components.exploration import HierarchicalExploration, FrontierExploration

# 示例 1：采用三层分层复合探索调度 + 贪心聚类时序分配布弹
class FullAdvancedDrone(CooperativePlaceDrone):
    EXPLORATION_CLASS = HierarchicalExploration
    PLACEMENT_CLASS = ClusterAssignmentPlacement

# 示例 2：纯前沿探索与轻量密度布弹消融对照
class AblationDrone(CooperativePlaceDrone):
    EXPLORATION_CLASS = FrontierExploration
    PLACEMENT_CLASS = DensityValuePlacement
```

## 团队协作与约束铁律

1. **零真值读取**：所有决策严格仅依赖带噪测量、本机合法网格与接收到的队友无线电报文，严禁访问评测真值、地图元数据或框架内部坐标。
2. **安全第一**：紧急避碰、脱困与普通物理避障永远处于最高优先级，任何高层探索目标均不得覆盖底层安全控制。
3. **协同分工审慎变更**：蜂群默认分工保持同构稳定基线；任何角色解耦或默认参数调优需与队友商讨审阅后合入主线。
