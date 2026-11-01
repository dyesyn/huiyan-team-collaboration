# 统一交付版组件使用

2026-10-19 新增：[独立雷达层接口与实验候选](RADAR_LAYER.md)。`RadarLayer` 不依赖决策，`HighRecallRadarMapping` 为官方评分向候选，供 `MAP_CLASS` 显式替换（不代表严格像素精度更高）；默认生产入口和四态通信协议不变。

默认工厂：`my_drone_eval.py::drone_class_for_mode("place")` → `MappingFusionDrone`。继承链为MappingFusion → GlobalFrontierFinish → UnifiedFrontier → BaselineV2；旧Baseline类作为兼容依赖和对照保留。

| 关注点 | 当前有效入口 |
|---|---|
| 位姿与建图 | `measurement_pose.py::OdometryPoseFilter`、`measurement_mapping.py::PoseKeep` → 原`ProbabilityMapping`/`FourStateMapping`；当前因果位姿用于射线和语义 |
| 探索/插入布弹执行 | `unified_frontier.py::SharedMissionPolicy/PriorityMotion`、`unified_requests.py`；任务共用前沿，单一运动执行器 |
| 固定参数 | `unified_profile.py`，75项运动/规划/任务参数；所有地图一致 |
| 地图/意图通信 | 原`FairMapRadio` → `FourStateRadio`，来源与观测时间保留；不跨机累加概率 |
| 独立提交评估 | `full_map_frontier.py`、`global_frontier_finish.py`；不读导航候选、位置或路径，不生成航点 |
| 提交模型/输出 | `global_finish_profile.py`冻结双窗模型，原硬截止兜底；`submission_output.py`固定A输出 |

`PoseKeep`仅在明确语义epoch更新时重置过时本机证据；普通远端分类仍通过原四态LWW更新公开状态，但保留独立本机赔率。位姿滤波只接收合法GPS/罗盘/完整里程计及上一实际命令，不重复融合派生世界速度，不使用真值或跨机共享对象。未开启TLS/配准或自适应接触滤波；其局限和18组同种子结果见本版PR。以下旧区域/反应式组件说明只作继承接口参考。

四态值为0未知、1自由、2计分墙、3非墙障碍；事实地图只有1可导航，只有2进入布弹墙体收益。B组只在实时LiDAR反证支持下，短时将弱WALL放入私有导航视图；事实地图和通信状态仍由原概率／语义更新逻辑管理，NON_WALL_OBSTACLE始终阻挡导航。最终提交集合单独由WALL经A组6px膨胀、公开边框恢复及非墙排除生成，不反写四态状态。团队地图块保留four-state-v1语义版本，不发送概率和、不将重复中继算新证据。替换建图时应继承当前四态接口，不能用队友三态完整mapping.py直接覆盖。

正式评分：`.venv/bin/python -B -m swarm_rescue.solutions.baseline_validation --map Map04 --seed 2026101801 --output local_artifacts/review`。贡献、正式成绩及环境要求见根README。

区域层只组织探索潜力，块边界不是领地或布弹边界。H1/H2的私有假说不写入地图、不传播为WALL、不进入最终布弹收益或资源等待分支；最终放弹继续按真实已知WALL的全局残差覆盖并集评价。区域加分仅用于前16个、与最佳探索评分差≤48的候选，上限40；无库存时不介入。静态删墙、自适应错误反馈和精细贴墙接近均未集成。

来源：exp001单机log-odds主体参考队友mapping-ray-update提取适配；墙体价值／覆盖去重借鉴mapping-exploration，局部两弹集合评价为项目内适配实现。Frontier、Mission、BFS、Motion、通信、提交和本轮证据复核／区域适配由现有Fused控制栈实现，不使用队友完整POMCP/Pareto控制器。

---

## 旧反应式组件接口（保留参考）

当前默认入口 `my_drone_eval.py` → `MappingFusionDrone`；以下只描述历史反应式组件，不能作为当前默认策略说明。`CooperativePlaceDrone`保留为旧反应式组件。主控制器编排模块；组件各机独立实例化，没有跨无人机共享地图。

| 负责人方向 | 类和文件 | 输入与输出 |
|---|---|---|
| 雷达探索／感知建图 | `mapping.py::RadarMapping` | `update()` 接收测量、射线角、时间和已通信的炸弹位置；`build_submission()` 返回 `(H,W)` 二值墙图 |
| 布弹策略 | `placement.py::AlongRoutePlacement` | `choose_site()` 接收测量、时间、参数与已知炸弹位置，返回是否允许沿途放弹 |
| 布弹执行 | `placement.py::BombDeployment` | 独立维护脉冲、库存确认和成功事件；策略优化时保留这部分可靠性约定 |
| 收尾规则 | `submission.py::SubmissionPolicy` | 从本机已知信息决定结束原因；原候选排序与硬兜底不变 |
| 控制规划 | `../experiment_motion.py::Motion`、`../team_behavior.py::TeamBehavior` | 底层速度反馈／避障，加重访、有限合群和条件性同向疏开 |
| 通信 | `../team_radio.py::TeamRadio`、`../team_evidence.py::WallEvidence` | 分块补传、接收确认与独立观测来源记录 |

历史建图类继承原 `ExplorationMap`，其旧默认使用三态射线算法；正式交付使用上文四态ProbabilityMapping。研究射线处理可以在 `RadarMapping` 中重写 `observe()`，研究墙体输出可以重写 `submission()` 或 `build_submission()`。保留粗地图的 `state/stamp/source`、计数、坐标、块编码等契约，现有控制和通信依赖它们；如需改变分辨率或编码，应一起讨论接口。

历史反应式布弹策略使用原安全距离判定；正式交付使用上文有限两弹机会规划。主流程的 `_choose_bomb_site()` 委托给该策略，`_try_place_bomb()` 委托给执行器。不要把“发出指令”当成成功，也不要让策略绕过执行器直接连续写 1。需要布弹绕路时先协调控制接口。

替换整个类时只需在 `CooperativePlaceDrone` 中设置 `MAP_CLASS` 或 `PLACEMENT_CLASS`。原 `MyPlaceDrone` 仍可作为旧基线评测；它的默认地图、布弹和运动行为不变。

共同约束：只用合法传感器和收到的消息；不用真值或发送方对象位置；保留观测原时间与原来源；临时实体不要永久画墙；地图输出严格二值；被移除无人机停止更新；所有指令有限且合法。团队动作继续让紧急避碰、脱困和普通避障优先。扫墙合作与小墙岛过滤仍默认关闭。
