# 统一交付版组件使用

默认工厂：`my_drone_eval.py::drone_class_for_mode("place")` → `ControlExplorationADrone`，从S2_01底座接入MPC R2、第二轮探索协同和0.90/1.15布弹适配，保留F1、ContactBudget、真实来源交付及S1。历史`BaselineV2Drone`保留。历史版本类名作为兼容适配层保留，不能据此认定所有旧策略同时生效。

| 关注点 | 当前有效入口 |
|---|---|
| 建图 | `command_pose.py`＋`command_pose_adapter.py`：F1位姿估计/96步平滑；原ProbabilityMapping、四态及来源支持 |
| 导航 | 原Frontier/BFS＋`shooting_control_v2.py`的36序列/10步MPC；`wall_review.py`私有反证放行／重检查＋`regional_guidance.py`有界软引导 |
| Mission及协同 | `marginal_exploration.py`、`marginal_exploration_drone.py`的软工作分配与执行约定；`mission_manager.py`、`mission_navigation.py`、`mission_handoff.py`、`local_cycle.py` |
| 地图/意图通信 | 原FairMapRadio/FourStateRadio；`source_group_radio.py`、`delivery_repair.py`真实tile融合及来源回执 |
| 布弹与物理确认 | `contact_budget_adaptation.py`恢复同一PortfolioTiming最终经济门槛；`wall_contact_drone.py`、`contact_budget_drone.py`有界贴墙任务；原墙体收益、脉冲与库存确认 |
| 收尾与提交 | `marginal_finish.py`、`s1_autoreturn_drone.py`：S1收益/时间决策和实际截止兜底；原固定A输出 |

`control_exploration_a.py`是本轮组合入口：先给BaselineV3装配MPC R2，再装配边际探索协调，最后恢复ContactBudget经济门槛。`shooting_control.py`与`predictive_motion_drone.py`保留第一轮控制器供回退，当前入口使用v2适配。

探索协调只给原可达Frontier评分，不能向MPC直接写力/角速度。开局方案来自合法边界、出生坐标和实时可见入口，经原source-group claims交换；本地簇编号不能当跨机任务身份。角色更新不自动清除有效路径；失效/阻断和控制失败经原Mission接口反馈。

布弹基础质量0.90在`opportunity_portfolio.py`与`wall_contact_drone.py`选点下限一致，前期后续弹倍率1.15只在已有库存消耗且前30%赛程生效。最终释放保留原截止放宽、证据/意图判定和库存确认，不能保证每场投完。

四态值为0未知、1自由、2计分墙、3非墙障碍；事实地图只有1可导航，只有2进入布弹墙体收益。B组只在实时LiDAR反证支持下，短时将弱WALL放入私有导航视图；事实地图和通信状态仍由原概率／语义更新逻辑管理，NON_WALL_OBSTACLE始终阻挡导航。最终提交集合单独由WALL经A组6px膨胀、公开边框恢复及非墙排除生成，不反写四态状态。团队地图块保留four-state-v1语义版本，不发送概率和、不将重复中继算新证据。替换建图时应继承当前四态接口，不能用队友三态完整mapping.py直接覆盖。

固定D/R映射见`../release_parameters.py`；该配置只影响已有排序和交付调度，不修改建图证据、Radio格式、BFS/Motion、ContactBudget几何或S1公式。

正式评分：`.venv/bin/python -B -m swarm_rescue.solutions.baseline_validation --map Map04 --seed 2026101801 --output local_artifacts/review`。贡献、正式成绩及环境要求见根README。

区域层只组织探索潜力，块边界不是领地或布弹边界。H1/H2的私有假说不写入地图、不传播为WALL、不进入最终布弹收益或资源等待分支；最终放弹继续按真实已知WALL的全局残差覆盖并集评价。区域加分仅用于前16个、与最佳探索评分差≤48的候选，上限40；无库存时不介入。静态删墙、自适应错误反馈未集成；本版贴墙接近仅由ContactBudget原有有界任务执行。

来源：exp001单机log-odds主体参考队友mapping-ray-update提取适配；墙体价值／覆盖去重借鉴mapping-exploration，局部两弹集合评价为项目内适配实现。Frontier、Mission、BFS、Motion、通信、提交和本轮证据复核／区域适配由现有Fused控制栈实现，不使用队友完整POMCP/Pareto控制器。

---

## 旧反应式组件接口（保留参考）

当前默认入口 `my_drone_eval.py` → `ControlExplorationADrone`；以下只描述历史反应式组件，不能作为当前默认策略说明。`CooperativePlaceDrone`保留为旧反应式组件。主控制器编排模块；组件各机独立实例化，没有跨无人机共享地图。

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
