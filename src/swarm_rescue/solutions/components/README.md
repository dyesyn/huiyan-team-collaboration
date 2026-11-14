# 统一交付版组件使用

当前工厂：`my_drone_eval.py::drone_class_for_mode("place")` → `FreeSiteTaskDrone`（2026-11-14）。保留处置站禁投、单样本四态/F1与4步完整粗图；统一已知FREE投放中心的候选/历史/脉冲，推进任务对齐操作性完成视图，空间停滞历史不随路径版本重置。147正式复检均满10弹正常完成，小计62.02/64.69/63.59，步1472/2922/3548。

## 当前任务一致性接口

- `free_site_task_drone.py::FreeSiteTaskDrone`：默认整合入口；投放中心必须为事实FREE且通过原禁区/间距/短期失效检查，实际脉冲仍复检当前位置。
- `task_consistent_drone.py`：实测墙面退18px中心与退2px运动endpoint分开，统一收益/可用性，合法后才去重/排序；局部原128/32/160活动约束保持，无效任务不再永久耗尽整机6次/300步。正常提交仅对收到的新鲜在途placement承诺有界等待160步，硬兜底不阻塞。
- `task_consistency.py::ConsistentBoundaryPlanner`：使用既有完成视图仍待解决的未知选推进anchor，原事实和严格债不变；到达3步重查，途中15步/路线60步保持。
- `SpatialProgressExecutor`：路径timestamp与空间任务身份分离，同一目标邻域重规划保留运动进展，沿用原连续安全约束。
- `EligibleOpportunityTiming`：历史含原时间/位置，使用前重验可投性，已确认覆盖变化后下调旧值；无效点不形成0样本，仍用原质量/库存/时间门槛。

最终未采用`credible_task_drone.py`/`credible_observation.py`的额外可信域；与只修复FREE投放的消融三图动作/位姿/成绩相同，计算更重。检查入口`task_consistency_checks`、`free_site_checks`、`candidate_boundary_checks`、`submission_consistency_checks`。仅单种子三图、难度pending，原16px噪声完成条件仍非物理证书。

## 边界探索基础接口（严格基线）

| 模块 | 职责及控制边界 |
|---|---|
| `boundary_reactive.py::BoundaryPlanner` | 自己的四态事实图FREE→UNKNOWN边产生任务，所有边都参与完成检查；8px编码不改。60步路线寿命、15步后重检；编号方向和90步认领/失败惩罚只加代价。已知FREE/合法实时射线临时导航视图上BFS和超覆盖路径压缩，不反写事实图；NON_WALL_OBSTACLE始终阻挡。 |
| `boundary_reactive.py::BoundaryProtocol/BoundaryWire` | `boundary-reactive-v1`有界外壳携带各来源原始时间的位姿/库存/认领，最多运行时机数个报告。原生四态tile、来源内容、意图和重传接口不变；总包32KiB。真实180px范围/禁区由框架执行，不要求全员连通，不把旧250px预测当通信许可。 |
| `continuous_tracking.py` | 原TrackingPoseFilter/F1及连续执行器复用；新入口过滤230px无命中后生成实时风险点。只有一个运动输出，安全修正优先；布弹路径保持至物理确认或有界退出。 |
| `boundary_reactive_drone.py` | 编排建图/本地任务/布弹/交付/提交；候选内部量程230px，禁GPS时用合法滤波状态缓存扫描。完成检查为实际候选事实图全边闭合，30步后flush并重检；不要求全源ACK，不冻结整个建图/布弹链。保留原硬截止与存活机兜底，提交仍用原A二值输出。 |

该闭合条件不是沙盘4px精确墙段证书的数学等价物：噪声假墙可能造成误闭合，不可称物理完整或全源confirmed。原BoundaryReactive的147初筛均改善且满弹，但都靠硬截止；当前默认用下述完成容差和完整粗图交换，已在三图正常提交。噪声观测仍不等价于物理完整性。旧中央指令、CandidatePlanner/MPC/TeamBehavior/联合ACK不进入当前控制链。

## 独立候选：闭合事件修复与处置站禁投区

`boundary_delivery_drone.py::BoundaryDeliveryDrone`使用`boundary_completion.py`的事件闭合检查和有界历史位置交付：每次建图/接收后、控制分支前重查，开放立即清零稳定计时；历史位置可在300步内用于运动，不延长其原时间、不参与90步新鲜候选选举，已到或过期线索不重复追逐。它不删边债、不放宽闭合条件，不能解决实体墙内假FREE造成的伪前沿。

`station_zone_drone.py::StationZoneDrone`只将`station_visibility.py`的处置站直视禁区接到布弹候选/活动任务/实际脉冲位置。禁区由当前DISPOSAL_CENTER语义产生的state3边界及已知畅通直线决定；UNKNOWN/WALL与角点障碍阻挡，没有固定半径或稀疏角度空隙。禁区仍可通航，不写入事实地图、不改变探索/提交；保留原ContactBudget与库存确认。若未来state3扩展到其他实体，须先拆分站区类别，不能继续把所有state3当处置站。

BoundaryDeliveryDrone仍独立；StationZoneMixin已按用户明确要求接入StationScheduledDrone禁区基线（当前默认在其上继续修复），原StationZoneDrone保留严格边界对照。此前严格版本禁区147变化−3.90/+0.02/+4.18；本轮对当前低门槛版本变化−8.59/−3.54/+0.77，放弹8/10/10，难度pending，不能宣称已验证难度收益。证书层需另行解决准确边证据与噪声伪自由问题，不能以删除小边界或静默超时冒充完整。检查入口为`station_zone_checks`、`station_scheduled_checks`和`boundary_completion_checks`，实际结果见本机会话记录。

## 当前采用：观测门槛与完整粗图交换

框架`Communicator`与`Playground._transmit_messages`不设字节/分块配额；上文32KiB、6tile和4步准备都是我方协议选择。官方仍执行每步一消息、严格180px范围、禁通信区和逐跳投递延迟，完整单跳广播不等于全队瞬时收齐。

`observed_finish_drone.py::ObservedFinishDrone`用独立完成视图接受16px观测障碍带与≤4格、宽高≤16px未知孤点，从≥18px安全FREE域检查未知，保留40px开口反例。更新后立即重置开放计时，连续30步和flush后复检；它不改事实、导航或布弹图，也不宣称严格物理完整性。

`full_exchange_drone.py::FullExchangeDrone`保留原严格完成条件，`ObservedFinishFullExchangeDrone`组合以上完成容差。`components/full_exchange.py::FullExchangeWire`使用新`boundary-full-coarse-v1`外壳，每次广播包含完整的已持有8px四态事实/原时间/来源/语义版本以及所有已持有的原来源平面；内部原生库存、炸弹和意图报文保留。tuple/bytes稳定快照在实际框架链路投递，接收方先校验全平面，再按原LWW与原来源版本融合；重复既不增加known，也不增加本地概率证据。无旧32KiB外壳限额，不发送逐像素提交图。完整内容哈希去重与独立来源压缩缓存只省计算，每包仍有完整数据；接收回执只说明该发送者的该份快照处理完毕。

`low_observation_drone.py::LowObservationFullExchangeDrone`再将每实例的WALL/FREE证据门槛降为0.90/−0.35，与单样本证据相同，最初未知格从2次墙/3次自由改为1次合法接受观测入图。概率图及原来源账本使用同一门槛，保留限频去相关、累积矛盾、语义保护、射线停止；边界与ContactBudget自动使用新事实，布弹脉冲/库存确认接口不改。这会提高噪声误分类风险，不能把单样本入图称为准确证书。

`scheduled_full_exchange_drone.py::ScheduledLowObservationDrone`保留单样本候选的全部数据与判据，只恢复原默认4步准备节奏，每个非idle包仍含完整粗图；消息收集只消费已准备的不可变包，避免重复编码。可能错过仅持续1步的接触，不声称发送就是ACK。

ScheduledLowObservationDrone是当前FreeSiteTaskDrone通过StationScheduledDrone继承的建图/运动/提交基线，其余为独立因子对照：只放宽容差三图仍硬截止；逐步全量编码存在CPU负担与Map07回退。未加禁区的4步完整交换＋单样本＋完成容差三图均正常提交，已知80分小计65.32/64.56/61.14，步数1556/3072/3588，均满10弹。检查入口`observed_exchange_checks`、`low_observation_checks`、`scheduled_exchange_checks`；三图实际分数与结束原因见本机会话记录。

## 历史中央大脑控制接口

| 模块 | 职责及控制边界 |
|---|---|
| `central_brain.py::CentralBrain` | 只在D0创建。从一个已收状态快照和D0已融合地图建立临时导航视图，统一选阶段目标，为每机生成路径、速度、持续时间；先复用一次已下令动作的固定前缀预测，再对共同生效时刻之后的18步做2轮有界联合坐标搜索。缓存可达投影，只为入选目标重建路线。整个组合使用181条实际雷达角/半格采样及预测机身角，先遇UNKNOWN或已知障碍停止预测可见范围，新增潜力按地图格bitset求并集。 |
| `central_protocol.py::BrainProtocol` | 各机只报告原始时刻位姿/速度/雷达与执行反馈及原布弹任务；D0下发明确orders，12步决策，五机统一在生成后16步生效，32步执行租期。待生效指令不覆盖当前仍有效指令，保留有限时间队列并记录迟到。通过原生无线多跳转发，不等待全员ACK才执行，不让各机另选目标。原冻结/来源确认方法继承不改。 |
| `central_protocol.py::BrainExecutor` | 执行中央参考，保留连续速度与转向平滑。临时投影实时碰撞风险和预测通信断连，风险解除即恢复有效中央参考；安全层不生成探索或回群目标。记录接管/释放、原因、持续时长和执行反馈。 |
| `central_protocol.py::ExecutionState` | 被动保存当前中央目标和日志计数，无候选生成、BFS、回群或独立恢复选向。 |
| `central_brain_drone.py` | 编排唯一运动输出。继承原建图、布弹、截止方法；不调用旧control、CandidatePlanner.candidates、TeamBehavior或MPC。 |

“同一快照”指决策开始时已收到的最新消息，保留各源观测时间；不代表能读取五机同时的真实状态。位置最多外推8步，新鲜窗口16步。每步按动态250px通信图安全判断，无固定父边或全员两两直连要求。预测通信裕量226px，安全反馈阈值238px；实测连通另由评测器记录，不把预测当无限期保证。

旧CandidatePlanner、联合ACK屏障、局部探索与回群从新控制链删除；源码作为冻结对照保留，不能混编新旧机群。中央短期无可行运动时记录冲突，候选包含中央收窄方案；持续无进展反馈触发中央改向，不启动第二套局部策略。点云/假设和正常/绝对截止仍使用原规则，本轮未调整。

## 点云及上一版联合执行接口（历史控制对照）

| 模块 | 输入 → 输出与边界 |
|---|---|
| `trajectory_cloud.py` | 合法测得的实际经过位置/收到的原始轨迹点 → 永久稀疏点云、空间去重、独立可撤销局部墙假设；不存逐格持久覆盖状态，不修改事实地图。临时四邻接距离查询受WALL/NON_WALL_OBSTACLE阻断，以面积和跨度判定空洞。 |
| `continuous_tracking.py::TrackingPoseFilter` | GPS/罗盘、上一实际命令和测得速度 → 当前因果状态；不再由LiDAR min<32触发60倍速度过程sigma。原F1扫描缓冲/平滑和入图调用保持。 |
| `continuous_tracking.py::ContinuousExecutor` | 唯一参考路径、风险约束和已确认树边 → 唯一forward/lateral/rotation；连续速度跟踪、推力变化/转向变化限制、路径与无航点/无进展反馈均在此执行。 |
| `swarm_planning.py` | 每机最多4条可执行候选/预测 → 至多1024个联合组合；先检查碰撞、逐预测步通信图连通，再比较新增区域并集；收益相差不超过2个查询块时比较路径成本、目标变化，仅在两者也相同时比较预测推进。D0提出联合方向/分配，其他节点可走不同分支。 |
| `swarm_protocol.py` | 真实收到的本源时间快照 → 有限消息多跳传播、联合计划ACK/commit、动态最小树、点云序列和完整原始地图内容摘要确认。外层`swarm-motion-v1`包裹原`team-v2`，总包≤32KiB；不广播全分辨率地图。 |
| `swarm_trajectory_drone.py` | 编排以上接口、原布弹producer与脉冲确认；无孔洞候选→停止扩张/冻结→实际融合确认→固定二值快照提交。保留步数/墙钟兜底，正常用已收局部信息选择提交者。 |

真实点位置来自合法滤波测量，绝非真值接口或预测位置。16px采样、120px支撑、8100px²/120px显著空洞阈值来自三图回放尺度校准，均可在`CloudParameters`配置。假设点仅解释绑定局部块，三面包围不直接把整片未知区域标为覆盖。`HoleAnalyzer`的栅格结果只是每次从点和当前事实重新生成的临时几何查询。

联合预测对齐本源报告与候选生成时间；48步缓冲覆盖最多16步中继延迟、12步候选生成间隔和18步联合预测窗口。候选坐标线传量化误差≤0.008px，计入远小于24px的规划余量。执行器将通信树边作为同一参考速度的约束，不叠加虚拟力；物理噪声、有限预测、感知障碍和通信延迟意味着仍需报告实测连通，不能宣称数学上的永远连通保证。临时暂停/中继不会丢弃已有探索意图。

候选收益是沿已给定路径与终点可见区域的未来潜力，多个无人机使用同一24px查询坐标系求并集；不是18步内已经完成的观测。预测点和收益不进入真实轨迹点云，也不用于提前获得截止覆盖。空间去重永久保留首先收到的点，各机接收顺序不同可能保留不同的代表点；序列融合摘要确认原始观测记录收齐，不保证稀疏代表点逐点相同。正常截止还要求各机分别确认没有显著空洞。收益接近时优先低成本可能选择等待；当前仍需通过等待时长与实际推进判断其效率，不以平滑或连通代替探索验收。

## 旧动态图协同接口（独立对照）

`topology_exploration_drone.py::TopologyExplorationDrone`通过`with_marginal_exploration(..., coordinator_class=GraphCoordinator)`替换探索协调器。复用函数不传coordinator_class时使用原MarginalCoordinator；当时默认切换到上述联合规划链；当前入口以上文为准。

2026-10-28按用户明确要求启用该版本。首轮五图未保持地图探索成绩，任务级协调也未达到全队持续连通；启用不等于通过性能验收。接口与记录机制可供后续诊断，不能将预测可行或有限融合等待视为连通、信息到齐的保证。

| 模块 | 输入 → 输出 |
|---|---|
| `dynamic_topology.py::DynamicTopology` | 原Frontier候选、BFS树、已知安全路径及已收位姿 → 压缩通道/分支/历史/Frontier节点、带真实路径成本的边、图最短路及Voronoi所有权 |
| `topology_exploration.py::GraphCoordinator` | 图成本、未知区域观测潜力、实际任务租约 → 新任务的词典序选择；已有任务沿用原保持机制 |
| `connectivity_tasks.py::ConnectionTasks` | 本机测量、原始时间戳的已收状态、原R2动作库及free_step预测 → 有界连接调整NavigationTask；不输出控制力 |
| `connectivity_tasks.py::ConnectivityArbiter` | 原Mission结果＋连接任务 → 保留具体布弹执行、连接调整先于普通Frontier；MPC及安全仲裁不变 |
| `topology_sync.py` | 原source/tile逐格版本 → 有限提交快照要求及实际融合确认；保留S1硬截止；仅将交付预报限制在实际墙钟预算内 |

通信规划初版采用220px安全距离、6步协调检查；实际250px连通率只由离线评测计算。在线仅使用本机测量及实际收到、保留原时间的消息，不读取队友真实位置。图在原Frontier搜索事件上构建，不逐控制周期重建；直线跨边也必须通过已知FREE安全检查。任务所有权来自图路径成本；同一未知观测区域合并为工作项，并将未承诺工作分给空闲可达工人，不永久固定链条或领地。

沿用既有claims容器承载小型位置/任务/连接请求快照，地图编码、原tile转发、SourceSupport、回执及32KiB上限不变；各机状态独立。连接任务有36步活动预算，连续支持有72步预算和恢复探索阶段，无可行已知安全调整时明确记录失败原因。提交等待冻结逐格版本向量，最长48步且不越过原S1硬边界，不将来源最大版本号当作完整融合证明。

下表保留旧BaselineV2组件入口，供理解继承链；当前F1地图输入、来源通信、MPC和S1以BaselineV3组合为准。

| 关注点 | 当前有效入口 |
|---|---|
| 建图 | `probability_mapping.py::ProbabilityMapping` → `FourStateMapping`；exp001倍率1.0 |
| 导航 | 原Frontier/BFS/Motion＋`wall_review.py`私有反证放行／重检查＋`regional_guidance.py`有界软引导 |
| Mission及协同 | `mission_manager.py`、`mission_navigation.py`、`mission_handoff.py`、`local_cycle.py` |
| 地图/意图通信 | `FairMapRadio` → `FourStateRadio`；`placement_intents.py` |
| 布弹与物理确认 | `opportunity_portfolio.py`、`geometric_placement.py`；`BombDeployment`仍为物理执行器 |
| 收尾与提交 | `adaptive_submission.py`；绝对Known≥97%、有界延后和实际截止；`submission_output.py`固定A输出 |

四态值为0未知、1自由、2计分墙、3非墙障碍；事实地图只有1可导航，只有2进入布弹墙体收益。B组只在实时LiDAR反证支持下，短时将弱WALL放入私有导航视图；事实地图和通信状态仍由原概率／语义更新逻辑管理，NON_WALL_OBSTACLE始终阻挡导航。最终提交集合单独由WALL经A组6px膨胀、公开边框恢复及非墙排除生成，不反写四态状态。团队地图块保留four-state-v1语义版本，不发送概率和、不将重复中继算新证据。替换建图时应继承当前四态接口，不能用队友三态完整mapping.py直接覆盖。

正式评分：`.venv/bin/python -B -m swarm_rescue.solutions.baseline_validation --map Map04 --seed 2026101801 --output local_artifacts/review`。贡献、正式成绩及环境要求见根README。

区域层只组织探索潜力，块边界不是领地或布弹边界。H1/H2的私有假说不写入地图、不传播为WALL、不进入最终布弹收益或资源等待分支；最终放弹继续按真实已知WALL的全局残差覆盖并集评价。区域加分仅用于前16个、与最佳探索评分差≤48的候选，上限40；无库存时不介入。静态删墙、自适应错误反馈和精细贴墙接近均未集成。

来源：exp001单机log-odds主体参考队友mapping-ray-update提取适配；墙体价值／覆盖去重借鉴mapping-exploration，局部两弹集合评价为项目内适配实现。Frontier、Mission、BFS、Motion、通信、提交和本轮证据复核／区域适配由现有Fused控制栈实现，不使用队友完整POMCP/Pareto控制器。

---

## 旧反应式组件接口（保留参考）

此处历史版本入口为 `my_drone_eval.py` → `SwarmTrajectoryDrone`；以下只描述历史反应式组件，不能作为当前默认策略说明。`CooperativePlaceDrone`保留为地图/布弹继承依赖。新执行器和点云组件各机独立实例化，没有跨无人机共享地图。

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
