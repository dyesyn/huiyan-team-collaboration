# 慧眼小组合作

比赛红方算法的小组私有开发仓库。每人使用独立的本地副本，在自己的功能分支开发，通过 Pull Request（PR）合入稳定主线 `main`。

**接手项目或开始新会话，首先阅读 [AGENTS.md](AGENTS.md)**，再按其中的链接查阅 Git、组件和比赛接口文档。它集中说明修改边界、本地产物存放、自动化助手的提交审批及旧指南的适用范围。

当前默认入口：`src/swarm_rescue/solutions/my_drone_eval.py` → `FreeSiteTaskDrone`（2026-11-14完成禁区候选与任务一致性修复后采用）。保留每机四态FREE→UNKNOWN原始边债，推进任务使用与操作性完成判据一致的有效未知视图；60步路线寿命、途中15步检查、到达3步重选，邻机认领/失败访问只加代价。F1/TrackingPoseFilter、连续安全执行、ContactBudget意图/脉冲/库存确认和A输出保留，雷达适配230px，禁GPS区使用合法滤波估计。普通未知格的WALL/FREE证据门槛降为单次合法接受样本0.90/−0.35；仍保留限频去相关、累积相反证据迟滞及非墙语义保护。调用接口见[组件说明](src/swarm_rescue/solutions/components/README.md)。

当前默认继承StationScheduledDrone并保留处置站直视禁投：已观测state3沿已知通路可见即禁投，UNKNOWN/WALL/角点阻挡，无固定半径，只拦布弹、不阻通航。投放中心还必须是事实FREE，不能把forbidden=False误当作可投。明确的预计中心（实测墙面退18px）统一候选、收益和机会历史；实际脉冲前重查当前位置。先检查可投性，再按粗格去重和排序；失效/已覆盖高值历史可清理，不采样不可用的人造0。每项布弹任务有旅行/接触/活动/到期边界，不再用无效任务永久耗尽整机6次/300步机会。

空间任务进展与路径重规划版本分离，避免15步换路径清空24步停滞历史。正常提交对实际收到的新鲜在途布弹承诺最多等160步，硬截止直接放行，不等全队库存或ACK。未采用额外可信域或墙内几何假设，原始四态与16px操作性完成容差不变。

同seed2026111201、五机×两弹competition：禁区基线147已知80分56.73/61.02/61.91 → 修复62.02/64.69/63.59，步1734/3450/4439 → 1472/2922/3548，放弹8/10/10 → 10/10/10，三图均正常完成、动作合法、无人移除。难度20分pending，本轮未实测难度提升；仅三图单种子，时间分仍未达沙盘80分目标。详细报告与未决事项见本机local_artifacts/SESSION_STATE.md。

每4步准备一次完整8px粗图事实＋全部已持有原来源平面的不可变快照，真实180px范围/禁区/投递时序由框架执行。旧6tile和32KiB是我方配额，完整外壳已解除；一次非idle广播可交付准备时的全部持有内容，多跳仍需逐跳、离散后新观测仍需再接触，不把发送当ACK。收集消息不额外重编码，不保证仅维持1步的接触。布弹任务仍持有至完成或有界退出，不整体冻结建图/布弹。

历史策略作为独立对照或继承依赖；本轮冻结发布保留当前入口所需源码和相关检查，本机其它研究原位保留。中央指令、旧CandidatePlanner/MPC/TeamBehavior、联合ACK屏障不进入当前控制链。正常提交使用当前已收局部信息选出的候选，单独的完成视图容忍16px观测障碍带及≤4格、宽高≤16px未知孤点，至少64个安全FREE格；连续30步后flush复检通过才提交。该视图不改导航/布弹事实，不能称精确物理完整性证明或全员数据齐全。保留原93%步数/90%墙钟硬兜底和A组公开边框＋6px膨胀＋非墙排除输出。

未加禁区的上一轮同种子五机×两弹competition初筛：Map01/04/07已知80分小计61.41/55.26/53.15 → 65.32/64.56/61.14，提交步数1860/4650/5022 → 1556/3072/3588，三图均满10弹且经正常完成路径提交；布局难度20分pending。仅本轮单种子三图证据，噪声误判、更多地图与最终全队交付仍需后续验证。本机详细产物见`local_artifacts/SESSION_STATE.md`，第三方依赖见根`req.txt`。

2026-10-28已同步用户提供的新版官方运行框架，包括语义距离噪声、仿真步碰撞冷却、阵亡机生命周期、处置区放弹限制和收尾墙钟核算，并引入Map07及新版Map04。官方实现保持原样。Map04几何与运行规则已变化，旧框架成绩只作历史参考；新对照必须固定框架版本、地图、种子、机数、库存及录制设置。更新后的接口和打包说明见[队伍开发指南](doc/participants/02-队伍开发指南.md)及[提交检查与打包](doc/participants/03-提交检查与打包.md)。


## 2026-11-09 官方复赛环境更新

已同步官方新版框架及 Map06、Map07t4、Map08、Map09 与地图资源。默认红/蓝评测计划改为 Map06、两回合，并启用 `NO_COM_ZONE` 和 `NO_GPS_ZONE`；实际区域是否生成取决于地图实现。GPS禁区同时禁用GPS和指南针，通信禁区禁用通信设备，离区后按框架重新启用。

官方参数变为：激光230px、语义130px、通信半径180px、初始健康25；红蓝时间满分阈值默认改为仿真步数上限的30%。评分采用共享 `time_score_fraction`；入口解析支持工厂函数优先、`MyDroneEval`类后备，提交入口必须位于zip根目录。具体规则见[官方复赛调整说明](doc/复赛调整说明.md)。

2026-11-09此次环境同步时保留了当时的 `CentralBrainDrone`、队伍信息、依赖与已有研究，尚未适配旧算法量程/通信/健康阈值或禁区。当前默认及后续适配以上文为准；旧框架成绩和此前RL估时不构成新环境性能保证。

## 成员加入

向仓库所有者 dyesyn 提供 **GitHub 用户名或个人主页链接**。真实姓名、显示昵称或 README 中的成员名单不能代替仓库授权。

所有者在仓库 `Settings → Collaborators → Add people` 邀请对应账号；成员接受邀请后，才能访问私有仓库、拉取代码、推送自己的分支和提交 PR。成员还需在自己的电脑完成 GitHub HTTPS 或 SSH 登录。

`git config user.name/user.email` 只设置提交署名；`CODEOWNERS` 只描述审阅负责人，都不会授予仓库访问权限。

## 分工与修改范围

以下文件路径均相对于 `src/swarm_rescue/solutions/`：

| 课题 | 主要修改入口 |
|---|---|
| 雷达探索／感知建图 | `components/probability_mapping.py::ProbabilityMapping`；保留四态、原始exp001累积倍率1.0 |
| 布弹策略 | `components/opportunity_portfolio.py`、`fused_v11_place_drone.py`；`BombDeployment`负责脉冲触发及库存确认 |
| 控制规划 | `components/observed_finish.py::ObservedFinishPlanner`（继承BoundaryPlanner）；`continuous_tracking.py::ContinuousExecutor`负责执行/安全 |
| 通信与集成（dyesyn） | `BoundaryProtocol`、`components/full_exchange.py::FullExchangeWire`及`ScheduledFullExchangeWire`、`scheduled_full_exchange_drone.py`、默认入口与共享参数 |

组件的输入、输出和替换约定见 [组件说明](src/swarm_rescue/solutions/components/README.md)。

- 算法改动限定在 `src/swarm_rescue/solutions/`；新增算法依赖写根目录 `req.txt`。
- 协作说明和检查规则可维护在 `AGENTS.md`、`README.md`、`GIT_QUICKSTART.md`、`.gitignore`、`.github/`，这不属于比赛算法修改。
- 框架、地图、官方配置和评分逻辑保留原样；只使用合法测量及收到的消息，不使用真值或队友对象的真实位置。
- 修改共享参数、地图编码、消息格式、主入口或其他课题接口前，先与对应成员确认。
- 仓库包含完整运行代码、官方地图/配置/资源、检查工具和必要开发资料。测试结果、汇报、临时配置放在 `local_artifacts/<任务名>/` 或 `results_swarm_rescue/<任务名>/`，不提交；官方 `config/` 不存放临时配置。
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

使用自动化助手时，先让其完成本地修改和验证，再由用户明确同意本次成果的提交、推送；目标必须是功能分支。合并到 `main` 需另外明确授权，开发或测试请求本身不代表发布授权。

## 检查与合并

批量正式复检使用统一入口；默认5机×2弹、competition、沿用官方计划的通信/GPS禁区、串行独立进程、无录制。`--solution`可选solutions内的文件或模块，多个类时加`:ClassName`；省略时使用当前默认`my_drone_eval.py`。`--maps all`会读取launcher当前支持的全部地图（含Map07t4），每图重置同一种子。

```bash
# 全地图同种子；自动生成独立结果目录，不覆盖历史
.venv/bin/python -B -m swarm_rescue.solutions.batch_validation --maps all --seed 2026111201

# 指定版本、地图和种子
.venv/bin/python -B -m swarm_rescue.solutions.batch_validation \
  --solution free_site_task_drone.py:FreeSiteTaskDrone \
  --maps Map01 Map04 Map07t4 --seed 42

# 仅查看地图/版本列表或运行计划，无需图形环境
.venv/bin/python -B -m swarm_rescue.solutions.batch_validation --list
.venv/bin/python -B -m swarm_rescue.solutions.batch_validation --maps all --dry-run
```

输出默认位于`local_artifacts/batch_validation/<时间>/`，也可用`--output local_artifacts/<新的实验目录>`。每图保存配置、`scores.json`、`evaluation.log`及官方地图/放弹产物，逐图更新`SCORES.md`、`summary.csv`、`summary.json`；`manifest.json`记录版本哈希、参数和解释器/依赖版本。失败后继续下一图并返回非零退出码，失败缺失分数留空，布局难度20分始终标pending，展示的80分小计不等于完整总分。默认通过`xvfb-run`提供显示；已有显示可传`--display current`。工具不修改算法或官方配置；每图进程超时默认900秒，可用`--timeout`调整，Ctrl-C或SIGTERM会停止当前子进程并保存已完成汇总。正式运行期间保持源码/地图/配置不变，检测到变化的回合标为失败。可用`--drones`/`--bombs`调整实验机数/每机库存；competition表示引擎模式，跨版本比较时仍须固定这些参数。工具检查：`.venv/bin/python -B -m swarm_rescue.solutions.batch_validation_checks`。

```bash
.venv/bin/python -B -m swarm_rescue.solutions.component_checks
.venv/bin/python -B -m swarm_rescue.solutions.team_checks
.venv/bin/python -B -m swarm_rescue.solutions.planner_checks
.venv/bin/python -B -m swarm_rescue.solutions.baseline_contract_checks
.venv/bin/python -B -m swarm_rescue.solutions.integration_checks
.venv/bin/python -B -m swarm_rescue.solutions.batch_validation_checks
.venv/bin/python -B scripts/check_submission.py

# 默认算法，Map01 一轮，5机，正式竞赛模式
.venv/bin/python -B -m swarm_rescue.solutions.baseline_validation --map Map01 --seed 2026101801 --output results_swarm_rescue/local_validation
```

组件检查无需图形环境；整轮评测需要可用的显示服务，`headless` 不等于无需图形依赖。成绩对比使用相同地图、种子、机数和评测模式；布局难度 pending 时不把占位 0 当成有效分数。静态检查可能提示独立离线绘图工具的 `imshow`，这些工具不进入正式控制入口。提交包应只包含当前入口的依赖闭包、队伍信息及req.txt，不能把测试历史和整个工作区一并压缩。`BaselineV1Drone`及历史源码保留用于回退，正式入口始终只有一个。

在 GitHub 发起自己的分支 → `main` 的 PR。说明修改内容、接口影响、验证结果；涉及算法行为变化时附分项成绩、实际放弹数、结束原因和控制耗时。完整本地结果不随代码提交。

`main` 由 dyesyn 审阅并使用 Squash merge 合入。成员只推自己的功能分支，不直接推主线、不强推。当前私有仓库没有平台强制的分支保护，这些是小组共同遵守的约定；GitHub 自动检查会报告违规变更或测试失败，但不会单独阻止所有主线写入。

PR 合并后，所有人更新本地主线；下个任务从最新主线建立新分支。
