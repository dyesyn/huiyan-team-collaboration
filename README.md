# 慧眼小组合作

比赛红方算法的小组私有开发仓库。每人使用独立的本地副本，在自己的功能分支开发，通过 Pull Request（PR）合入稳定主线 `main`。

当前入口：`src/swarm_rescue/solutions/my_drone_eval.py` → `CooperativePlaceDrone`。默认使用粗栅格建图、反馈限速与左右收益避障、轨迹记忆、随遇通信补传、有限合群、同向疏开和沿途基础布弹。扫墙合作与小墙岛过滤默认关闭。

## 成员加入

向仓库所有者 dyesyn 提供 **GitHub 用户名或个人主页链接**。真实姓名、显示昵称或 README 中的成员名单不能代替仓库授权。

所有者在仓库 `Settings → Collaborators → Add people` 邀请对应账号；成员接受邀请后，才能访问私有仓库、拉取代码、推送自己的分支和提交 PR。成员还需在自己的电脑完成 GitHub HTTPS 或 SSH 登录。

`git config user.name/user.email` 只设置提交署名；`CODEOWNERS` 只描述审阅负责人，都不会授予仓库访问权限。

## 分工与修改范围

以下文件路径均相对于 `src/swarm_rescue/solutions/`：

| 课题 | 主要修改入口 |
|---|---|
| 雷达探索／感知建图 | `components/mapping.py::RadarMapping`；独立观测证据在 `team_evidence.py` |
| 布弹策略 | `components/placement.py::AlongRoutePlacement`；`BombDeployment` 负责脉冲触发及库存确认 |
| 控制规划 | `experiment_motion.py::Motion`、`team_behavior.py::TeamBehavior` |
| 通信与集成（dyesyn） | `team_radio.py`、`cooperative_place_drone.py`、`components/submission.py`、默认入口与共享参数 |

组件的输入、输出和替换约定见 [组件说明](src/swarm_rescue/solutions/components/README.md)。

- 算法改动限定在 `src/swarm_rescue/solutions/`；新增算法依赖写根目录 `req.txt`。
- 协作说明和检查规则可维护在 `README.md`、`.gitignore`、`.github/`，这不属于比赛算法修改。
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

每个任务单独建分支，例如 `feature/mapping-ray-update`、`feature/placement-site-rule`、`feature/control-exploration`。以下以建图任务为例：

```bash
git status
git switch main
git pull --ff-only origin main
git switch -c feature/mapping-ray-update

# 修改、检查通过后，只暂存本次相关文件
git add src/swarm_rescue/solutions/components/mapping.py
git diff --cached
git commit -m "mapping: improve ray observations"
git push -u origin feature/mapping-ray-update
```

切换分支前先提交或保存未完成修改。后续在同一分支提交后直接 `git push`；不要多人同时写同一个远程工作分支。

开发中同步最新主线，在自己的工作分支执行：

```bash
git fetch origin
git merge origin/main
```

遇到冲突时确认双方意图，修改冲突文件，再 `git add 文件`、`git commit`、运行检查并 `git push`；无法继续时用 `git merge --abort` 退出本次合并。优先通过主线取得队友已合并的代码，需要依赖队友未合并分支时先约定接口和合并顺序。

## 检查与合并

```bash
.venv/bin/python -B -m swarm_rescue.solutions.component_checks
.venv/bin/python -B -m swarm_rescue.solutions.team_checks
.venv/bin/python -B scripts/check_submission.py

# 默认算法，Map01 一轮，5机，正式竞赛模式
.venv/bin/python -B -m swarm_rescue.solutions.team_validation --variant team --maps Map01 --trials 1 --drones 5 --output results_swarm_rescue/local_validation
```

组件检查无需图形环境；整轮评测需要可用的显示服务，`headless` 不等于无需图形依赖。成绩对比使用相同地图、种子、机数和评测模式；布局难度 pending 时不把占位 0 当成有效分数。静态检查可能提示独立离线绘图工具的 `imshow`，这些工具不进入正式控制入口。

在 GitHub 发起自己的分支 → `main` 的 PR。说明修改内容、接口影响、验证结果；涉及算法行为变化时附分项成绩、实际放弹数、结束原因和控制耗时。完整本地结果不随代码提交。

`main` 由 dyesyn 审阅并使用 Squash merge 合入。成员只推自己的功能分支，不直接推主线、不强推。当前私有仓库没有平台强制的分支保护，这些是小组共同遵守的约定；GitHub 自动检查会报告违规变更或测试失败，但不会单独阻止所有主线写入。

PR 合并后，下个任务从最新主线开始：

```bash
git switch main
git pull --ff-only origin main
git switch -c feature/mapping-next-task
```
