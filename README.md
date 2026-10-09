# 慧眼小组合作

红方无人机探索与布弹算法的共同开发仓库。目标远端为 `dyesyn/huiyan-team-collaboration`（私有），稳定主线为 `main`。GitHub 仓库名只支持 ASCII，中文组名保留在本说明与仓库描述中。

当前默认入口为 `src/swarm_rescue/solutions/my_drone_eval.py` → `CooperativePlaceDrone`。算法采用三态粗栅格、惯性巡航与反馈限速、左右未知区域收益避障、轨迹记忆、随遇地图补传、有限合群、条件性同向疏开，以及沿途基础布弹。前后扫墙、两侧扫墙和小墙岛过滤仍默认关闭。本次模块拆分不调整参数或算法规则。

官方说明保留在 [README_OFFICIAL.md](README_OFFICIAL.md)，安装细节见 [INSTALL.md](INSTALL.md)。比赛接口与约束见 [红方接口调用规范.md](红方接口调用规范.md) 和 [红方代码调试指南.md](红方代码调试指南.md)。

## 上传哪些文件

| 推到 GitHub | 用途 |
|---|---|
| `src/` | 完整框架及当前算法，保证队友 clone 后可以安装运行；框架只作为运行依赖，不允许算法研究改动 |
| `config/`、`map_data/`、`img/` | 官方配置、地图和资源，保留原样 |
| `pyproject.toml`、`req.txt`、`LICENSE`、`MANIFEST.in` | 安装依赖和原许可证；新增算法依赖只写 `req.txt` |
| `scripts/`、`tests/`、`examples/`、`doc/`、根目录运行脚本 | 官方运行、检查与参考资料 |
| 根目录 README、官方 README、接口规范、调试指南 | 团队协作和比赛必读资料 |
| `.gitignore`、`.github/` | 忽略规则、PR 模板、模块负责人和自动检查 |

| 不推到 GitHub | 本地用途 |
|---|---|
| `local_artifacts/` | 汇报文档、成绩/图像/轨迹、测试历史、旧交接包、重构前快照、本机 GitHub 工具 |
| `swarm-eod-main/` | 你新增的官方空白备用存档，内容保持原样 |
| `results_swarm_rescue`、`sandbox`、`teammate_baseline` | 已归档到 `local_artifacts/`，原路径是兼容软链接并被忽略 |
| `solutions/EXPERIMENT_V1.md`、`solutions/EXPERIMENT_V2.md`、`项目理解与初步思路.md` | 历史说明已归档；原路径保留为被忽略的软链接 |
| `.venv/`、缓存、`*.egg-info`、IDE 设置、构建输出 | 各机重建，不共享本地环境 |
| `.env*`、密钥、`.aws/`、`.codex/`、`.agents/` | 本机凭据与工具状态 |

本地结果默认仍可写 `results_swarm_rescue/`；在新 clone 中它可以是普通目录，同样会被忽略。不要用 `git add -f` 提交被忽略的历史或备用存档。

## 各自修改哪里

| 课题 | 日常工作分支示例 | 主要文件与类 |
|---|---|---|
| 雷达探索／感知建图 | `feature/mapping-ray-update` | `solutions/components/mapping.py::RadarMapping`，必要时 `team_evidence.py` |
| 布弹策略 | `feature/placement-site-rule` | `solutions/components/placement.py::AlongRoutePlacement`；执行状态机 `BombDeployment` 负责脉冲和库存确认 |
| 控制规划（dyesyn） | `feature/control-exploration` | `experiment_motion.py::Motion`、`team_behavior.py::TeamBehavior` |
| 通信及集成（dyesyn） | `feature/radio-history` | `team_radio.py`、`cooperative_place_drone.py`、`components/submission.py`、默认入口 |

详细接口见 [组件说明](src/swarm_rescue/solutions/components/README.md)。建图类继承原粗栅格存储，默认沿用原射线算法；布弹策略与脉冲执行分开。每架机都有自己的组件实例，交换仍经过真实通信接口。

算法改动只能在 `src/swarm_rescue/solutions/`；依赖可改根目录 `req.txt`。不得改框架、地图、官方配置或评分逻辑，不用真值或队友对象读取位置。临时配置与完整测试结果放入被忽略的本地目录。共享参数、地图编码、通信格式、主入口需提前商量，避免分别修改后无法合并。

## 第一次获取和安装

仓库创建并获得访问权限后：

```bash
git clone https://github.com/dyesyn/huiyan-team-collaboration.git
cd huiyan-team-collaboration
python3.11 -m venv .venv
.venv/bin/python -m pip install -e .
.venv/bin/python -m pip install -r req.txt
```

本机已有验证过的 `.venv`，继续使用，不重建。运行和测试均明确使用 `.venv/bin/python`。新环境还需要官方安装指南里的系统图形依赖；无窗口评测仍需要可用的显示服务。

每个人只在自己的 clone 配置提交身份：

```bash
git config user.name "你的名字或GitHub用户名"
git config user.email "GitHub设置中显示的提交邮箱或noreply邮箱"
```

HTTPS 的私有仓库需要已登录的 GitHub CLI／凭据管理器，也可以使用 SSH 地址 `git@github.com:dyesyn/huiyan-team-collaboration.git` 和已配置的 SSH 公钥。不要把密码、Token 或私钥写入仓库，也不需要在聊天中发送它们。

## 新任务：拉主线、建分支、提交并推送

先确认 `git status` 干净；有未完成修改时先在自己的分支提交，或用 `git stash push -u -m "临时保存"` 保存，切回后 `git stash pop` 恢复。

```bash
git switch main
git pull --ff-only origin main
git switch -c feature/mapping-ray-update

# 修改完成后运行下方检查，随后只暂存自己的文件
git add src/swarm_rescue/solutions/components/mapping.py
git diff --cached
git commit -m "mapping: improve ray observations"
git push -u origin feature/mapping-ray-update
```

布弹和控制任务换成各自的分支名与文件。后续同一分支提交后直接 `git push`。每个具体任务单独建分支，不让三个人在同一个远程工作分支同时写。

## 工作分支同步最新主线

已有自己的工作分支时，不必切回主线才能同步：

```bash
git fetch origin
git merge origin/main
```

有冲突时编辑标记处，确认双方意图，运行检查，然后：

```bash
git add 发生冲突的文件
git commit
# 如果暂时无法处理，可以 git merge --abort 退出这次合并
git push
```

直接拿到队友尚未合入主线的代码：

```bash
git fetch origin
git merge origin/feature/placement-site-rule
```

优先等队友 PR 合入 `main` 后再同步，避免互相合分支造成难以追踪的依赖。不默认使用 rebase 或强推。

## PR、主线合并与验收

在 GitHub 创建 Pull Request，选择自己的分支 → `main`。说明修改内容、涉及的接口、测试环境与结果。自动检查验证变更范围、组件/通信回归及提交格式；物理评测由本地完成，在 PR 中填写分项成绩、放弹数、结束原因和耗时。不把整套本地历史推到仓库。

`main` 由 dyesyn 审阅并在 GitHub 使用 Squash merge 合入；队友不直接推主线，不强推，不改其他课题的接口而不通知。两位队友账号确认后，再更新 `.github/CODEOWNERS` 并发送邀请。

如账户方案支持，给 `main` 设置分支保护：Require pull request、至少 1 个审批、通过 `checks` 检查、禁用 force push 和删除。私有仓库分支保护的可用性取决于 GitHub 账户方案；不支持时仍按此人工流程执行，不能宣称平台已强制保护。

PR 合并后开始下个任务：

```bash
git switch main
git pull --ff-only origin main
git switch -c feature/mapping-next-task
```

## 检查与评测入口

```bash
.venv/bin/python -B -m swarm_rescue.solutions.component_checks
.venv/bin/python -B -m swarm_rescue.solutions.team_checks
.venv/bin/python -B scripts/check_submission.py

# 默认版，Map01 一轮，多机、正式竞赛模式
.venv/bin/python -B -m swarm_rescue.solutions.team_validation --variant team --maps Map01 --trials 1 --drones 5 --output results_swarm_rescue/local_validation

# 原基线对照，结果单独保存
.venv/bin/python -B -m swarm_rescue.solutions.team_validation --variant baseline --maps Map01 --trials 1 --drones 5 --output results_swarm_rescue/local_validation
```

两个纯组件检查无需图形环境。提交静态检查可能提示离线绘图工具的 `imshow`，它们使用 Agg 写图且不进入官方算法导入路径。整轮评测需要可用显示环境；不要为跑测试修改框架或关闭传感器噪声。

## 仓库第一次发布（仅仓库创建者）

本地目录准备好后，只需要执行一次：

```bash
git init -b main
git add .
git status --short
git diff --cached --stat
git commit -m "Initialize Huiyan collaboration baseline"
```

有 GitHub CLI 并登录账户 dyesyn 后，可以直接创建私有空仓库并推送：

```bash
gh auth login --hostname github.com --git-protocol https --web
gh auth status
gh repo create dyesyn/huiyan-team-collaboration --private --description "慧眼小组合作：红方无人机探索与布弹算法" --source . --remote origin --push
```

也可在网页创建私有空仓库（不预生成 README、许可证和 gitignore），再执行：

```bash
git remote add origin https://github.com/dyesyn/huiyan-team-collaboration.git
git push -u origin main
```

如果已经有 `origin`，先用 `git remote -v` 核实，不要直接重复添加或覆盖不认识的远端。`git init` 和首次提交只由创建者做，队友使用 `git clone`。

GitHub 官方参考：[创建仓库](https://docs.github.com/en/repositories/creating-and-managing-repositories/creating-a-new-repository)、[账户认证](https://docs.github.com/en/authentication/keeping-your-account-and-data-secure/about-authentication-to-github)、[邀请协作者](https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/repository-access-and-collaboration/inviting-collaborators-to-a-personal-repository)、[分支保护](https://docs.github.com/en/repositories/configuring-branches-and-merges-in-your-repository/managing-protected-branches/about-protected-branches)。
