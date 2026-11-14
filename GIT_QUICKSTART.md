# 小组 Git 操作速查

仓库：https://github.com/dyesyn/huiyan-team-collaboration

队员各自建功能分支并提交 PR，由 dyesyn 审阅后合入 `main`。以下以建图分支为例；布弹和控制任务换用自己的分支名、文件名。除首次克隆和登录外，命令都在项目根目录执行。

接手前先读 [AGENTS.md](AGENTS.md)。以下提交、推送和合并命令供人工按流程执行；自动化助手代为执行时，必须先得到用户对本次成果的明确同意，合并主线需单独授权。

## 1. 首次加入、拉取项目

向 dyesyn 提供 GitHub 用户名或个人主页链接，接受仓库邀请，再用自己的账号完成 HTTPS 或 SSH 认证。设置提交姓名和邮箱不会授予访问权限，也不能代替登录。

如果使用 [GitHub CLI](https://cli.github.com/)，安装 `gh` 后可用浏览器登录并配置 Git 的 HTTPS 认证；已有可用认证则跳过：

```bash
gh auth login --hostname github.com --git-protocol https --web
gh auth setup-git
```

```bash
git clone https://github.com/dyesyn/huiyan-team-collaboration.git
cd huiyan-team-collaboration
git config user.name "你的名字或GitHub用户名"
git config user.email "GitHub提交邮箱或noreply邮箱"
```

不需要另建仓库、Fork 或执行 `git init`。Python 环境安装、评测入口和修改范围见 [README](README.md)。

## 2. 更新主线、创建自己的分支

先用 `git status` 确认未完成修改已提交或暂存，再执行：

```bash
git switch main
git pull --ff-only origin main
git switch -c feature/mapping-ray-update
```

已有自己的本地工作分支时，用 `git switch feature/mapping-ray-update` 返回它，不再加 `-c`。

## 3. 提交代码、推送分支

修改并运行 README 中的检查后，只暂存本次相关文件。自动化助手需在执行以下暂存、提交和推送流程前，展示修改清单、验证结果及目标功能分支，取得用户同意：

```bash
git status
git diff
git add src/swarm_rescue/solutions/components/mapping.py
git diff --cached
git commit -m "mapping: improve ray observations"
git push -u origin feature/mapping-ray-update
```

第一次推送用 `-u` 建立本地与远程分支的关联。后续修改仍需 `git add`、`git commit`，然后直接 `git push`。推送分支不会自动改变主线。

## 4. 开发期间获取队友已合入的代码

在自己的工作分支，先提交或暂存修改，再把最新主线合入：

```bash
git fetch origin
git merge origin/main
# 合并后运行检查
git push
```

这是“主线 → 自己的分支”。`git fetch` 只下载远程更新；`git merge` 才把代码合进当前分支。

需要首次接着开发自己在另一台电脑推送的分支时：

```bash
git fetch origin
git switch --track origin/feature/mapping-ray-update
```

本地已有该分支则先 `git switch`，再 `git pull --ff-only`。不要多人同时推同一个工作分支；需要依赖队友未合并的代码时，先约定接口和合并顺序。

## 5. 发起 PR，由 dyesyn 合入主线

推送后，在仓库网页 `Pull requests → New pull request`，选择 `base: main`、`compare: 自己的分支`，填写改动及验证结果。装有并已登录 `gh` 时也可用：

```bash
gh pr create --base main --head feature/mapping-ray-update
```

按提示填写标题和说明。PR 创建后继续推送同一分支，会更新该 PR。

dyesyn 审阅代码、确认检查通过后，在网页选择 **Squash and merge**；终端也可执行以下命令。`12` 是示例，必须替换成实际 PR 编号：

```bash
gh pr list
gh pr diff 12
gh pr checks 12
# 仅在审阅完成、检查通过后执行
gh pr merge 12 --squash
```

这是“工作分支 → 主线”。上述 `gh` 命令需要安装 GitHub CLI；只使用网页也能完成 PR 和合并。不要用直接推送 `main` 或强推代替审阅流程。

## 6. 合并后，所有人更新本地主线

```bash
git switch main
git pull --ff-only origin main
# 下一个任务用新分支，不复用已 Squash 合并的旧分支
git switch -c feature/mapping-next-task
```

## 7. 临时保存与处理冲突

临时切换分支前，可保存尚未提交的修改（包括未被忽略的新文件）：

```bash
git stash push -u -m "临时保存工作"
# 完成切换或更新，回到原工作分支后再恢复
git stash pop
```

`git merge` 提示冲突时，编辑冲突文件，保留正确内容并删除 `<<<<<<<`、`=======`、`>>>>>>>` 标记，然后：

```bash
git status
git add src/swarm_rescue/solutions/components/mapping.py
git merge --continue
# 运行检查后再推送
git push
```

上面的文件名换成实际冲突文件，有多个就逐一暂存。无法判断如何合并时，先执行 `git merge --abort` 取消本次合并，再与对应成员商量。`git stash pop` 也可能冲突，此时编辑文件并正常暂存、提交，不使用 `git merge --continue`。

小组约定：算法只改 `src/swarm_rescue/solutions/`，依赖写 `req.txt`；结果、汇报、虚拟环境和备用存档不提交。当前主线没有平台强制的分支保护，大家需要遵守“自己的分支 → PR → dyesyn 审阅合并”。
