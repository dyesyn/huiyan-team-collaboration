# 控制与协同切片验证

这是独立实验包，官方 `my_drone_eval.py` 不会导入它，原有基线保持不变。
结论和原始结果见项目根目录 `results_swarm_rescue/slice_validation_20261008/REPORT.md`。

在项目根目录使用已有解释器：

```bash
.venv/bin/python -B -m swarm_rescue.solutions.slice_validation.run --part all --trials 6
.venv/bin/python -B -m swarm_rescue.solutions.slice_validation.run --part extras --trials 6
.venv/bin/python -B -m swarm_rescue.solutions.slice_validation.analyze
```

物理测试需要可用的图形显示环境。`--part` 可以单独选择 `rotation`、`communication`、`cooperation`、`urge`、`rate`、`tiny`、`memory`。

- `controller.py`：只读取合法测量与实际收到的消息；实验动作不接入比赛入口。
- `memory.py`：测量轨迹的近期重访检测，不等同于地图格已知。
- `protocol.py`：事件、地图块目录、历史补发与直接邻居确认的实验原型。
- `run.py`：独立测试场景和离线指标。墙体真值仅由评估器用于评分，不传给控制器；轨迹来自测量。
- `analyze.py`：离线汇总和图片；不会打开交互窗口。

脚本中的定点路线用于构造绕回、接触、断开等测试刺激，不是建议采用的生产探索策略。实验统一关闭布弹，不能用这里的短轮地图分替代正式整轮比赛成绩。
