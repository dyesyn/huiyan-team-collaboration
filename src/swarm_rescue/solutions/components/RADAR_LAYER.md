# 独立雷达层（2026-10-19）

## 边界

`radar_layer.py::RadarLayer` 是独立感知入口：只接收测量值、观测时间、来源以及合法获得的临时障碍位置；输出环境状态。无需构造无人机、规划器、动作、目标、布弹任务或官方仿真对象。

- `RadarFrame`：世界坐标 GPS（px，y 向上）、航向/相对射线角（rad）、测距、单调递增步号、本机来源编号、`SemanticReturn`、活动标记。
- `RadarState`：四态地图、自由空间、可通行掩码、本地墙体概率证据、已知掩码、原观测时间/来源。所有数组都是**独立只读副本**。
- `submission()`：严格 `(H,W)` 二值墙图；未知、自由、非计分障碍不成为墙。
- `packet()/merge()`：延用 `four-state-v1` 增量块契约，只融合实际收到的数据，不共享机群全局状态、不广播概率累加和。
- `active=False` 的帧不建图；无效位姿、重复/倒序帧被拒绝；单束无效值不影响其他有效束。

`local_wall_probability` 是 `sigmoid(local log_odds)`，**不是经过标定的全局语义后验概率**。队友传来的分类可能已有确定状态，而本地证据仍为中性的 0.5；不能把中继消息当独立观测重复累加。

`clearance_px` 由使用者按机体尺寸指定；掩码将未知视为阻塞，计入栅格离散化余量及地图边界。它不选择路线或目标。

## 使用

```python
from swarm_rescue.solutions.components.radar_layer import (
    HIGH_RECALL_CONFIG, RadarFrame, RadarLayer, SemanticReturn,
)

# 默认 RadarLayer(size) 保留基线。只有明确接受召回/精度取舍时才选高召回。
radar = RadarLayer(size=(width, height), config=HIGH_RECALL_CONFIG)
radar.update_frame(RadarFrame(
    position=gps, heading=heading, ranges=lidar, angles=ray_angles,
    step=step, source=identifier,
    semantic=tuple(SemanticReturn(kind, distance, angle)
                   for kind, distance, angle in measured_semantics),
    active=not removed,
))
state = radar.snapshot(clearance_px=24.)
wall_submission = radar.submission()
```

独立入口采用组合而非对外继承旧地图，因此不暴露旧 `direction_scores()`、可变内部地图及依赖外部证据对象的 `build_submission()`。

## 算法及对照

本轮**官方评分向候选**为 `HIGH_RECALL_CONFIG`（不是所有精度指标最优）：**有界 log-odds + 单帧格去重 + 时间/视点去相关 + 四态语义保护**，命中证据 `+1.35`、空闲证据 `−0.20`；界限 `[-4,4]`、墙/自由阈值 `1.25/−0.80`、12 步重复采样门限不变。不假定墙体轴对齐、不拟合地图模板、不做无观测墙面外推。

默认 `RadarConfig()` 保留基线 `+0.90/−0.35`；选择候选须显式传 `HIGH_RECALL_CONFIG`。默认生产控制器仍使用原 `ProbabilityMapping`，未自动切换。

保留可消融候选：

| 注册名 | 行为 |
|---|---|
| `raw` | 基线等价适配器 |
| `high_recall` | `+1.35/−0.20` 高召回证据候选；严格像素 F1 有回退 |
| `strong` | 只把命中增至 `+1.35` |
| `denoise` | 五束邻域 TLS 平面投影，避开跳变、缺测和量程端点 |
| `denoise_strong` | TLS 与强命中组合 |
| `registered` | TLS + 有 GPS/航向先验、退化回退和有界窗口的点到线配准 |

**已发现的取舍**：高召回候选的官方评分上涨，但墙带变厚，严格像素 precision/F1 下降；不能将“官方高分”偷换成“几何地图最精确”。保持默认基线，不自动推广为最终雷达算法。TLS/配准在开发集真实观测回放中没有同时改善官方分与像素 F1；不因算法复杂而推荐启用。参数选择与评价真值仅存在于离线评测器，雷达代码不导入评测器或读取真值。

## 旧决策层兼容（非独立 API）

`radar_adapter.py::HighRecallRadarMapping` 实现已有 `MAP_CLASS` 接口，保留格编码、坐标、计数、时间/来源、语义时钟、地图块与提交格式。仅实验控制器的类配置需要替换：

```python
class RadarTrial(BaselineV1Drone):
    MAP_CLASS = HighRecallRadarMapping
```

旧 `ExplorationMap` 混入了读取 `teammate_penalty_fraction` 的方向打分。兼容适配器单独保存这个标量并原样提供回调，**不将它塞进 `RadarConfig`**。独立雷达不调用该回调；这是为了不改变旧决策行为，并非新的雷达决策功能。独立 API 不导入适配器。

注意：原 Baseline 的避障/布弹仍有直接读取原始 Lidar 的路径。本次只交付不依赖决策的雷达组件与兼容桥，**不声称全系统的决策消费者已迁移到新 API**。

## 验证与证据

```bash
PYTHONPATH=src <已验证的Python> -B -m swarm_rescue.solutions.radar_checks
PYTHONPATH=src <已验证的Python> -B -m swarm_rescue.solutions.component_checks
PYTHONPATH=src <已验证的Python> -B -m swarm_rescue.solutions.baseline_contract_checks
PYTHONPATH=src <已验证的Python> -B -m swarm_rescue.solutions.team_checks
<已验证的Python> -B scripts/check_submission.py
```

`radar_checks` 检查默认位等价、独立/兼容结果等价、依赖边界、只读快照、无回波、语义保护、幂等通信、活动状态、非法数据及候选几何算法。

本机评测器与原始产物位于不提交的 `local_artifacts/radar_20261019/`：
- `run_round.py`：原官方 competition 模式，5 机、10 弹、原噪声/地图/时步/时限；每轮独立进程和随机种子。
- `replay.py`：同真实测量、各机独立、**无通信的纯建图对照**，不能把该分数称为全队最终提交分。
- `selection.json`：只在 Map01/Map04、种子 `2026101901` 上选择参数；其余地图/种子作冻结参数验证。
- `result.json`：分数、结束原因、真实控制计时、诊断与源文件散列；`.json.gz` 为合法观测流，评测真值另存且不进入算法。

实测数字和局限见外层项目当前实验报告；代码仓库不携带个人报告或大量轨迹。只声称“已测候选中的官方评分优势”，不声称严格几何精度最优或未见地图上的全局最优。高精度几何雷达仍是未解决项，后续应优先修正位姿/墙面错位，而非继续抬高命中权重。
