# 服务端插件接入说明

<p align="left">
  <a href="./INTEGRATION.md">English</a> | <strong>简体中文</strong> | <a href="./INTEGRATION.fr.md">Français</a> &nbsp;|&nbsp; <a href="./README.zh-CN.md">返回 README</a>
</p>

适用于任意 Minecraft 服务端（Paper / Spigot / Fabric / Nukkit / PocketMine / Go 等）。本文档包含完整的单位约定、84/98 维特征公式与裁决逻辑，可直接作为插件开发规范使用。

> **数据背景**：本仓库权重主要训练自**触屏、键鼠、手柄高度混合**的实战 PvP 服务器（同时兼容 MCPE/BE `0.12 ~ 26.x` 与 MCJE `1.7.2+`）。因此模型本身就习惯了触屏点按、手柄转向、键鼠急甩以及跨版本/代理协议抖动；无论接入互通服还是纯 PC 键鼠服，都建议先日志试跑再微调阈值。

## 1. 基本流程

- 主线程按玩家维护最近 `80 ticks`（4 秒）的环形缓冲，**主线程绝不执行推理**；
- 每 `40 ticks`（2 秒，步长 stride=40）拷贝一份浮点矩阵提交给异步推理线程或外部进程：
  - **84 维 Legacy 模型**（`PRC-0.5.5` / `PRISM-0.7.x`）：输入 `[B, 80, 84]`（`float32`）；
  - **98 维模型**（`PRISM-Open-2.6-Plus1` 单核 / `Spectra-Open-3.2.1` 双核 + Swarm）：输入 `[B, 80, 98]`（`float32`），其中 `Spectra-Open-3.2.1` 额外支持最多连续 7 个窗口（`320 ticks`）的 `Swarm-320t` 跨窗精修；
- 模型输出 `green_logit`，正常概率 `p_green = sigmoid(green_logit)`（越接近 `1` 越像正常玩家，越接近 `0` 越异常）。

## 2. 单位与坐标系约定（极其重要）

实现插件时请严格遵守以下单位，单位错配会直接导致误报：

| 物理量 | 单位与约定 |
| --- | --- |
| 坐标与距离 | `blocks`（方块 / 米），位置取玩家脚底坐标 `(x, y, z)` |
| 速度与击退 | **`blocks / tick`**（按 20 TPS，即 `blocks/sec ÷ 20`；正常疾跑约 `0.28`，常规水平击退约 `0.35 ~ 0.45`） |
| 视角与角度 | **`degrees`（角度）**；`pitch ∈ [-90, +90]`（抬头为负、低头为正） |
| 朝向基向量 | 按 Minecraft Yaw 约定：前向 `f = (-sin(yaw), cos(yaw))`，右向 `r = (cos(yaw), sin(yaw))` |
| 相对坐标 | `relative_forward = dot(target - self, f)`，`relative_strafe = dot(target - self, r)`，`relative_y = target_y - self_y` |
| 布尔 / 标记 | `0.0` 或 `1.0`；缺失项与无事件帧统一填 `0.0`，禁止出现 `NaN / Inf` |
| 生命 / 延迟 / TPS | `health ∈ [0, 20]`（半心），`ping_ms`（毫秒），`tps ∈ [0, 20]` |

## 3. 需要采集的 4 类事件

1. **移动与视角**：每 tick 记录 `x, y, z, yaw, pitch, on_ground, sprinting, ping_ms, tps`；未收到移动包的 tick 复用上一帧位置并递增 `packet_gap_ticks`。
2. **攻击与命中**：记录当前对手 `target`（优先最近交火对象，其次最近玩家）、`attack_attempt`、`accepted_hit` 与命中距离。
3. **受击与击退**：记录距离上次受击的 tick 数 `last_hurt_age_ticks`、受击后位移 `post_hurt_motion_{x,y,z}` 以及服务端下发的预期击退速度 `expected_kb_h/v`。
4. **基础交互**：记录放方块、挖方块、使用物品、切栏位计数及手持物品类别 one-hot。

## 4. 输入特征顺序

### 4.1 基础 84 维（Legacy 与 Spectra 共用，对应 `FEATURE_NAMES_84`）

| 索引 | 分组 | 字段与计算说明 |
| --- | --- | --- |
| `0..18` | 运动与相对位置 | `distance_to_target`, `relative_{forward,strafe,y}`, `yaw_error_to_target`, `pitch`, `yaw_delta`, `pitch_delta`, `horizontal_speed`, `vertical_speed`, `{self,target}_{forward,strafe}_speed`, `on_ground`, `target_on_ground`, `sprinting`, `health`, `target_health` |
| `19..36` | 战斗与网络 | `attack_attempt`, `accepted_hit`, `hit_{distance,horizontal_distance,vertical_delta,vertical_abs}`, `last_{attack,hurt}_age_ticks`, `post_hurt_motion_{x,y,z}`, `packet_gap_ticks`, `ping_ms`, `tps`, `{block_place,block_break,use_item,held_change}_count` |
| `37..61` | 窗口统计（复制到 80 帧） | `agg_accepted_hit_{count,ratio}`, `agg_hit_distance_{median,p75,p90,p95,p99,max}`, `agg_hit_horizontal_distance_{median,p95,max}`, `agg_hit_vertical_abs_{median,p95,max}`, `agg_hit_distance_over_{3_0,3_2,3_5,3_7,4_0}_ratio`, `agg_distance_median`, `agg_horizontal_speed_p95`, `agg_{block_place,block_break,use_item,held_change}_count` |
| `62..71` | 手持类别 One-Hot | `held_{none,weapon,tool,heal,block,bucket,rod,bow,projectile,web}` |
| `72..83` | 击退对齐与加速度 | `expected_kb_{h,v,known}`, `kb_ratio_{h,v}`, `kb_motion_align`, `speed_accel_{h,v}`, `yaw_accel`, `pitch_accel`, `aim_error_delta`, `agg_kb_ratio_h_median` |

关键派生公式（`72..83`）：
- 仅在受击窗口 `1 <= last_hurt_age_ticks <= 6` 内计算击退比值（否则置 `0.0`）：
  - `kb_ratio_h = clamp(horizontal_speed / max(expected_kb_h, 0.05), 0.0, 4.0)`
  - `kb_ratio_v = clamp(vertical_speed / max(expected_kb_v, 0.05), -2.0, 4.0)`
  - `kb_motion_align = clamp(-((sf * rf + ss * rs) / (hypot(sf, ss) * hypot(rf, rs))), -1.0, 1.0)`（正值表示顺击退方向退后，负值表示顶着击退前冲）
- 差分项：`speed_accel_{h,v} = speed[t] - speed[t-1]`，`yaw_accel = yaw_delta[t] - yaw_delta[t-1]`，`pitch_accel = pitch_delta[t] - pitch_delta[t-1]`，`aim_error_delta = |yaw_error[t]| - |yaw_error[t-1]|`。
- 若服务端拿不到精确 `expected_kb`，将 `expected_kb_known` 及 `kb_*` 置 `0.0` 即可。

### 4.2 扩展 14 维（`84..97`，`PRISM-Open-2.6-Plus1` 与 `Spectra-Open-3.2.1` 共用，对应 `FEATURE_NAMES_98`）

这 14 维全部可直接由前 84 维或服务端最近 4 tick 位置历史确定性算出，**无需额外客户端协议字段**：

| 索引 | 字段名 | 精确几何定义 |
| --- | --- | --- |
| `84` | `eye_aabb_dist` | 攻击者眼高（`+1.62`）到目标圆柱碰撞箱（半径 `0.30`，高 `1.80`）的欧氏距离：`dh = max(0, hypot(rf, rs) - 0.30)`，`dy = max(0, ry - 1.62, -0.18 - ry)`，`min(20.0, hypot(dh, dy))` |
| `85` | `eye_aabb_hit_dist` | 命中帧（`accepted_hit == 1`）取 `eye_aabb_dist`，否则 `0.0` |
| `86` | `eye_aabb_hit_bt4` | 命中帧在目标最近 **4 tick 历史 `[k-4, k]`** 中取 `eye_aabb_dist` 的最小值（消除延迟回溯误差），非命中帧 `0.0` |
| `87..89` | `agg_eye_aabb_bt4_{p95,max,over_3_0_ratio}` | 窗口内所有命中帧 `eye_aabb_hit_bt4` 的 P95、最大值及 `> 3.0` 占比（复制到 80 帧） |
| `90` | `hit_ray_bt4_miss` | 命中帧视线射线（以攻击者朝向与 `pitch` 构成单位方向，在 `a ∈ [k-2, k+1]` 含帧间线性扫角插值）到目标 `[k-4, k]` 放宽碰撞箱（半宽 `0.35`，`y ∈ [ty - 1.67, ty + 0.23]`）的最小 3D 距离（上限 `3.0`），非命中帧 `0.0` |
| `91` | `hit_yaw_err_abs` | 命中帧在 `a ∈ [k-2, k+1]` 中取 `|yaw_error_to_target|` 的最小值（若连续两帧误差异号跨过 `0°` 则取 `0.0`，上限 `180.0`），非命中帧 `0.0` |
| `92..97` | `agg_hit_ray_miss_{p90,max,over_0_25_ratio}`, `agg_hit_yaw_err_{p90,over_25_ratio}`, `agg_hit_ray_miss_median` | 窗口内所有命中帧 `hit_ray_bt4_miss`（阈值 `> 0.25`）与 `hit_yaw_err_abs`（阈值 `> 25.0°`）的统计量（复制到 80 帧） |

## 5. 推理接入方式

- **本地 Python 常驻服务（推荐用于 `Spectra-Open-3.2.1`）**：常驻加载 [`model.py`](./model.py)，插件通过本地 HTTP / Unix Socket 异步发送窗口数组，直接调用 `model.score_sequence(x_seq)` 即可一次性拿到 `Swarm-320t` 精修结果。
- **ONNX Runtime（推荐用于 Legacy 84 维模型）**：先运行 `python model.py <weights>.safetensors --export-onnx model.onnx`，再在 Java / Go / C++ / Rust 中直接加载推理。
- **原生集成**：按 `model.py` 网络结构自行实现前向或使用 LibTorch。

## 6. 裁决建议

### 6.1 `Spectra-Open-3.2.1`（Swarm-320t + SPRT 序贯裁决）

按玩家缓存最近最多 `K = 7` 个 `[80, 98]` 窗口（stride=40，对应 `320 ticks / 16 秒`），每次调用 `swarm_logits, gate_logits = model.score_sequence(x_seq)` 取最新一槽 `q_lg = swarm_logits[-1]`、`g_lg = gate_logits[-1]`，送入如下 SPRT 累加器（默认标定参数已写入权重 `__metadata__`）：

```python
# Spectra-Open-3.2.1 默认标定参数（全端实战盲测 FPR=0.83%, F1=77.4%）
gate_green_logit = 7.0
drift = 0.50
decay_floor = -0.60
cap = 4.20
kick_thr = 7.50  # BuildUHC / 钓鱼竿等高频击退模式可适当放宽至 9.0

if g_lg >= gate_green_logit:
    sprt = max(0.0, sprt + decay_floor)
else:
    step = -q_lg - drift
    step = max(step, decay_floor) if step < 0.0 else min(step, cap)
    sprt = max(0.0, sprt + step)

if sprt >= kick_thr:
    # 触发高置信告警或踢出
    pass
```

### 6.2 通用安全守则

- **绝不用单窗口直接处罚**：Legacy 模型使用多窗 VL 累计 + 衰减（如 `p_green < 0.05` 时 `VL += 1`，正常窗 `VL = max(0, VL - 0.35)`，`VL >= 4` 触发）；`Spectra` 使用上述 SPRT 累计。
- **过滤无效与外力窗口**：跳过脱战静默窗口；豁免创造/旁观、刚传送/重生、爆炸/击退棒等大冲量外力、极端高延迟或低 TPS 期间的窗口。
- **先灰度再拦截**：接入初期建议仅记录日志，按各自服务器的击退与玩法校准 `kick_thr` 后再开启自动处置。
