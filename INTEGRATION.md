# 服务端插件接入说明

适用于任意 Minecraft 服务端（Paper / Spigot / Fabric / Nukkit / PocketMine / Go 等）。

## 1. 基本流程

- 主线程按玩家维护最近 `80 ticks`（4 秒）的环形缓冲，不执行推理；
- 每 `40 ticks`（2 秒）拷贝一个 `[1, 80, 84]`（`float32`）窗口提交给异步推理线程或外部进程；
- 模型返回 `green_logit`，取 `p_green = sigmoid(green_logit)`，越接近 `1` 越接近正常玩家，越接近 `0` 越异常。

## 2. 需要采集的 4 类事件

1. **移动与视角**：记录 `x, y, z, yaw, pitch, on_ground, sprinting, ping_ms, tps`；无移动包 tick 复用上一帧并递增 `packet_gap_ticks`。
2. **攻击与命中**：记录当前对手 `target`（优先最近交火对象，其次最近玩家）、`attack_attempt`、`accepted_hit` 与命中距离。
3. **受击与击退**：记录受击间隔 `last_hurt_age_ticks`、受击后位移 `post_hurt_motion_{x,y,z}` 以及服务端下发的预期击退速度 `expected_kb_h/v`。
4. **基础交互**：记录放方块、挖方块、使用物品、切栏位计数及手持物品类别 one-hot。

## 3. 输入特征顺序（84 维）

严格对应 [`model.py`](./model.py) 中的 `FEATURE_NAMES_84`，无事件或缺失项填 `0.0`，禁止 `NaN / Inf`：

| 索引 | 分组 | 字段说明 |
| --- | --- | --- |
| `0..18` | 运动与相对位置 | `distance_to_target`, `relative_{forward,strafe,y}`, `yaw_error_to_target`, `pitch`, `yaw_delta`, `pitch_delta`, `horizontal_speed`, `vertical_speed`, `{self,target}_{forward,strafe}_speed`, `on_ground`, `target_on_ground`, `sprinting`, `health`, `target_health` |
| `19..36` | 战斗与网络 | `attack_attempt`, `accepted_hit`, `hit_{distance,horizontal_distance,vertical_delta,vertical_abs}`, `last_{attack,hurt}_age_ticks`, `post_hurt_motion_{x,y,z}`, `packet_gap_ticks`, `ping_ms`, `tps`, `{block_place,block_break,use_item,held_change}_count` |
| `37..61` | 窗口统计（复制到 80 帧） | `agg_accepted_hit_{count,ratio}`, `agg_hit_distance_{median,p75,p90,p95,p99,max}`, `agg_hit_horizontal_distance_{median,p95,max}`, `agg_hit_vertical_abs_{median,p95,max}`, `agg_hit_distance_over_{3_0,3_2,3_5,3_7,4_0}_ratio`, `agg_distance_median`, `agg_horizontal_speed_p95`, `agg_{block_place,block_break,use_item,held_change}_count` |
| `62..71` | 手持类别 One-Hot | `held_{none,weapon,tool,heal,block,bucket,rod,bow,projectile,web}` |
| `72..83` | 击退对齐与加速度 | `expected_kb_{h,v,known}`, `kb_ratio_{h,v}`, `kb_motion_align`, `speed_accel_{h,v}`, `yaw_accel`, `pitch_accel`, `aim_error_delta`, `agg_kb_ratio_h_median` |

若服务端无法获取精确 `expected_kb`，将 `expected_kb_known` 及相关 `kb_*` 置 `0.0` 即可。

## 4. 推理接入方式

- **ONNX Runtime**：先运行 `python model.py <weights>.safetensors --export-onnx model.onnx`，再在 Java / Go / C++ / Rust 中直接加载推理。
- **本地 Python 进程**：常驻加载 `model.py`，插件通过 HTTP / Unix Socket 异步发送浮点数组。
- **原生集成**：按 `model.py` 网络结构自行实现前向或使用 LibTorch。

## 5. 裁决建议

- 不要用单窗口直接处罚：按多窗口累计 + 随时间衰减（VL）触发告警或踢出；
- 仅在活跃战斗或异常运动窗口计分，跳过脱战静默窗口；
- 豁免创造/旁观、刚传送/重生、爆炸/击退棒等大冲量外力、高延迟或低 TPS 期间的窗口；
- 接入初期建议仅记录日志，按各自服务器的击退与玩法校准阈值后再开启自动处置。
