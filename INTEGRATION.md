# Server Plugin Integration Guide

<p align="left">
  <strong>English</strong> | <a href="./INTEGRATION.zh-CN.md">简体中文</a> | <a href="./INTEGRATION.fr.md">Français</a> &nbsp;|&nbsp; <a href="./README.md">Back to README</a>
</p>

Applicable to any Minecraft server implementation (Paper, Spigot, Fabric, Nukkit, PocketMine, Go, etc.). This document specifies the exact unit conventions, 84/98-dimensional feature formulas, and verdict logic so it can be used directly as a plugin engineering specification.

> **Dataset Context**: The weights in this repository are trained primarily on live PvP server data with a **heavily mixed input base across touch, keyboard &amp; mouse, and controller** (spanning MCPE/Bedrock `0.12 ~ 26.x` and MCJE `1.7.2+`). As a result, the models naturally tolerate touch-screen tapping, controller turning, fast mouse flicks, and cross-version/proxy protocol jitter. Whether deploying on a cross-play server or a PC-only server, start in log-only (shadow) mode and calibrate thresholds before enabling punishments.

## 1. Basic Pipeline

- Maintain a per-player ring buffer of the latest `80 ticks` (4 seconds) on the main server thread. **Never run model inference on the main thread.**
- Every `40 ticks` (2 seconds, `stride = 40`), copy the float feature matrix and dispatch it to an async inference thread or external worker process:
  - **84-dim Legacy models** (`PRC-0.5.5` / `PRISM-0.7.x`): input shape `[B, 80, 84]` (`float32`);
  - **98-dim models** (`PRISM-Open-2.6-Plus1` single-core / `Spectra-Open-3.2.1` DualCore + Swarm): input shape `[B, 80, 98]` (`float32`). `Spectra-Open-3.2.1` additionally supports cross-window `Swarm-320t` refinement over up to 7 consecutive windows (`320 ticks`).
- The model outputs `green_logit`, where the legitimate probability is `p_green = sigmoid(green_logit)` (closer to `1` = more legitimate, closer to `0` = more anomalous).

## 2. Units &amp; Coordinate Conventions (Critical)

Follow these exact units when implementing your plugin. Unit mismatches will directly cause false positives:

| Quantity | Unit &amp; Convention |
| --- | --- |
| Position &amp; Distance | `blocks` (meters), measured at the player's feet `(x, y, z)` |
| Velocity &amp; Knockback | **`blocks / tick`** (at 20 TPS, i.e., `blocks/sec ÷ 20`; vanilla sprint ≈ `0.28`, typical horizontal KB ≈ `0.35 ~ 0.45`) |
| Rotation &amp; Angles | **`degrees`**; `pitch ∈ [-90, +90]` (negative = looking up, positive = looking down) |
| Facing Basis Vectors | Standard Minecraft Yaw convention: forward `f = (-sin(yaw), cos(yaw))`, right `r = (cos(yaw), sin(yaw))` |
| Relative Coordinates | `relative_forward = dot(target - self, f)`, `relative_strafe = dot(target - self, r)`, `relative_y = target_y - self_y` |
| Booleans / Flags | `0.0` or `1.0`; fill missing values and non-event frames with `0.0`; **`NaN` / `Inf` are forbidden** |
| Health / Latency / TPS | `health ∈ [0, 20]` (half-hearts), `ping_ms` (milliseconds), `tps ∈ [0, 20]` |

## 3. Four Event Categories to Collect

1. **Movement &amp; Rotation**: Record `x, y, z, yaw, pitch, on_ground, sprinting, ping_ms, tps` every tick. On ticks without a movement packet, reuse the previous position and increment `packet_gap_ticks`.
2. **Attacks &amp; Hits**: Track the active opponent `target` (prefer the most recently engaged opponent, otherwise the nearest player), `attack_attempt`, `accepted_hit`, and hit distance.
3. **Damage &amp; Knockback**: Track ticks since last hurt `last_hurt_age_ticks`, post-hurt motion `post_hurt_motion_{x,y,z}`, and server-issued expected knockback velocity `expected_kb_h/v`.
4. **Basic Interactions**: Track block placements, block breaks, item uses, hotbar slot switches, and the held-item category one-hot vector.

## 4. Input Feature Ordering

### 4.1 Base 84 Dimensions (Shared by Legacy &amp; Spectra, matching `FEATURE_NAMES_84`)

| Index | Group | Fields &amp; Computation |
| --- | --- | --- |
| `0..18` | Kinematics &amp; Relative Position | `distance_to_target`, `relative_{forward,strafe,y}`, `yaw_error_to_target`, `pitch`, `yaw_delta`, `pitch_delta`, `horizontal_speed`, `vertical_speed`, `{self,target}_{forward,strafe}_speed`, `on_ground`, `target_on_ground`, `sprinting`, `health`, `target_health` |
| `19..36` | Combat &amp; Network | `attack_attempt`, `accepted_hit`, `hit_{distance,horizontal_distance,vertical_delta,vertical_abs}`, `last_{attack,hurt}_age_ticks`, `post_hurt_motion_{x,y,z}`, `packet_gap_ticks`, `ping_ms`, `tps`, `{block_place,block_break,use_item,held_change}_count` |
| `37..61` | Window Aggregates (broadcast across all 80 frames) | `agg_accepted_hit_{count,ratio}`, `agg_hit_distance_{median,p75,p90,p95,p99,max}`, `agg_hit_horizontal_distance_{median,p95,max}`, `agg_hit_vertical_abs_{median,p95,max}`, `agg_hit_distance_over_{3_0,3_2,3_5,3_7,4_0}_ratio`, `agg_distance_median`, `agg_horizontal_speed_p95`, `agg_{block_place,block_break,use_item,held_change}_count` |
| `62..71` | Held Item One-Hot | `held_{none,weapon,tool,heal,block,bucket,rod,bow,projectile,web}` |
| `72..83` | KB Alignment &amp; Accelerations | `expected_kb_{h,v,known}`, `kb_ratio_{h,v}`, `kb_motion_align`, `speed_accel_{h,v}`, `yaw_accel`, `pitch_accel`, `aim_error_delta`, `agg_kb_ratio_h_median` |

Key derived formulas (`72..83`):
- Compute knockback ratios only during `1 <= last_hurt_age_ticks <= 6` (otherwise set to `0.0`):
  - `kb_ratio_h = clamp(horizontal_speed / max(expected_kb_h, 0.05), 0.0, 4.0)`
  - `kb_ratio_v = clamp(vertical_speed / max(expected_kb_v, 0.05), -2.0, 4.0)`
  - `kb_motion_align = clamp(-((sf * rf + ss * rs) / (hypot(sf, ss) * hypot(rf, rs))), -1.0, 1.0)` (positive = moving backward with KB; negative = pushing forward into KB)
- Finite differences: `speed_accel_{h,v} = speed[t] - speed[t-1]`, `yaw_accel = yaw_delta[t] - yaw_delta[t-1]`, `pitch_accel = pitch_delta[t] - pitch_delta[t-1]`, `aim_error_delta = |yaw_error[t]| - |yaw_error[t-1]|`.
- If your server cannot provide exact `expected_kb`, simply set `expected_kb_known` and all `kb_*` features to `0.0`.

### 4.2 Extended 14 Dimensions (`84..97`, Shared by `PRISM-Open-2.6-Plus1` &amp; `Spectra-Open-3.2.1`, matching `FEATURE_NAMES_98`)

All 14 features are deterministically derived from the first 84 dimensions and the server's latest 4-tick position history — **no extra client protocol fields are needed**:

| Index | Feature Name | Exact Geometric Definition |
| --- | --- | --- |
| `84` | `eye_aabb_dist` | Euclidean distance from the attacker's eye height (`+1.62`) to the target's cylindrical bounding box (radius `0.30`, height `1.80`): `dh = max(0, hypot(rf, rs) - 0.30)`, `dy = max(0, ry - 1.62, -0.18 - ry)`, `min(20.0, hypot(dh, dy))` |
| `85` | `eye_aabb_hit_dist` | Equals `eye_aabb_dist` on hit frames (`accepted_hit == 1`), otherwise `0.0` |
| `86` | `eye_aabb_hit_bt4` | On hit frames, minimum `eye_aabb_dist` over the target's recent **4-tick history `[k-4, k]`** (lag compensation); `0.0` on non-hit frames |
| `87..89` | `agg_eye_aabb_bt4_{p95,max,over_3_0_ratio}` | P95, max, and `> 3.0` ratio of `eye_aabb_hit_bt4` across all hit frames in the window (broadcast to 80 frames) |
| `90` | `hit_ray_bt4_miss` | On hit frames, minimum 3D distance (capped at `3.0`) from the attacker's view ray (unit direction from yaw &amp; pitch over `a ∈ [k-2, k+1]` with inter-frame linear sweep interpolation) to the target's expanded bounding box over `[k-4, k]` (half-width `0.35`, `y ∈ [ty - 1.67, ty + 0.23]`); `0.0` on non-hit frames |
| `91` | `hit_yaw_err_abs` | On hit frames, minimum `|yaw_error_to_target|` over `a ∈ [k-2, k+1]` (`0.0` if consecutive frames flip sign across `0°`; capped at `180.0`); `0.0` on non-hit frames |
| `92..97` | `agg_hit_ray_miss_{p90,max,over_0_25_ratio}`, `agg_hit_yaw_err_{p90,over_25_ratio}`, `agg_hit_ray_miss_median` | Window aggregates over all hit frames for `hit_ray_bt4_miss` (threshold `> 0.25`) and `hit_yaw_err_abs` (threshold `> 25.0°`), broadcast to 80 frames |

## 5. Inference Integration Options

- **Local Python Daemon (Recommended for `Spectra-Open-3.2.1`)**: Keep [`model.py`](./model.py) loaded in a resident Python worker. The game plugin asynchronously posts window arrays over local HTTP or a Unix socket and calls `model.score_sequence(x_seq)` to obtain `Swarm-320t` refined scores in one shot.
- **ONNX Runtime (Recommended for 84-dim Legacy Models)**: Run `python model.py <weights>.safetensors --export-onnx model.onnx`, then load and run the ONNX graph directly inside Java, Go, C++, or Rust.
- **Native Integration**: Re-implement the forward pass from `model.py` or embed LibTorch.

## 6. Verdict Recommendations

### 6.1 `Spectra-Open-3.2.1` (`Swarm-320t` + Sequential SPRT)

Cache up to the latest `K = 7` windows of shape `[80, 98]` per player (`stride = 40`, covering `320 ticks / 16 seconds`). On each evaluation, call `swarm_logits, gate_logits = model.score_sequence(x_seq)`, take the latest slot `q_lg = swarm_logits[-1]` and `g_lg = gate_logits[-1]`, and update the SPRT accumulator below (default calibrated parameters are also embedded in the weight `__metadata__`):

```python
# Spectra-Open-3.2.1 default calibrated parameters (cross-platform blind test: FPR=0.83%, F1=77.4%)
gate_green_logit = 7.0
drift = 0.50
decay_floor = -0.60
cap = 4.20
kick_thr = 7.50  # For high-KB modes (e.g., BuildUHC / fishing rods), relax to ~9.0

if g_lg >= gate_green_logit:
    sprt = max(0.0, sprt + decay_floor)
else:
    step = -q_lg - drift
    step = max(step, decay_floor) if step < 0.0 else min(step, cap)
    sprt = max(0.0, sprt + step)

if sprt >= kick_thr:
    # Trigger high-confidence alert or kick
    pass
```

### 6.2 General Safety Guardrails

- **Never punish on a single window**: Use multi-window VL accumulation with decay for Legacy models (e.g., `VL += 1` when `p_green < 0.05`, `VL = max(0, VL - 0.35)` on clean windows, trigger at `VL >= 4`); use the sequential SPRT accumulator above for `Spectra`.
- **Filter inactive and external-impulse windows**: Skip non-combat idle windows; exempt Creative/Spectator modes, recent teleports/respawns, high-impulse external forces (explosions, knockback sticks, slime pads), extreme latency spikes, and low server TPS.
- **Shadow mode first**: Start in log-only mode when onboarding, calibrate `kick_thr` against your server's knockback profile and game modes, and only then enable automated kicks.
