<p align="center">
  <img src="./assets/sac-logo.svg" alt="SAC — SCAXE AntiCheat Open Weights" width="260" />
</p>

<h1 align="center">Scaxe-AntiCheat-OSS</h1>

<p align="center">
  <a href="./README.md">English</a> | <strong>简体中文</strong> | <a href="./README.fr.md">Français</a>
</p>

<p align="center">
  <a href="https://creativecommons.org/licenses/by-nc-sa/4.0/deed.zh-hans">
    <img src="https://img.shields.io/badge/License-CC%20BY--NC--SA%204.0-lightgrey.svg" alt="License: CC BY-NC-SA 4.0" />
  </a>
</p>

<p align="center">
  SCAXE Minecraft 时序行为反作弊开源权重（含 Legacy <code>[B, 80, 84]</code> 系列与 <code>PRISM-2.6 / Spectra-3.2.x</code> <code>[B, 80, 98]</code> 权重），输出 <code>green_logit</code>（<code>p_green = sigmoid(green_logit)</code>）。<br />
  本项目模型主要基于<strong>触屏、键鼠、手柄高度混合</strong>的实战 PvP 服务器数据训练（跨 MCPE/BE <code>0.12 ~ 26.x</code> 与 MCJE <code>1.7.2+</code>）。
</p>

## 模型系列

<table>
  <tr>
    <td align="center" valign="top" width="33%">
      <img src="./assets/prc-logo.svg" alt="PRC" width="260" /><br />
      <strong>PRC</strong><br />
      <sub>稠密 Conformer 系列（Legacy / 已开源）</sub><br />
      <sub>80-tick / 84 维输入，提供 1M 稠密对照权重。</sub>
    </td>
    <td align="center" valign="top" width="33%">
      <img src="./assets/prism-logo.svg" alt="PRISM" width="260" /><br />
      <strong>PRISM</strong><br />
      <sub>稀疏 MoE 系列（Legacy / 已开源）</sub><br />
      <sub>80-tick / 84 与 98 维输入，提供 97K / 4.8M / 5.0M 权重。</sub>
    </td>
    <td align="center" valign="top" width="33%">
      <img src="./assets/spectra-logo-v2.svg" alt="Spectra" width="260" /><br />
      <strong>Spectra</strong><br />
      <sub>现役系列（部分开源）</sub><br />
      <sub>80-tick / 98 维输入，提供 3.2.1 / 3.2.2 开源权重。</sub>
    </td>
  </tr>
</table>

## 与传统反作弊的区别

| 维度 | 传统规则反作弊 | 本项目（联结主义时序模型） |
| --- | --- | --- |
| 判定思路 | 手写阈值、状态机或假人蜜罐，按已知外挂特征拦截 | 从连续 80 ticks 物理时序学习正常玩家分布，输出正常概率 `p_green` |
| 微调与跨端适应 | 单维阈值在触屏/键鼠/手柄与弱网环境下易误报或漏检 | 在高维空间联合判断距离、视角、击退与延迟，对微调与变体更敏感 |
| 迭代方式 | 针对新绕过逐条修改插件代码 | 补充回放样本重训并替换权重文件，插件主逻辑无需频繁改动 |
| 适用边界 | 擅长硬物理红线（穿墙、越界发包、隔墙破坏、脱战搭路） | 擅长实战 PVP 行为识别，建议与基础服务端物理校验互补使用 |

## 为什么这对外挂有效

把外挂藏在某一个单一指标里很简单（例如 `3.15m` 微距远距或 `85%` 轻度防击退），但几乎不可能在**连续 4 秒的联合物理因果**里做到天衣无缝：

- **学的是“正常人类物理”，而不是背外挂黑名单**：每个 80-tick 窗口同时刻画位移、视角动态、击退抛物线、攻击节拍与网络抖动的耦合关系。绿玩卡顿时，延迟、发包间隔与回溯距离会留下互相吻合的物理脚印；而隐蔽外挂哪怕不撞任何单条阈值，也会打破跨通道的隐含物理一致性。
- **稀疏 MoE 专家天然适配跨端混合环境**：`Top-2` SwiGLU 混合专家让不同“专科子网络”分别理解触屏自由点屏、键鼠急甩、手柄转向与高延迟击退，互不干扰的同时保持极低激活参数量，线上稳定满帧 20 TPS。
- **异构多核议会 + 16~24 秒跨窗记忆 + 限速 SPRT**：`Spectra` 让结构互补的多颗专家核独立审片（如频域节拍、物理世界模型、瞬时深卷积脉冲），再由跨窗 **Swarm Queen（`320t / 480t`）** 拉长视角连贯研判，配合**非对称衰减 SPRT**——单次偶发卡顿受上限约束绝不会秒踢且迅速归零，持续或间歇开关的外挂则会在几窗内稳步锁死。

想看既通俗易懂、又直接对应 [`model.py`](./model.py) 代码结构的完整原理解析，请参阅 **[ARCHITECTURE.zh-CN.md](./ARCHITECTURE.zh-CN.md)**（[English](./ARCHITECTURE.md) | [Français](./ARCHITECTURE.fr.md)）。

<p align="center">
  <img src="./assets/anim-sprt-vs-rules.gif" alt="单次卡顿不误踢 vs 隐蔽外挂持续锁死" width="760" />
</p>

## 基准成绩

以下指标基于同一套零泄漏全端实战盲测对局（整局级去重统计：84 维 Legacy 权重按默认多窗 VL 裁决，PRISM-2.6 与 Spectra 系列按 SPRT / Swarm 裁决）：

| 模型 | 状态 | 误报率 (FPR) | 综合检出 (Recall) | 隐蔽/新型绕过检出 | 精确率 (Precision) | 综合 F1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `PRISM-Open-0.7.1-97K-A9.9K` | 开源 | `2.77%` | `32.0%` | `36.7%` | `76.2%` | `45.1%` |
| `PRISM-Open-0.7.3-4.8M-A890K` | 开源 | `1.39%` | `27.0%` | `13.3%` | `84.4%` | `40.9%` |
| `PRISM-Open-2.6-Plus1-5.0M-A1.06M` | **开源** | `4.16%` | `66.0%` | `36.7%` | `81.5%` | `72.9%` |
| `Spectra-Open-3.2.1-15.7M-A4.2M` | **开源** | `0.83%` | `65.0%` | `36.7%` | `95.6%` | `77.4%` |
| `Spectra-Open-3.2.2-15.1M-A3.7M` | **开源** | `0.55%` | `73.0%` | `56.7%` | `97.3%` | `83.4%` |
| `Spectra-3.3` | 闭源 | `1.66%` | `74.0%` | `63.3%` | `92.5%` | `82.2%` |
| `Spectra-3.4` | 闭源 | `1.11%` | `71.0%` | `56.7%` | `94.7%` | `81.1%` |
| `Spectra-3.5` | 闭源 | `2.49%` | `79.0%` | `76.7%` | `89.8%` | `84.0%` |
| `Spectra-3.5.1` | 闭源 | **`0.28%`** | `77.0%` | `80.0%` | `98.7%` | `86.5%` |
| `Spectra-4` | 闭源 | **`0.28%`** | **`85.0%`** | **`90.0%`** | **`98.8%`** | **`91.4%`** |

> **说明**：`Spectra-Open-3.2.2-15.1M-A3.7M` 基于 `Spectra-Open-3.2.1`，蒸馏自 `Spectra-4.1`（`Spectra-4` 的后训练版本）。

<p align="center">
  <img src="./assets/anim-evolution.gif" alt="PRISM 到 Spectra-4 四代演进" width="760" />
</p>

## 开源权重

| 模型文件 | 系列 | 输入 | 架构 | 总参数 | 激活参数 | SHA-256 |
| --- | --- | :---: | --- | ---: | ---: | --- |
| [`Spectra-Open-3.2.2-15.1M-A3.7M.safetensors`](./Spectra-Open-3.2.2-15.1M-A3.7M.safetensors) | Spectra | `80×98` | DualCore mHC-4 Looped MoE (`PhysFFT 7.0M + WorldPhys 8.1M`) | `15,120,371` | `3,656,743` | `fb887da4fefbac27b51849f2cc0f3acbb3eaa8f7df8a5815504e5e707770a85f` |
| [`Spectra-Open-3.2.1-15.7M-A4.2M.safetensors`](./Spectra-Open-3.2.1-15.7M-A4.2M.safetensors) | Spectra | `80×98` | DualCore mHC-4 Looped MoE (`PhysFFT 7.0M + WorldPhys 8.1M`) + `Swarm-320t (0.57M)` | `15,685,973` | `4,222,345` | `ac1a83068106d0c2827430cad42cbf9dc4d594213ff0f08517951a2b6657e383` |
| [`PRISM-Open-2.6-Plus1-5.0M-A1.06M.safetensors`](./PRISM-Open-2.6-Plus1-5.0M-A1.06M.safetensors) | PRISM | `80×98` | Split-Head RoPE+RelBias SwiGLU MoE (`d=128, C=5, A=2, E=22, top_k=2`) | `4,971,972` | `1,057,072` | `c4de55a3b3ca222e5a87e7a1d3d7d41068a77bb8eee2b1534916ae5b551bcdda` |
| [`PRISM-Open-0.7.3-4.8M-A890K.safetensors`](./PRISM-Open-0.7.3-4.8M-A890K.safetensors) | PRISM | `80×84` | Conformer-MoE (`d=128, L=5, H=8, E=22, top_k=2`) | `4,838,844` | `883,624` | `268bb52945778e5c9e3ff4e042cd85e04774696d376bea21b97eddb27db5a87b` |
| [`PRISM-Open-0.7.1-97K-A9.9K.safetensors`](./PRISM-Open-0.7.1-97K-A9.9K.safetensors) | PRISM | `80×84` | Nano Conformer Micro-MoE (`d=20, L=3, H=2, E=54, top_k=2`) | `96,612` | `9,928` | `e6cc2b369245be5cfcf391ffe869c8d2277bfeeabb1adc17e0f75324694dd89d` |
| [`PRC-Open-0.5.5-1M.safetensors`](./PRC-Open-0.5.5-1M.safetensors) | PRC | `80×84` | Conformer (`d=192, L=4, H=8`) | `983,546` | `983,546` | `91afc7bbaf9c195f39eb6c883f15d9de54d5e7735ace9493e11852a55af9692d` |

## 推理与导出

依赖：`torch`、`numpy`（[`model.py`](./model.py) 内置 FP32/FP16 `.safetensors` 读取器，无需额外安装 `safetensors`）。

```bash
python model.py Spectra-Open-3.2.1-15.7M-A4.2M.safetensors
python model.py PRISM-Open-0.7.3-4.8M-A890K.safetensors --export-onnx prism_073.onnx
```

```python
import torch
from model import load_model, predict_green_prob

# 1) Spectra-Open-3.2.1（80×98，支持单窗双核融合或整局 Swarm-320t 序列推理）
model, _ = load_model("Spectra-Open-3.2.1-15.7M-A4.2M.safetensors")
x_seq = torch.zeros(6, 80, 98, dtype=torch.float32)  # 连续 6 个窗口
p_single = predict_green_prob(model, x_seq)          # 单窗双核融合概率 [6]
swarm_logits, gate_logits = model.score_sequence(x_seq)  # Swarm-320t 跨窗精修 logit [6]

# 2) Legacy 模型（80×84）
legacy, _ = load_model("PRISM-Open-0.7.3-4.8M-A890K.safetensors")
p_green = predict_green_prob(legacy, torch.zeros(1, 80, 84, dtype=torch.float32)).item()
```

## 插件接入

详见 [INTEGRATION.zh-CN.md](./INTEGRATION.zh-CN.md)（[English](./INTEGRATION.md) | [Français](./INTEGRATION.fr.md)）。

## 许可协议

本仓库采用 **[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/deed.zh-hans)**（署名-非商业性使用-相同方式共享 4.0 国际）协议开源，详见 [`LICENSE`](./LICENSE)：

- **署名（BY）**：分发或衍生修改须保留 **SCAXE Team** 原始署名及本仓库链接；
- **非商业性使用（NC）**：禁止用于任何商业用途；
- **相同方式共享（SA）**：任何衍生作品须以相同的 **CC BY-NC-SA 4.0** 协议开源。
