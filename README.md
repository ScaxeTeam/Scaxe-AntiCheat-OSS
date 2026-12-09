<p align="center">
  <img src="./assets/sac-logo.svg" alt="SAC — SCAXE AntiCheat Open Weights" width="260" />
</p>

<h1 align="center">Scaxe-AntiCheat-OSS</h1>

<p align="center">
  <a href="https://creativecommons.org/licenses/by-nc-sa/4.0/deed.zh-hans">
    <img src="https://img.shields.io/badge/License-CC%20BY--NC--SA%204.0-lightgrey.svg" alt="License: CC BY-NC-SA 4.0" />
  </a>
</p>

<p align="center">
  SCAXE 上一代（Legacy）Minecraft 时序行为反作弊模型权重，输入统一为 <code>[B, 80, 84]</code>（<code>float32</code>），输出单个标量 <code>green_logit</code>（<code>p_green = sigmoid(green_logit)</code>）。
</p>

## 模型系列

<table>
  <tr>
    <td align="center" width="33%">
      <img src="./assets/prc-logo.svg" alt="PRC" width="260" /><br />
      <strong>PRC</strong><br />
      <sub>稠密 Conformer 系列（Legacy / 已开源）</sub><br />
      <sub>80-tick / 84 维输入，提供 1M 稠密对照权重。</sub>
    </td>
    <td align="center" width="33%">
      <img src="./assets/prism-logo.svg" alt="PRISM" width="260" /><br />
      <strong>PRISM</strong><br />
      <sub>稀疏 MoE 系列（Legacy / 已开源）</sub><br />
      <sub>80-tick / 84 维输入，提供 4.8M 与 97K 两档权重。</sub>
    </td>
    <td align="center" width="33%">
      <img src="./assets/spectra-logo.svg" alt="Spectra" width="260" /><br />
      <strong>Spectra</strong><br />
      <sub>现役系列（闭源）</sub><br />
      <sub>当前部署于 SCAXE 生产环境，暂不公开权重与细节。</sub>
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

## 基准成绩

测试集为同一套零泄漏盲测对局：311 场未见正常玩家对局（历史多模式 268 场 + 近期多端 14 场 + 近期实战 29 场，另含 8 场 140~240ms 高延迟正常对局）与 92 场未见真实外挂对局（含后期低参微调样本）。开源权重按默认多窗 VL 裁决统计。

| 模型 | 状态 | 正常对局误报率 (311 场) | 新批正常对局 (68 场) | 高延迟正常对局 (8 场) | 未见外挂检出率 (92 场) | 单窗 CPU 耗时 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `PRISM-Open-0.7.1-97K-A9.9K` | 开源 | `1.93%` (`6/311`) | `2/68` | `0/8` | `27.2%` (`25/92`) | `1.58 ms` |
| `PRISM-Open-0.7.3-4.8M-A890K` | 开源 | `1.61%` (`5/311`) | `1/68` | `0/8` | `28.3%` (`26/92`) | `5.72 ms` |
| `Spectra-3.2` | 闭源 | `0.64%` (`2/311`) | `0/68` | `0/8` | `72.8%` (`67/92`) | 内部 |
| `Spectra-3.2.1` | 闭源 | `0.32%` (`1/311`) | `0/68` | `0/8` | `73.9%` (`68/92`) | 内部 |

开源权重在自身 84 维常规验证集上的单窗指标：`PRISM-Open-0.7.3` / `0.7.1-97K` 整体准确率 `95.1%` / `94.0%`，常规飞行 `92.1%` / `95.8%`，常规自瞄 `84.8%` / `83.0%`，反击退 `74.5%` / `73.0%`，长臂 `69.2%` / `73.0%`。

## 开源权重

| 模型文件 | 系列 | 架构 | 总参数 | 激活参数 | SHA-256 |
| --- | --- | --- | ---: | ---: | --- |
| [`PRISM-Open-0.7.3-4.8M-A890K.safetensors`](./PRISM-Open-0.7.3-4.8M-A890K.safetensors) | PRISM | Conformer-MoE (`d=128, L=5, H=8, E=22, top_k=2`) | `4,838,844` | `883,624` | `268bb52945778e5c9e3ff4e042cd85e04774696d376bea21b97eddb27db5a87b` |
| [`PRISM-Open-0.7.1-97K-A9.9K.safetensors`](./PRISM-Open-0.7.1-97K-A9.9K.safetensors) | PRISM | Nano Conformer Micro-MoE (`d=20, L=3, H=2, E=54, top_k=2`) | `96,612` | `9,928` | `e6cc2b369245be5cfcf391ffe869c8d2277bfeeabb1adc17e0f75324694dd89d` |
| [`PRC-Open-0.5.5-1M.safetensors`](./PRC-Open-0.5.5-1M.safetensors) | PRC | Conformer (`d=192, L=4, H=8`) | `983,546` | `983,546` | `91afc7bbaf9c195f39eb6c883f15d9de54d5e7735ace9493e11852a55af9692d` |

## 推理与导出

依赖：`torch`、`numpy`（[`model.py`](./model.py) 内置 `.safetensors` 读取器）。

```bash
python model.py PRISM-Open-0.7.3-4.8M-A890K.safetensors
python model.py PRISM-Open-0.7.3-4.8M-A890K.safetensors --export-onnx prism_073.onnx
```

```python
import torch
from model import load_model, predict_green_prob

model, _ = load_model("PRISM-Open-0.7.3-4.8M-A890K.safetensors")
x = torch.zeros(1, 80, 84, dtype=torch.float32)
p_green = predict_green_prob(model, x).item()
```

## 插件接入

详见 [INTEGRATION.md](./INTEGRATION.md)。

## 许可协议

本仓库采用 **[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/deed.zh-hans)**（署名-非商业性使用-相同方式共享 4.0 国际）协议开源，详见 [`LICENSE`](./LICENSE)：

- **署名（BY）**：分发或衍生修改须保留 **SCAXE Team** 原始署名及本仓库链接；
- **非商业性使用（NC）**：禁止用于任何商业用途；
- **相同方式共享（SA）**：任何衍生作品须以相同的 **CC BY-NC-SA 4.0** 协议开源。
