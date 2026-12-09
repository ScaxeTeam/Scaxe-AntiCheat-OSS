# Scaxe-AntiCheat-OSS

[![License: CC BY-NC-SA 4.0](https://img.shields.io/badge/License-CC%20BY--NC--SA%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by-nc-sa/4.0/deed.zh-hans)

SCAXE 上一代（Legacy）Minecraft 时序行为反作弊模型权重，输入统一为 `[B, 80, 84]`（`float32`），输出单个标量 `green_logit`（`p_green = sigmoid(green_logit)`）。

## 模型列表

| 模型文件 | 架构 | 总参数 | 激活参数 | SHA-256 |
| --- | --- | ---: | ---: | --- |
| [`PRISM-Open-0.7.3-4.8M-A890K.safetensors`](./PRISM-Open-0.7.3-4.8M-A890K.safetensors) | Conformer-MoE (`d=128, L=5, H=8, E=22, top_k=2`) | `4,838,844` | `883,624` | `268bb52945778e5c9e3ff4e042cd85e04774696d376bea21b97eddb27db5a87b` |
| [`PRISM-Open-0.7.1-97K-A9.9K.safetensors`](./PRISM-Open-0.7.1-97K-A9.9K.safetensors) | Nano Conformer Micro-MoE (`d=20, L=3, H=2, E=54, top_k=2`) | `96,612` | `9,928` | `e6cc2b369245be5cfcf391ffe869c8d2277bfeeabb1adc17e0f75324694dd89d` |
| [`PRC-Open-0.5.5-1M.safetensors`](./PRC-Open-0.5.5-1M.safetensors) | Conformer (`d=192, L=4, H=8`) | `983,546` | `983,546` | `91afc7bbaf9c195f39eb6c883f15d9de54d5e7735ace9493e11852a55af9692d` |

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
