<p align="center">
  <img src="./assets/sac-logo.svg" alt="SAC — SCAXE AntiCheat Open Weights" width="260" />
</p>

<h1 align="center">Scaxe-AntiCheat-OSS</h1>

<p align="center">
  <strong>English</strong> | <a href="./README.zh-CN.md">简体中文</a> | <a href="./README.fr.md">Français</a>
</p>

<p align="center">
  <a href="https://creativecommons.org/licenses/by-nc-sa/4.0/">
    <img src="https://img.shields.io/badge/License-CC%20BY--NC--SA%204.0-lightgrey.svg" alt="License: CC BY-NC-SA 4.0" />
  </a>
</p>

<p align="center">
  Open-weight temporal behavioral anti-cheat models for Minecraft by SCAXE (including Legacy <code>[B, 80, 84]</code> models and <code>PRISM-2.6 / Spectra-3.2.x</code> <code>[B, 80, 98]</code> weights), outputting <code>green_logit</code> (<code>p_green = sigmoid(green_logit)</code>).<br />
  Trained primarily on real-world PvP server telemetry with a <strong>heavily mixed player base across touch, keyboard &amp; mouse, and controller</strong> (spanning MCPE/Bedrock <code>0.12 ~ 26.x</code> and MCJE <code>1.7.2+</code>).
</p>

## Model Families

<table>
  <tr>
    <td align="center" valign="top" width="33%">
      <img src="./assets/prc-logo.svg" alt="PRC" width="260" /><br />
      <strong>PRC</strong><br />
      <sub>Dense Conformer Family (Legacy / Open)</sub><br />
      <sub>80-tick / 84-dim input; 1M dense baseline weights.</sub>
    </td>
    <td align="center" valign="top" width="33%">
      <img src="./assets/prism-logo.svg" alt="PRISM" width="260" /><br />
      <strong>PRISM</strong><br />
      <sub>Sparse MoE Family (Legacy / Open)</sub><br />
      <sub>80-tick / 84-dim &amp; 98-dim input; 97K / 4.8M / 5.0M weights.</sub>
    </td>
    <td align="center" valign="top" width="33%">
      <img src="./assets/spectra-logo-v2.svg" alt="Spectra" width="260" /><br />
      <strong>Spectra</strong><br />
      <sub>Active Generation (Partially Open)</sub><br />
      <sub>80-tick / 98-dim input; 3.2.1 / 3.2.2 open weights released.</sub>
    </td>
  </tr>
</table>

## How It Differs from Rule-Based Anti-Cheats

| Dimension | Traditional Rule-Based Anti-Cheat | This Project (Connectionist Temporal Models) |
| --- | --- | --- |
| Detection Paradigm | Hand-tuned thresholds, state machines, or bot honeypots matching known cheat signatures | Learns legitimate player physics distributions over 80 consecutive ticks and outputs legitimate probability `p_green` |
| Closet Cheats &amp; Cross-Input Robustness | Single-axis thresholds often false-flag or miss under mixed touch/KBM/controller play and unstable networks | Jointly models reach, rotation, knockback, and latency in high-dimensional space, catching subtle tweaks and novel variants |
| Iteration Workflow | Requires patching plugin logic rule by rule for each new bypass | Add curated replay samples, retrain, and hot-swap the weight file without rewriting core plugin logic |
| Intended Scope | Excels at hard physical invariants (phase/noclip, invalid packets, through-wall block breaking, out-of-combat scaffold) | Excels at live PvP combat behavior detection; recommended alongside basic server-side physical sanity checks |

## Why This Works Against Cheats

Cheats are easy to disguise on any single metric (e.g., `3.15m` reach or `85%` velocity), but almost impossible to disguise across **coupled 4-second physics**:

- **Learns human physics, not cheat blacklists**: Every 80-tick window captures how movement, aim dynamics, knockback arcs, hit timing, and network jitter co-evolve. A real player's lag spike leaves matching footprints across latency, packet gaps, and backtrack distance; a stealth cheat breaks those hidden correlations even when no single rule triggers.
- **Specialized MoE experts for mixed platforms**: Sparse `Top-2` SwiGLU Mixture-of-Experts lets different micro-experts handle touch free-tap, KBM flicks, controller turns, and high-ping knockback without blurring boundaries — while keeping active parameters small enough for live 20 TPS servers.
- **Multi-core consensus + 16–24s memory + capped SPRT**: `Spectra` combines heterogeneous specialist cores (e.g., spectral/frequency + physics world-model + deep-conv pulse cues) with a cross-window **Swarm Queen** (`320t / 480t`) and an **asymmetric-decay SPRT** ledger. One weird lag window is strictly capped and decays back to zero; sustained or intermittent cheating accumulates evidence and gets caught reliably.

For a clear, intuitive walkthrough mapped directly to the classes in [`model.py`](./model.py), see **[ARCHITECTURE.md](./ARCHITECTURE.md)** ([简体中文](./ARCHITECTURE.zh-CN.md) | [Français](./ARCHITECTURE.fr.md)).

<p align="center">
  <img src="./assets/anim-sprt-vs-rules.gif" alt="Lag Spike vs Stealth Cheat SPRT" width="760" />
</p>

## Benchmarks

All metrics below are evaluated on the same zero-leakage, cross-platform live blind test set (match-level deduplicated evaluation: 84-dim Legacy weights use default multi-window VL verdicts; PRISM-2.6 and Spectra use SPRT / Swarm verdicts):

| Model | Status | False Positive Rate (FPR) | Overall Recall | Stealth / Novel Bypass Recall | Precision | Overall F1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `PRISM-Open-0.7.1-97K-A9.9K` | Open | `2.77%` | `32.0%` | `36.7%` | `76.2%` | `45.1%` |
| `PRISM-Open-0.7.3-4.8M-A890K` | Open | `1.39%` | `27.0%` | `13.3%` | `84.4%` | `40.9%` |
| `PRISM-Open-2.6-Plus1-5.0M-A1.06M` | **Open** | `4.16%` | `66.0%` | `36.7%` | `81.5%` | `72.9%` |
| `Spectra-Open-3.2.1-15.7M-A4.2M` | **Open** | `0.83%` | `65.0%` | `36.7%` | `95.6%` | `77.4%` |
| `Spectra-Open-3.2.2-15.1M-A3.7M` | **Open** | `0.55%` | `73.0%` | `56.7%` | `97.3%` | `83.4%` |
| `Spectra-3.3` | Proprietary | `1.66%` | `74.0%` | `63.3%` | `92.5%` | `82.2%` |
| `Spectra-3.4` | Proprietary | `1.11%` | `71.0%` | `56.7%` | `94.7%` | `81.1%` |
| `Spectra-3.5` | Proprietary | `2.49%` | `79.0%` | `76.7%` | `89.8%` | `84.0%` |
| `Spectra-3.5.1` | Proprietary | **`0.28%`** | `77.0%` | `80.0%` | `98.7%` | `86.5%` |
| `Spectra-4` | Proprietary | **`0.28%`** | **`85.0%`** | **`90.0%`** | **`98.8%`** | **`91.4%`** |

> **Note**: `Spectra-Open-3.2.2-15.1M-A3.7M` is based on `Spectra-Open-3.2.1` and distilled from `Spectra-4.1` (a post-training update to `Spectra-4`).

<p align="center">
  <img src="./assets/anim-evolution.gif" alt="PRISM to Spectra-4 Evolution" width="760" />
</p>

## Open Weights

| Weight File | Family | Input | Architecture | Total Params | Active Params | SHA-256 |
| --- | --- | :---: | --- | ---: | ---: | --- |
| [`Spectra-Open-3.2.2-15.1M-A3.7M.safetensors`](./Spectra-Open-3.2.2-15.1M-A3.7M.safetensors) | Spectra | `80×98` | DualCore mHC-4 Looped MoE (`PhysFFT 7.0M + WorldPhys 8.1M`) | `15,120,371` | `3,656,743` | `fb887da4fefbac27b51849f2cc0f3acbb3eaa8f7df8a5815504e5e707770a85f` |
| [`Spectra-Open-3.2.1-15.7M-A4.2M.safetensors`](./Spectra-Open-3.2.1-15.7M-A4.2M.safetensors) | Spectra | `80×98` | DualCore mHC-4 Looped MoE (`PhysFFT 7.0M + WorldPhys 8.1M`) + `Swarm-320t (0.57M)` | `15,685,973` | `4,222,345` | `ac1a83068106d0c2827430cad42cbf9dc4d594213ff0f08517951a2b6657e383` |
| [`PRISM-Open-2.6-Plus1-5.0M-A1.06M.safetensors`](./PRISM-Open-2.6-Plus1-5.0M-A1.06M.safetensors) | PRISM | `80×98` | Split-Head RoPE+RelBias SwiGLU MoE (`d=128, C=5, A=2, E=22, top_k=2`) | `4,971,972` | `1,057,072` | `c4de55a3b3ca222e5a87e7a1d3d7d41068a77bb8eee2b1534916ae5b551bcdda` |
| [`PRISM-Open-0.7.3-4.8M-A890K.safetensors`](./PRISM-Open-0.7.3-4.8M-A890K.safetensors) | PRISM | `80×84` | Conformer-MoE (`d=128, L=5, H=8, E=22, top_k=2`) | `4,838,844` | `883,624` | `268bb52945778e5c9e3ff4e042cd85e04774696d376bea21b97eddb27db5a87b` |
| [`PRISM-Open-0.7.1-97K-A9.9K.safetensors`](./PRISM-Open-0.7.1-97K-A9.9K.safetensors) | PRISM | `80×84` | Nano Conformer Micro-MoE (`d=20, L=3, H=2, E=54, top_k=2`) | `96,612` | `9,928` | `e6cc2b369245be5cfcf391ffe869c8d2277bfeeabb1adc17e0f75324694dd89d` |
| [`PRC-Open-0.5.5-1M.safetensors`](./PRC-Open-0.5.5-1M.safetensors) | PRC | `80×84` | Conformer (`d=192, L=4, H=8`) | `983,546` | `983,546` | `91afc7bbaf9c195f39eb6c883f15d9de54d5e7735ace9493e11852a55af9692d` |

## Inference & Export

Requirements: `torch`, `numpy` ([`model.py`](./model.py) includes a built-in FP32/FP16 `.safetensors` reader, so the external `safetensors` package is not required).

```bash
python model.py Spectra-Open-3.2.1-15.7M-A4.2M.safetensors
python model.py PRISM-Open-0.7.3-4.8M-A890K.safetensors --export-onnx prism_073.onnx
```

```python
import torch
from model import load_model, predict_green_prob

# 1) Spectra-Open-3.2.1 (80x98, supports single-window DualCore fusion or full-match Swarm-320t sequence inference)
model, _ = load_model("Spectra-Open-3.2.1-15.7M-A4.2M.safetensors")
x_seq = torch.zeros(6, 80, 98, dtype=torch.float32)  # 6 consecutive windows
p_single = predict_green_prob(model, x_seq)          # Single-window DualCore fused probability [6]
swarm_logits, gate_logits = model.score_sequence(x_seq)  # Swarm-320t cross-window refined logits [6]

# 2) Legacy models (80x84)
legacy, _ = load_model("PRISM-Open-0.7.3-4.8M-A890K.safetensors")
p_green = predict_green_prob(legacy, torch.zeros(1, 80, 84, dtype=torch.float32)).item()
```

## Plugin Integration

See [INTEGRATION.md](./INTEGRATION.md) ([简体中文](./INTEGRATION.zh-CN.md) | [Français](./INTEGRATION.fr.md)).

## License

This repository is licensed under **[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)** (Attribution-NonCommercial-ShareAlike 4.0 International). See [`LICENSE`](./LICENSE) for full terms:

- **Attribution (BY)**: Any redistribution or derivative work must credit **SCAXE Team** and link back to this repository.
- **NonCommercial (NC)**: Commercial use is prohibited.
- **ShareAlike (SA)**: Any derivative works must be distributed under the same **CC BY-NC-SA 4.0** license.
