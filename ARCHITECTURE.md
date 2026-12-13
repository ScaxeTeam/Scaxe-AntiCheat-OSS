# How PRISM & Spectra Work

<p align="left">
  <strong>English</strong> | <a href="./ARCHITECTURE.zh-CN.md">简体中文</a> | <a href="./ARCHITECTURE.fr.md">Français</a> &nbsp;|&nbsp; <a href="./README.md">Back to README</a>
</p>

This document explains how **PRC**, **PRISM**, and **Spectra** detect combat cheats — written so server owners and players can follow the intuition easily, while ML and plugin engineers can map every concept directly to [`model.py`](./model.py).

> **Scope note**: Open-weight modules (`PRC-0.5.5`, `PRISM-0.7.x`, `PRISM-2.6-Plus1`, `Spectra-Open-3.2.1`) are described down to their exact classes in `model.py`. Proprietary generations (`Spectra-3.5.1`, `Spectra-4`) are described at the architectural level without exposing private training recipes or closed telemetry schemas.

---

## 1. The Core Idea: Learn "What Human Physics Looks Like"

Traditional anti-cheats act like a **checklist of forbidden symptoms**:
- *"If hit distance > 3.05m, flag Reach."*
- *"If yaw delta > 60° on hit, flag KillAura."*
- *"If knockback < 50%, flag Velocity."*

On a modern mixed server (touchscreen + keyboard/mouse + controller, spanning MCPE/Bedrock `0.12 ~ 26.x` and MCJE `1.7.2+` over real residential networks), single-axis rules hit a wall:
- Raise the threshold to stop false-banning mobile free-tap players or 150ms lag spikes → stealth cheats (`3.15m` reach, `85%` velocity, soft aim-assist) walk straight through.
- Tighten the threshold to catch closet cheats → legitimate players get kicked mid-fight.

**PRISM and Spectra flip the question around.** Instead of enumerating cheat signatures, the network reads **80 consecutive ticks (4.0 seconds @ 20 TPS)** of synchronized combat physics — movement, relative geometry, aim dynamics, knockback response, hit timing, and network jitter — and learns the joint probability distribution of **legitimate human play**. It outputs a single scalar:

```text
green_logit  --->  p_green = sigmoid(green_logit) ∈ (0, 1)
                   (~1.0 = looks completely legit, ~0.0 = physically unnatural)
```

Why does joint high-dimensional modeling work so much better? Because a real player's lag spike, knockback arc, mouse flick, and touchscreen tap **obey coupled physical cause-and-effect**:
- A legitimate `3.15m` hit during a 120ms ping spike leaves a matching trail across `ping_ms`, `packet_gap_ticks`, target retreat velocity, and 4-tick backtrack distance (`eye_aabb_hit_bt4`).
- A subtle `3.15m` Reach or soft Aimbot breaks those subtle cross-channel correlations — even when no single axis exceeds an obvious static rule.

<p align="center">
  <img src="./assets/anim-physics-coupling.gif" alt="Lag Backtrack vs Reach" width="760" />
</p>

---

## 2. End-to-End Inference Pipeline

No neural network ever runs on the game server's main tick thread.

<p align="center">
  <img src="./assets/anim-pipeline.gif" alt="Spectra End-to-End Pipeline" width="760" />
</p>

```text
[Server Main Thread (20 TPS)]
  └─ Per-player 80-tick ring buffer (4.0s)
       └─ Every 40 ticks (2.0s stride), copy float32 matrix [80, D] off-thread
            │
            ▼
[Async Inference Engine (Python / ONNX / C++ Native)]
  ├─ Stage 1: Single-Window Specialist Core(s)
  │    ├─ PRC / PRISM: 1 core  ──► window green_logit
  │    └─ Spectra:     2~3 heterogeneous cores (Council) ──► window embeddings + logits
  │
  ├─ Stage 2: Cross-Window Swarm Queen (Spectra only)
  │    └─ Reads last K overlapping windows (7 windows = 320t / 16s in 3.2.1;
  │       up to 11 windows = 480t / 24s in 3.5+ / 4) ──► sequence-refined logit
  │
  └─ Stage 3: Asymmetric-Decay SPRT Accumulator
       └─ Caps any single window's damage, decays on legit windows,
          and triggers warn / kick only when sustained evidence crosses threshold
```

---

## 3. Inside the Architecture (Intuition + Exact Mechanics)

Below is every major building block you will find in [`model.py`](./model.py), from bottom to top.

### 3.1 Physics Stems & Numeric Embeddings (`_PhysicsStemV2` / `_PhysicsStemV3`)
- **Intuition**: Raw numbers like `2.98m` vs `3.12m` look almost identical to a plain linear layer, even though `3.00m` is a sharp physical boundary in Minecraft. A dedicated physics stem acts like a set of calibrated instruments before the main brain reads the scene.
- **Mechanics**:
  - Per-feature standardization (`in_mean`, `in_inv_std`) stabilizes wildly different scales (`ping_ms` in hundreds vs `speed` in `0.28 blocks/tick`).
  - **Continuous numeric embeddings (PLE-style projections)** expand scalar measurements into richer nonlinear basis functions so sharp boundaries (reach limits, zero-KB cliffs, yaw-snap thresholds) become linearly separable early.
  - In `Spectra-Open-3.2.1`, **`_PhysicsStemV2`** (for the `PhysFFT` core) additionally extracts **frequency-domain spectral energy (FFT magnitudes)** over the 80-tick window to surface unnatural clicking/strafing periodicity, while **`_PhysicsStemV3`** (for the `WorldPhys` core) pairs kinematic projections with a lightweight physics predictor.

### 3.2 Local Convolution + Split-Head Attention (`_DenseResConvSiLU` + `_SplitHeadRoPERelBiasAttn`)
- **Intuition**: Combat has two totally different timescales happening at once:
  1. **Micro-mechanics (1–5 ticks)**: Did the player actually take knockback 2 ticks after getting hit? Did their pitch snap 80° in a single 50ms frame?
  2. **Macro-rhythm (1–4 seconds)**: Does their strafe/aim/click cadence match human reaction and hand coordination?
- **Mechanics**:
  - **Depthwise/residual temporal convolutions** run first to capture sharp local derivatives, jitter, and micro-bursts.
  - **Split-Head Attention** (introduced in `PRISM26SplitHeadMoE` and inherited by all `Spectra` cores) splits the attention heads into two roles:
    - **RoPE heads (Rotary Position Embeddings)** handle smooth, phase-aware long-range rhythm across the 80-tick window;
    - **Learned Relative-Position Bias heads** capture crisp, exact offset relationships (e.g., *tick `t` damage event* → *ticks `t+1 .. t+6` knockback response*).

### 3.3 Sparse SwiGLU Mixture-of-Experts (`_SwiGLUBias` + `Top-2` Routing)
- **Intuition**: A touchscreen player tapping freely on a phone, a PC player jitter-clicking with a mouse, and a high-ping player getting juggled in mid-air look completely different — forcing one small dense FFN to memorize all of them blurs the decision boundary. MoE lets the network train **dozens of specialized sub-brains ("experts")**, and for each tick it wakes up only the **2 most relevant experts**.
- **Mechanics**:
  - A lightweight router projects each token to `E` experts (`E = 20 ~ 54` depending on model) and selects **`top_k = 2`** SwiGLU experts (plus a always-on shared FFN in newer cores).
  - Result: huge representational capacity at tiny CPU inference cost — for example, `PRISM-Open-2.6-Plus1` holds **`5.0M`** parameters while activating only **`1.06M`** per tick; `Spectra-Open-3.2.1` holds **`15.7M`** while activating **`4.2M`**.

<p align="center">
  <img src="./assets/anim-moe-routing.gif" alt="Sparse Top-2 MoE Routing" width="760" />
</p>

### 3.4 Multi-Stream Residuals, Looped Depth & Physical World Model (`_MHCStreamMixer`, `_SpectraLoopCore`, `_LegitWorldModel`)
- **Intuition**: A single forward pass can miss subtle contradictions that only appear when you cross-check multiple hypotheses ("Was that hit too far *given* their ping *and* knockback?").
- **Mechanics** (in `Spectra-Open-3.2.1` and `Spectra-3.x`):
  - **`_MHCStreamMixer` (Multi-stream Hyper-Connections, `mHC-4`)** maintains parallel residual streams so fine-grained physical channels don't get overwritten by global context.
  - **Looped Attention (`_SpectraLoopCore`)** re-runs the attention/MoE reasoning block `loop_steps` times with shared weights — giving deeper multi-step reasoning without exploding file size.
  - **`_LegitWorldModel`** predicts physically expected next-tick motion/state transitions; discrepancies between predicted legit physics and observed telemetry act as an internal physics-violation signal.

### 3.5 Heterogeneous Multi-Core Council (`SpectraDualCoreSwarm` → `Spectra-4` TriCore)
- **Intuition**: Instead of trusting one judge, **Spectra convenes a panel of judges with deliberately different architectures**:
  - In **`Spectra-Open-3.2.1` (DualCore)**:
    - **`PhysFFT` (7.0M)** watches temporal + spectral/frequency cues;
    - **`WorldPhys` (8.1M)** watches kinematic transitions + internal physics world-model consistency.
  - In **`Spectra-4` (TriCore, proprietary)**:
    - Two deep looped reasoning cores (**Titan** + **Omni**) handle complex, multi-second behavioral and physical consistency;
    - A third **non-looped deep-convolution pulse core (PulseV2)** runs without recurrent looping so sharp single-tick snaps, brief aim-lock bursts, and subtle packet-timing pulses never get smoothed out.
- **Why diversity matters**: A false positive caused by an unusual legit playstyle rarely fools all heterogeneous architectures simultaneously, whereas a genuine cheat leaves footprints across multiple views.

### 3.6 Cross-Window `Swarm` Queen (`_SwarmQueen`)
- **Intuition**: Four seconds is too short to judge a close call. A legit player can suffer one ugly 200ms network hiccup in a single window; a closet cheater can look completely clean for 3 seconds and toggle for 1 second.
- **Mechanics**:
  - As sliding windows arrive every 40 ticks (2 seconds), the engine keeps the last **`K` window embeddings** per player:
    - `Spectra-Open-3.2.1`: `K = 7` windows → **`320 ticks` (16 seconds)**;
    - `Spectra-3.5+ / Spectra-4`: up to `K = 11` windows → **`480 ticks` (24 seconds)**.
  - A compact multi-head Transformer (**Swarm Queen**) attends *across windows*, seeing the full trajectory of the fight — distinguishing an isolated lag spike surrounded by clean play from a recurring cheat pattern.

<p align="center">
  <img src="./assets/anim-swarm-memory.gif" alt="Single Window vs Swarm Cross-Window Memory" width="760" />
</p>

### 3.7 Asymmetric-Decay SPRT (Why One Lag Spike Never Solo-Kicks)
- **Intuition**: Think of **SPRT (Sequential Probability Ratio Test)** as an **evidence ledger with a strict speed limit**:
  - One bad window can deposit **at most `cap`** points — strictly lower than `kick_thr` (or requiring consecutive confirmation), so a single weird jump-pad combo or ping spike **cannot** instantly kick a player.
  - Every normal window steadily drains the ledger (`decay_floor < 0`) back down to `0`.
  - A real cheater keeps feeding negative `green_logit` windows, filling the ledger smoothly past `warn_thr` and `kick_thr` within a few windows.
- **Mechanics** (exact formula in [`INTEGRATION.md`](./INTEGRATION.md)):
  ```python
  step = -q_lg - drift
  step = max(step, decay_floor) if step < 0.0 else min(step, cap)
  sprt = max(0.0, sprt + step)
  ```
  The **asymmetry** (`|decay_floor| < cap`) is deliberate: it lets genuine intermittent/toggle cheaters accumulate evidence over a 15–30 second fight while still ensuring legit players recover cleanly to zero.

<p align="center">
  <img src="./assets/anim-sprt-vs-rules.gif" alt="Lag Spike vs Stealth Cheat SPRT" width="760" />
</p>

---

## 4. Architecture Evolution (`PRC` → `PRISM` → `Spectra-3.x` → `Spectra-4`)

| Generation | Representative Model | Input | Core Architecture | What Bottleneck It Solved | Blind FPR | Blind F1 |
| --- | --- | :---: | --- | --- | ---: | ---: |
| **Gen 1: PRC** | `PRC-Open-0.5.5-1M` | `80×84` | Dense Conformer (`0.98M`) | Proved end-to-end 80-tick temporal detection works without static cheat rules | — | — |
| **Gen 2: PRISM** | `PRISM-Open-0.7.x` → `2.6-Plus1` | `80×84` → `80×98` | Sparse MoE → **Split-Head (RoPE+RelBias) SwiGLU MoE** (`5.0M / A1.06M`) | Scaled capacity for mixed touch/KBM/controller play at low CPU cost; added 4-tick backtrack & ray geometry (`98d`) | `4.16%` | `72.9%` |
| **Gen 3: Spectra-3.x** | `Spectra-Open-3.2.1` → `Spectra-3.5.1` | `80×98` → expanded | **Heterogeneous Council + mHC/Loop + WorldModel + Swarm Queen (320t/480t) + Asymmetric SPRT** | Eliminated single-window lag false positives; jumped stealth bypass recall from `36.7%` → `80.0%` while cutting FPR to `0.28%` | `0.83%` → `0.28%` | `77.4%` → `86.5%` |
| **Gen 4: Spectra-4** | `Spectra-4` (Production) | High-dim physics & network telemetry | **TriCore Heterogeneous Council** (deep looped cores + non-looped deep-conv pulse core) + **480t Consensus Swarm Queen** + calibrated SPRT | Separated subtle network jitter / mobile playstyles from stealth aimbot, soft reach, and micro-velocity cheats | **`0.28%`** | **`91.4%`** |

<p align="center">
  <img src="./assets/anim-evolution.gif" alt="Four Generations Evolution" width="760" />
</p>

---

## 5. Practical Boundaries: What AI Should (and Shouldn't) Handle

Connectionist temporal models are **not** meant to replace every deterministic sanity check on a Minecraft server:
- **Best handled by PRISM / Spectra**: live PvP combat integrity — subtle Reach (`3.1m–3.4m`), soft Aimbot / Hitbox / KillAura, partial Anti-Knockback (`Velocity`), subtle combat Timer/Speed, and novel bypass combinations across mixed devices.
- **Best handled by lightweight deterministic checks**: hard physical invariants that have zero ambiguity — phase/noclip through solid blocks, impossible packet fields, creative/spectator exploits, and sustained out-of-combat Fly / Scaffold.

Combining a few simple physical invariants with **Spectra** for combat gives the highest real-world detection rate with minimal maintenance and near-zero false positives.
