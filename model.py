#!/usr/bin/env python3
"""Standalone PyTorch inference & ONNX export for Scaxe-AntiCheat-OSS models.

Supported checkpoints (auto-detected from safetensors __metadata__):
  - Spectra-Open-3.2.2-15.1M-A3.7M.safetensors (spectra-dualcore,       98-dim, 15,120,371 total / 3,656,743 active)
  - Spectra-Open-3.2.1-15.7M-A4.2M.safetensors (spectra-dualcore-swarm, 98-dim, 15,685,973 total / 4,222,345 active)
  - PRISM-Open-2.6-Plus1-5.0M-A1.06M.safetensors (prism-2.6-splithead-moe, 98-dim, 4,971,972 total / 1,057,072 active)
  - PRISM-Open-0.7.3-4.8M-A890K.safetensors    (conformer-moe,          84-dim,  4,838,844 total /   883,624 active)
  - PRISM-Open-0.7.1-97K-A9.9K.safetensors     (nano-conformer-micro-moe, 84-dim,   96,612 total /     9,928 active)
  - PRC-Open-0.5.5-1M.safetensors              (conformer,              84-dim,    983,546 params)

Usage:
  python model.py Spectra-Open-3.2.1-15.7M-A4.2M.safetensors
  python model.py PRISM-Open-0.7.3-4.8M-A890K.safetensors --export-onnx prism_073.onnx
"""
from __future__ import annotations

import argparse
import json
import math
import struct
import time
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SEQUENCE_LENGTH = 80
INPUT_DIM = 84

FEATURE_NAMES_84: Tuple[str, ...] = (
    # 0..18: Per-tick kinematics, relative geometry & player state
    "distance_to_target",
    "relative_forward",
    "relative_strafe",
    "relative_y",
    "yaw_error_to_target",
    "pitch",
    "yaw_delta",
    "pitch_delta",
    "horizontal_speed",
    "vertical_speed",
    "self_forward_speed",
    "self_strafe_speed",
    "target_forward_speed",
    "target_strafe_speed",
    "on_ground",
    "target_on_ground",
    "sprinting",
    "health",
    "target_health",
    # 19..36: Per-tick combat, knockback, network & utility events
    "attack_attempt",
    "accepted_hit",
    "hit_distance",
    "hit_horizontal_distance",
    "hit_vertical_delta",
    "hit_vertical_abs",
    "last_attack_age_ticks",
    "last_hurt_age_ticks",
    "post_hurt_motion_x",
    "post_hurt_motion_y",
    "post_hurt_motion_z",
    "packet_gap_ticks",
    "ping_ms",
    "tps",
    "block_place_count",
    "block_break_count",
    "use_item_count",
    "held_change_count",
    # 37..61: Window-level aggregate combat & movement statistics (broadcast across 80 ticks)
    "agg_accepted_hit_count",
    "agg_accepted_hit_ratio",
    "agg_hit_distance_median",
    "agg_hit_distance_p75",
    "agg_hit_distance_p90",
    "agg_hit_distance_p95",
    "agg_hit_distance_p99",
    "agg_hit_distance_max",
    "agg_hit_horizontal_distance_median",
    "agg_hit_horizontal_distance_p95",
    "agg_hit_horizontal_distance_max",
    "agg_hit_vertical_abs_median",
    "agg_hit_vertical_abs_p95",
    "agg_hit_vertical_abs_max",
    "agg_hit_distance_over_3_0_ratio",
    "agg_hit_distance_over_3_2_ratio",
    "agg_hit_distance_over_3_5_ratio",
    "agg_hit_distance_over_3_7_ratio",
    "agg_hit_distance_over_4_0_ratio",
    "agg_distance_median",
    "agg_horizontal_speed_p95",
    "agg_block_place_count",
    "agg_block_break_count",
    "agg_use_item_count",
    "agg_held_change_count",
    # 62..71: Held item family one-hot
    "held_none",
    "held_weapon",
    "held_tool",
    "held_heal",
    "held_block",
    "held_bucket",
    "held_rod",
    "held_bow",
    "held_projectile",
    "held_web",
    # 72..83: V2 physics-calibrated KB & acceleration features
    "expected_kb_h",
    "expected_kb_v",
    "expected_kb_known",
    "kb_ratio_h",
    "kb_ratio_v",
    "kb_motion_align",
    "speed_accel_h",
    "speed_accel_v",
    "yaw_accel",
    "pitch_accel",
    "aim_error_delta",
    "agg_kb_ratio_h_median",
)

FEATURE_NAMES_98: Tuple[str, ...] = FEATURE_NAMES_84 + (
    # 84..97: V3.1 Eye-to-AABB backtrack reach & ray-miss / hit-yaw geometry features
    "eye_aabb_dist",
    "eye_aabb_hit_dist",
    "eye_aabb_hit_bt4",
    "agg_eye_aabb_bt4_p95",
    "agg_eye_aabb_bt4_max",
    "agg_eye_aabb_bt4_over_3_0_ratio",
    "hit_ray_bt4_miss",
    "hit_yaw_err_abs",
    "agg_hit_ray_miss_p90",
    "agg_hit_ray_miss_max",
    "agg_hit_ray_miss_over_0_25_ratio",
    "agg_hit_yaw_err_p90",
    "agg_hit_yaw_err_over_25_ratio",
    "agg_hit_ray_miss_median",
)


# ---------------------------------------------------------------------------
# 1. PRC-Open-0.5.5-1M (Dense Conformer)
# ---------------------------------------------------------------------------
class _ResConvBlock(nn.Module):
    def __init__(self, channels: int, dilation: int):
        super().__init__()
        self.norm = nn.LayerNorm(channels)
        self.conv1 = nn.Conv1d(channels, channels, kernel_size=3, padding=dilation, dilation=dilation)
        self.pw2 = nn.Linear(channels, channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x).transpose(1, 2)
        h = F.gelu(self.conv1(h), approximate="none").transpose(1, 2)
        return x + self.pw2(h)


class _DenseConformerAttn(nn.Module):
    def __init__(self, d_model: int, heads: int, sequence_length: int):
        super().__init__()
        self.d_model = d_model
        self.heads = heads
        self.norm1 = nn.LayerNorm(d_model)
        self.in_proj_weight = nn.Parameter(torch.empty(d_model * 3, d_model))
        self.in_proj_bias = nn.Parameter(torch.zeros(d_model * 3))
        self.rel_pos_bias = nn.Parameter(torch.zeros(heads, sequence_length * 2 - 1))
        self.out_proj = nn.Linear(d_model, d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.linear1 = nn.Linear(d_model, d_model * 3)
        self.linear2 = nn.Linear(d_model * 3, d_model)

        pos = torch.arange(sequence_length, dtype=torch.long)
        rel_idx = pos.unsqueeze(0) - pos.unsqueeze(1) + (sequence_length - 1)
        self.register_buffer("rel_index", rel_idx, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, _ = x.shape
        head_dim = self.d_model // self.heads
        h = self.norm1(x)
        q, k, v = F.linear(h, self.in_proj_weight, self.in_proj_bias).chunk(3, dim=-1)
        q = q.view(b, t, self.heads, head_dim).transpose(1, 2)
        k = k.view(b, t, self.heads, head_dim).transpose(1, 2)
        v = v.view(b, t, self.heads, head_dim).transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(head_dim)
        bias = self.rel_pos_bias[:, self.rel_index[:t, :t]].unsqueeze(0)
        ctx = torch.matmul(torch.softmax(scores + bias, dim=-1), v)
        ctx = ctx.transpose(1, 2).contiguous().view(b, t, self.d_model)
        x = x + self.out_proj(ctx)
        h2 = self.norm2(x)
        return x + self.linear2(F.gelu(self.linear1(h2), approximate="none"))


class PRCConformer(nn.Module):
    """Dense Conformer (PRC-Open-0.5.5-1M)."""

    def __init__(self, input_dim: int = 84, sequence_length: int = 80, d_model: int = 192, heads: int = 8, layers: int = 4):
        super().__init__()
        self.stem_proj = nn.Linear(input_dim, d_model)
        self.stem_norm = nn.LayerNorm(d_model)
        self.conv_blocks = nn.ModuleList([_ResConvBlock(d_model, dilation=1 << b) for b in range(layers)])
        self.conformer_attn = _DenseConformerAttn(d_model, heads, sequence_length)
        self.pool_norm = nn.LayerNorm(d_model)
        self.pool_gate = nn.Linear(d_model, 1)
        self.final_norm = nn.LayerNorm(d_model * 2)
        self.head = nn.Linear(d_model * 2, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem_norm(self.stem_proj(x))
        for blk in self.conv_blocks:
            x = blk(x)
        x = self.conformer_attn(x)
        h = self.pool_norm(x)
        gate_w = torch.softmax(self.pool_gate(h), dim=1)
        pooled = self.final_norm(torch.cat([(h * gate_w).sum(dim=1), h.amax(dim=1)], dim=-1))
        return self.head(pooled)


# ---------------------------------------------------------------------------
# 2. PRISM-Open-0.7.3-4.8M-A890K (Window-Routed Sparse MoE-Conformer)
# ---------------------------------------------------------------------------
class _MoEAttnTrunk(nn.Module):
    def __init__(self, d_model: int, heads: int, sequence_length: int):
        super().__init__()
        self.d_model = d_model
        self.heads = heads
        self.norm1 = nn.LayerNorm(d_model)
        self.in_proj_weight = nn.Parameter(torch.empty(d_model * 3, d_model))
        self.in_proj_bias = nn.Parameter(torch.zeros(d_model * 3))
        self.rel_pos_bias = nn.Parameter(torch.zeros(heads, sequence_length * 2 - 1))
        self.out_proj = nn.Linear(d_model, d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.shared_linear1 = nn.Linear(d_model, d_model * 2)
        self.shared_linear2 = nn.Linear(d_model * 2, d_model)

        pos = torch.arange(sequence_length, dtype=torch.long)
        rel_idx = pos.unsqueeze(0) - pos.unsqueeze(1) + (sequence_length - 1)
        self.register_buffer("rel_index", rel_idx, persistent=False)

    def attend(self, x: torch.Tensor) -> torch.Tensor:
        b, t, _ = x.shape
        head_dim = self.d_model // self.heads
        h = self.norm1(x)
        q, k, v = F.linear(h, self.in_proj_weight, self.in_proj_bias).chunk(3, dim=-1)
        q = q.view(b, t, self.heads, head_dim).transpose(1, 2)
        k = k.view(b, t, self.heads, head_dim).transpose(1, 2)
        v = v.view(b, t, self.heads, head_dim).transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(head_dim)
        bias = self.rel_pos_bias[:, self.rel_index[:t, :t]].unsqueeze(0)
        ctx = torch.matmul(torch.softmax(scores + bias, dim=-1), v)
        ctx = ctx.transpose(1, 2).contiguous().view(b, t, self.d_model)
        return x + self.out_proj(ctx)

    def shared_ffn(self, h2: torch.Tensor) -> torch.Tensor:
        return self.shared_linear2(F.gelu(self.shared_linear1(h2), approximate="none"))


class _SequenceExpert(nn.Module):
    def __init__(self, d_model: int):
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_model * 4)
        self.linear2 = nn.Linear(d_model * 4, d_model)

    def forward(self, h2: torch.Tensor) -> torch.Tensor:
        return self.linear2(F.gelu(self.linear1(h2), approximate="none"))


class _HeadExpert(nn.Module):
    def __init__(self, d_model: int):
        super().__init__()
        p = d_model * 2
        self.fc1 = nn.Linear(p, p)
        self.fc2 = nn.Linear(p, 1)

    def forward(self, pooled: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(pooled), approximate="none"))


class PRISMConformerMoE(nn.Module):
    """Window-Routed Sparse MoE-Conformer (PRISM-Open-0.7.3-4.8M-A890K)."""

    def __init__(
        self,
        input_dim: int = 84,
        sequence_length: int = 80,
        d_model: int = 128,
        heads: int = 8,
        layers: int = 5,
        num_experts: int = 22,
        top_k: int = 2,
    ):
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        self.stem_proj = nn.Linear(input_dim, d_model)
        self.stem_norm = nn.LayerNorm(d_model)
        self.conv_blocks = nn.ModuleList([_ResConvBlock(d_model, dilation=1 << b) for b in range(layers)])
        self.conformer_attn = _MoEAttnTrunk(d_model, heads, sequence_length)
        self.moe_router_norm = nn.LayerNorm(d_model * 2)
        self.moe_router = nn.Linear(d_model * 2, num_experts)
        self.moe_experts = nn.ModuleList([_SequenceExpert(d_model) for _ in range(num_experts)])
        self.pool_norm = nn.LayerNorm(d_model)
        self.pool_gate = nn.Linear(d_model, 1)
        self.final_norm = nn.LayerNorm(d_model * 2)
        self.shared_head = nn.Linear(d_model * 2, 1)
        self.head_router = nn.Linear(d_model * 2, num_experts)
        self.head_experts = nn.ModuleList([_HeadExpert(d_model) for _ in range(num_experts)])

    def _route(self, logits: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        probs = torch.softmax(logits, dim=-1)
        vals, idx = torch.topk(probs, self.top_k, dim=-1, largest=True, sorted=True)
        weights = vals / vals.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        return idx, weights

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem_norm(self.stem_proj(x))
        for blk in self.conv_blocks:
            x = blk(x)
        x = self.conformer_attn.attend(x)
        h2 = self.conformer_attn.norm2(x)
        shared_out = self.conformer_attn.shared_ffn(h2)

        summary = torch.cat([h2.mean(dim=1), h2.amax(dim=1)], dim=-1)
        seq_idx, seq_w = self._route(self.moe_router(self.moe_router_norm(summary)))

        # Gather Top-K expert weights (ONNX-friendly and sparse O(K) compute)
        sw1 = torch.stack([e.linear1.weight for e in self.moe_experts], dim=0)[seq_idx]
        sb1 = torch.stack([e.linear1.bias for e in self.moe_experts], dim=0)[seq_idx]
        sw2 = torch.stack([e.linear2.weight for e in self.moe_experts], dim=0)[seq_idx]
        sb2 = torch.stack([e.linear2.bias for e in self.moe_experts], dim=0)[seq_idx]
        e_mid = F.gelu(torch.einsum("btd,bkfd->bktf", h2, sw1) + sb1.unsqueeze(2), approximate="none")
        e_out = torch.einsum("bktf,bkdf->bktd", e_mid, sw2) + sb2.unsqueeze(2)
        moe_seq = torch.einsum("bk,bktd->btd", seq_w, e_out)

        seq_x = x + shared_out + moe_seq
        hp = self.pool_norm(seq_x)
        gate_w = torch.softmax(self.pool_gate(hp), dim=1)
        pooled = self.final_norm(torch.cat([(hp * gate_w).sum(dim=1), hp.amax(dim=1)], dim=-1))

        head_idx, head_w = self._route(self.head_router(pooled))
        hw1 = torch.stack([e.fc1.weight for e in self.head_experts], dim=0)[head_idx]
        hb1 = torch.stack([e.fc1.bias for e in self.head_experts], dim=0)[head_idx]
        hw2 = torch.stack([e.fc2.weight for e in self.head_experts], dim=0)[head_idx]
        hb2 = torch.stack([e.fc2.bias for e in self.head_experts], dim=0)[head_idx]
        h_mid = F.gelu(torch.einsum("bp,bkhp->bkh", pooled, hw1) + hb1, approximate="none")
        h_out = torch.einsum("bkh,bkoh->bko", h_mid, hw2) + hb2
        moe_logit = (head_w.unsqueeze(-1) * h_out).sum(dim=1)

        return self.shared_head(pooled) + moe_logit


# ---------------------------------------------------------------------------
# 3. PRISM-Open-0.7.1-97K-A9.9K (Nano Conformer Micro-MoE)
# ---------------------------------------------------------------------------
class _DWSepConvBlock(nn.Module):
    def __init__(self, d_model: int, dilation: int):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.dw = nn.Conv1d(d_model, d_model, kernel_size=5, padding=2 * dilation, dilation=dilation, groups=d_model)
        self.pw = nn.Linear(d_model, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x).transpose(1, 2)
        h = F.gelu(self.dw(h), approximate="none").transpose(1, 2)
        return x + self.pw(h)


class PRISMNanoMicroMoE(nn.Module):
    """54-Expert Top-2 Micro-MoE (PRISM-Open-0.7.1-97K-A9.9K)."""

    def __init__(
        self,
        input_dim: int = 84,
        sequence_length: int = 80,
        d_model: int = 20,
        stem_r: int = 12,
        layers: int = 3,
        heads: int = 2,
        r_bot: int = 12,
        num_experts: int = 54,
        top_k: int = 2,
        exp_ff: int = 34,
        head_ff: int = 6,
    ):
        super().__init__()
        self.d_model = d_model
        self.heads = heads
        self.top_k = top_k
        self.stem_down = nn.Linear(input_dim, stem_r)
        self.stem_up = nn.Linear(stem_r, d_model)
        self.stem_norm = nn.LayerNorm(d_model)
        self.conv_blocks = nn.ModuleList([_DWSepConvBlock(d_model, dilation=1 << b) for b in range(layers)])
        self.attn_norm1 = nn.LayerNorm(d_model)
        self.in_proj = nn.Linear(d_model, d_model * 3)
        self.rel_pos_bias = nn.Parameter(torch.zeros(heads, sequence_length * 2 - 1))
        self.out_proj = nn.Linear(d_model, d_model)
        self.attn_norm2 = nn.LayerNorm(d_model)

        pos = torch.arange(sequence_length, dtype=torch.long)
        rel_idx = pos.unsqueeze(0) - pos.unsqueeze(1) + (sequence_length - 1)
        self.register_buffer("rel_index", rel_idx, persistent=False)

        self.router_norm = nn.LayerNorm(d_model * 2)
        self.router_down = nn.Linear(d_model * 2, r_bot)
        self.router_up = nn.Linear(r_bot, num_experts)

        self.seq_exp_w1 = nn.Parameter(torch.empty(num_experts, exp_ff, d_model))
        self.seq_exp_b1 = nn.Parameter(torch.zeros(num_experts, exp_ff))
        self.seq_exp_w2 = nn.Parameter(torch.empty(num_experts, d_model, exp_ff))
        self.seq_exp_b2 = nn.Parameter(torch.zeros(num_experts, d_model))

        self.head_exp_w1 = nn.Parameter(torch.empty(num_experts, head_ff, d_model * 2))
        self.head_exp_b1 = nn.Parameter(torch.zeros(num_experts, head_ff))
        self.head_exp_w2 = nn.Parameter(torch.empty(num_experts, 1, head_ff))
        self.head_exp_b2 = nn.Parameter(torch.zeros(num_experts, 1))

        self.pool_norm = nn.LayerNorm(d_model)
        self.pool_gate = nn.Linear(d_model, 1)
        self.final_norm = nn.LayerNorm(d_model * 2)
        self.shared_head = nn.Linear(d_model * 2, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, _ = x.shape
        head_dim = self.d_model // self.heads
        x = self.stem_norm(self.stem_up(F.gelu(self.stem_down(x), approximate="none")))
        for blk in self.conv_blocks:
            x = blk(x)

        h = self.attn_norm1(x)
        q, k, v = self.in_proj(h).chunk(3, dim=-1)
        q = q.view(b, t, self.heads, head_dim).transpose(1, 2)
        k = k.view(b, t, self.heads, head_dim).transpose(1, 2)
        v = v.view(b, t, self.heads, head_dim).transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(head_dim)
        bias = self.rel_pos_bias[:, self.rel_index[:t, :t]].unsqueeze(0)
        ctx = torch.matmul(torch.softmax(scores + bias, dim=-1), v)
        ctx = ctx.transpose(1, 2).contiguous().view(b, t, self.d_model)
        x = x + self.out_proj(ctx)

        h2 = self.attn_norm2(x)
        summary = torch.cat([h2.mean(dim=1), h2.amax(dim=1)], dim=-1)
        r_logits = self.router_up(F.gelu(self.router_down(self.router_norm(summary)), approximate="none"))
        probs = torch.softmax(r_logits, dim=-1)
        topk_vals, topk_idx = torch.topk(probs, self.top_k, dim=-1, largest=True, sorted=True)
        topk_w = topk_vals / topk_vals.sum(dim=-1, keepdim=True).clamp_min(1e-12)

        sw1 = self.seq_exp_w1[topk_idx]
        sb1 = self.seq_exp_b1[topk_idx]
        sw2 = self.seq_exp_w2[topk_idx]
        sb2 = self.seq_exp_b2[topk_idx]
        e_mid = F.gelu(torch.einsum("btd,bkfd->bktf", h2, sw1) + sb1.unsqueeze(2), approximate="none")
        e_out = torch.einsum("bktf,bkdf->bktd", e_mid, sw2) + sb2.unsqueeze(2)
        seq_x = x + torch.einsum("bk,bktd->btd", topk_w, e_out)

        hp = self.pool_norm(seq_x)
        gate_w = torch.softmax(self.pool_gate(hp), dim=1)
        pooled = self.final_norm(torch.cat([(hp * gate_w).sum(dim=1), hp.amax(dim=1)], dim=-1))

        hw1 = self.head_exp_w1[topk_idx]
        hb1 = self.head_exp_b1[topk_idx]
        hw2 = self.head_exp_w2[topk_idx]
        hb2 = self.head_exp_b2[topk_idx]
        h_mid = F.gelu(torch.einsum("bp,bkhp->bkh", pooled, hw1) + hb1, approximate="none")
        h_out = torch.einsum("bkh,bkoh->bko", h_mid, hw2) + hb2
        moe_logit = (topk_w.unsqueeze(-1) * h_out).sum(dim=1)
        return self.shared_head(pooled) + moe_logit


# ---------------------------------------------------------------------------
# 4. Spectra-Open-3.2.1-15.7M-A4.2M (DualCore mHC-4 Looped MoE + Swarm-320t)
# ---------------------------------------------------------------------------
def _build_rope_cache(seq_len: int, head_dim: int, theta: float = 256.0) -> Tuple[torch.Tensor, torch.Tensor]:
    half = head_dim // 2
    inv_freq = 1.0 / (theta ** (torch.arange(0, half, dtype=torch.float32) / half))
    pos = torch.arange(seq_len, dtype=torch.float32)
    angles = torch.outer(pos, inv_freq)
    return torch.cos(angles), torch.sin(angles)


def _apply_rope_fp32(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    orig_dtype = x.dtype
    xf = x.float()
    t = xf.shape[2]
    c = cos[:t].unsqueeze(0).unsqueeze(0)
    s = sin[:t].unsqueeze(0).unsqueeze(0)
    x_even = xf[..., 0::2]
    x_odd = xf[..., 1::2]
    out_even = x_even * c - x_odd * s
    out_odd = x_even * s + x_odd * c
    return torch.stack((out_even, out_odd), dim=-1).flatten(-2).to(orig_dtype)


def _sinkhorn_knopp(logits: torch.Tensor, n_iters: int = 8) -> torch.Tensor:
    log_m = logits.float()
    for _ in range(n_iters):
        log_m = log_m - torch.logsumexp(log_m, dim=-1, keepdim=True)
        log_m = log_m - torch.logsumexp(log_m, dim=-2, keepdim=True)
    return torch.exp(log_m).to(logits.dtype)


class _SwiGLUBias(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int):
        super().__init__()
        self.gate_proj = nn.Linear(in_dim, hidden_dim, bias=True)
        self.up_proj = nn.Linear(in_dim, hidden_dim, bias=True)
        self.down_proj = nn.Linear(hidden_dim, out_dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class _DenseResConvSiLU(nn.Module):
    def __init__(self, channels: int, dilation: int):
        super().__init__()
        self.norm = nn.LayerNorm(channels)
        self.conv1 = nn.Conv1d(channels, channels, kernel_size=3, padding=dilation, dilation=dilation, bias=True)
        self.pw2 = nn.Linear(channels, channels, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x).transpose(1, 2)
        h = F.silu(self.conv1(h)).transpose(1, 2)
        return x + self.pw2(h)


class _SplitHeadRoPERelBiasAttn(nn.Module):
    def __init__(
        self,
        d_model: int,
        heads: int,
        sequence_length: int,
        ple_dim: int,
        has_val_residual: bool,
        has_ffn: bool,
        ffn_hidden: int,
    ):
        super().__init__()
        self.d_model = d_model
        self.heads = heads
        self.rope_heads = heads // 2
        self.rel_heads = heads - self.rope_heads
        self.head_dim = d_model // heads
        self.has_val_residual = has_val_residual
        self.has_ffn = has_ffn

        self.ple_proj = nn.Linear(ple_dim, d_model, bias=True)
        self.ple_gate = nn.Parameter(torch.zeros(d_model))
        self.norm1 = nn.LayerNorm(d_model)
        self.qkvg_proj = nn.Linear(d_model, d_model * 4, bias=True)
        self.q_norm = nn.LayerNorm(self.head_dim)
        self.k_norm = nn.LayerNorm(self.head_dim)
        self.rel_pos_bias = nn.Parameter(torch.zeros(self.rel_heads, sequence_length * 2 - 1))

        pos = torch.arange(sequence_length, dtype=torch.long)
        rel_idx = pos.unsqueeze(0) - pos.unsqueeze(1) + (sequence_length - 1)
        self.register_buffer("rel_index", rel_idx, persistent=False)

        self.out_proj = nn.Linear(d_model, d_model, bias=True)
        if has_val_residual:
            self.v_res_logit = nn.Parameter(torch.full((1, heads, 1, 1), -1.10))
        else:
            self.register_parameter("v_res_logit", None)

        if has_ffn:
            self.norm2 = nn.LayerNorm(d_model)
            self.ffn = _SwiGLUBias(d_model, ffn_hidden, d_model)
        else:
            self.norm2 = None
            self.ffn = None

    def forward(
        self,
        x: torch.Tensor,
        ple_cond: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        v_first: torch.Tensor | None = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        b, t, d = x.shape
        x = x + self.ple_proj(ple_cond) * torch.tanh(self.ple_gate).to(x.dtype)
        h = self.norm1(x)
        q, k, v, gate = self.qkvg_proj(h).chunk(4, dim=-1)
        q = q.view(b, t, self.heads, self.head_dim).transpose(1, 2)
        k = k.view(b, t, self.heads, self.head_dim).transpose(1, 2)
        v = v.view(b, t, self.heads, self.head_dim).transpose(1, 2)

        if v_first is None:
            v_first_out = v
        else:
            v_first_out = v_first
            if self.has_val_residual and self.v_res_logit is not None:
                alpha = torch.sigmoid(self.v_res_logit).to(v.dtype)
                v = (1.0 - alpha) * v + alpha * v_first

        qn = self.q_norm(q)
        kn = self.k_norm(k)
        hr = self.rope_heads
        q_rope = _apply_rope_fp32(qn[:, :hr], cos, sin)
        k_rope = _apply_rope_fp32(kn[:, :hr], cos, sin)
        ctx_rope = F.scaled_dot_product_attention(q_rope, k_rope, v[:, :hr])

        bias = self.rel_pos_bias[:, self.rel_index[:t, :t]].unsqueeze(0)
        scores_rel = torch.matmul(qn[:, hr:], kn[:, hr:].transpose(-2, -1)) / math.sqrt(self.head_dim) + bias
        ctx_rel = torch.matmul(torch.softmax(scores_rel, dim=-1), v[:, hr:])

        context = torch.cat([ctx_rope, ctx_rel], dim=1).transpose(1, 2).contiguous().view(b, t, d)
        x = x + self.out_proj(context * torch.sigmoid(gate))
        if self.has_ffn and self.ffn is not None and self.norm2 is not None:
            x = x + self.ffn(self.norm2(x))
        return x, v_first_out


class _MHCStreamMixer(nn.Module):
    def __init__(self, n_streams: int):
        super().__init__()
        self.h_res_logits = nn.Parameter(torch.zeros(n_streams, n_streams))
        self.h_pre_logits = nn.Parameter(torch.zeros(n_streams))
        self.h_post_logits = nn.Parameter(torch.zeros(n_streams))

    def read(self, streams: torch.Tensor) -> torch.Tensor:
        w_pre = torch.softmax(self.h_pre_logits.float(), dim=0).to(streams.dtype)
        return torch.einsum("n,btnd->btd", w_pre, streams)

    def mix_and_write(self, streams: torch.Tensor, branch_out: torch.Tensor) -> torch.Tensor:
        h_res = _sinkhorn_knopp(self.h_res_logits, n_iters=8).to(streams.dtype)
        mixed = torch.einsum("nm,btmd->btnd", h_res, streams)
        w_post = (2.0 * torch.sigmoid(self.h_post_logits.float())).to(streams.dtype)
        return mixed + torch.einsum("n,btd->btnd", w_post, branch_out)


class _PhysicsStemV2(nn.Module):
    """22-dim kinematic/combat physics synthesizer + 1D rFFT spectral branch (Core 0)."""

    def __init__(self, ple_dim: int):
        super().__init__()
        idx = {n: i for i, n in enumerate(FEATURE_NAMES_98)}
        self.i_yaw_err = idx["yaw_error_to_target"]
        self.i_yaw_d = idx["yaw_delta"]
        self.i_pitch_d = idx["pitch_delta"]
        self.i_hspd = idx["horizontal_speed"]
        self.i_vspd = idx["vertical_speed"]
        self.i_tstrafe = idx["target_strafe_speed"]
        self.i_ong = idx["on_ground"]
        self.i_acchit = idx["accepted_hit"]
        self.i_hdist = idx["hit_distance"]
        self.i_hurt_age = idx["last_hurt_age_ticks"]
        self.i_bow = idx["held_bow"]
        self.i_rod = idx["held_rod"]
        self.i_proj = idx["held_projectile"]
        self.i_ekb_h = idx["expected_kb_h"]
        self.i_ekb_k = idx["expected_kb_known"]
        self.i_kb_h = idx["kb_ratio_h"]
        self.i_aabb_bt4 = idx["eye_aabb_hit_bt4"]
        self.i_ray_miss = idx["hit_ray_bt4_miss"]
        self.i_hit_yaw = idx["hit_yaw_err_abs"]
        self.extra_dim = 22
        self.spec_proj = nn.Sequential(nn.Linear(4 * 41, ple_dim), nn.LayerNorm(ple_dim), nn.SiLU())

    @staticmethod
    def _diff1(x: torch.Tensor) -> torch.Tensor:
        return F.pad(x[:, 1:] - x[:, :-1], (0, 0, 1, 0))

    @staticmethod
    def _local_std5(x: torch.Tensor) -> torch.Tensor:
        xt = x.transpose(1, 2)
        m1 = F.avg_pool1d(xt, kernel_size=5, stride=1, padding=2)
        m2 = F.avg_pool1d(xt * xt, kernel_size=5, stride=1, padding=2)
        return (m2 - m1 * m1).clamp_min(1e-6).sqrt().transpose(1, 2)

    def forward(self, x_raw: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        xf = x_raw.float()
        yaw_err = xf[:, :, self.i_yaw_err : self.i_yaw_err + 1]
        yaw_d = xf[:, :, self.i_yaw_d : self.i_yaw_d + 1]
        pitch_d = xf[:, :, self.i_pitch_d : self.i_pitch_d + 1]
        hspd = xf[:, :, self.i_hspd : self.i_hspd + 1]
        vspd = xf[:, :, self.i_vspd : self.i_vspd + 1]
        tstrafe = xf[:, :, self.i_tstrafe : self.i_tstrafe + 1]
        ong = xf[:, :, self.i_ong : self.i_ong + 1]
        acchit = xf[:, :, self.i_acchit : self.i_acchit + 1]
        hdist = xf[:, :, self.i_hdist : self.i_hdist + 1]
        hurt_age = xf[:, :, self.i_hurt_age : self.i_hurt_age + 1]
        is_ranged = (
            xf[:, :, self.i_bow : self.i_bow + 1]
            + xf[:, :, self.i_rod : self.i_rod + 1]
            + xf[:, :, self.i_proj : self.i_proj + 1]
        ).clamp(0.0, 1.0)
        ekb_h = xf[:, :, self.i_ekb_h : self.i_ekb_h + 1]
        ekb_k = xf[:, :, self.i_ekb_k : self.i_ekb_k + 1]
        kb_h = xf[:, :, self.i_kb_h : self.i_kb_h + 1]
        aabb_bt4 = xf[:, :, self.i_aabb_bt4 : self.i_aabb_bt4 + 1]
        ray_miss = xf[:, :, self.i_ray_miss : self.i_ray_miss + 1]
        hit_yaw = xf[:, :, self.i_hit_yaw : self.i_hit_yaw + 1]

        melee_hit = (1.0 - is_ranged) * acchit
        ranged_hit = is_ranged * acchit
        melee_ray = melee_hit * ray_miss.clamp(0.0, 3.0)
        melee_yaw = melee_hit * (hit_yaw / 45.0).clamp(0.0, 4.0)
        melee_reach_ex = melee_hit * F.relu(hdist - 3.0).clamp(0.0, 4.0)
        melee_aabb_ex = melee_hit * F.relu(aabb_bt4 - 3.0).clamp(0.0, 4.0)

        wallpin_ind = ekb_k * torch.sigmoid((0.06 - hspd) * 40.0) * torch.sigmoid((0.18 - kb_h) * 20.0)
        sprint_0kb_ind = ekb_k * torch.sigmoid((hspd - 0.20) * 25.0) * torch.sigmoid((0.28 - kb_h) * 20.0)
        kb_deficit = ekb_k * F.relu(ekb_h - hspd).clamp(0.0, 2.0)
        unhurt_air_spd = (1.0 - ong) * (hurt_age > 12.0).float() * hspd.clamp(0.0, 3.0)

        d1_ye = (self._diff1(yaw_err) / 20.0).clamp(-5.0, 5.0)
        d2_ye = self._diff1(d1_ye).clamp(-5.0, 5.0)
        d1_yd = (self._diff1(yaw_d) / 20.0).clamp(-5.0, 5.0)
        d2_yd = self._diff1(d1_yd).clamp(-5.0, 5.0)
        d1_pd = (self._diff1(pitch_d) / 15.0).clamp(-5.0, 5.0)
        d1_hs = (self._diff1(hspd) * 5.0).clamp(-5.0, 5.0)
        d1_vs = (self._diff1(vspd) * 5.0).clamp(-5.0, 5.0)
        aim_lock = torch.exp(-yaw_err.abs() / 5.0) * (tstrafe.abs() + 0.05).clamp(0.0, 1.5)
        std_blk = self._local_std5(torch.cat([yaw_err / 20.0, yaw_d / 20.0, hspd * 3.0, vspd * 3.0], dim=-1)).clamp(0.0, 5.0)

        extra = torch.cat([
            melee_hit, ranged_hit, melee_ray, melee_yaw, melee_reach_ex, melee_aabb_ex,
            wallpin_ind, sprint_0kb_ind, kb_deficit, unhurt_air_spd,
            d1_ye, d2_ye, d1_yd, d2_yd, d1_pd, d1_hs, d1_vs, aim_lock, std_blk,
        ], dim=-1)

        sig4 = torch.cat([yaw_d / 20.0, yaw_err / 20.0, hspd * 3.0, vspd * 3.0], dim=-1)
        sig4 = sig4 - sig4.mean(dim=1, keepdim=True)
        fft_mag = torch.log1p(torch.fft.rfft(sig4, dim=1).abs())
        spec_cond = self.spec_proj(fft_mag.reshape(xf.shape[0], -1).to(x_raw.dtype)).unsqueeze(1)
        return extra.to(x_raw.dtype), spec_cond


class _PhysicsStemV3(nn.Module):
    """26-dim forensic physics synthesizer + 1D rFFT spectral branch (Core 1)."""

    def __init__(self, ple_dim: int):
        super().__init__()
        idx = {n: i for i, n in enumerate(FEATURE_NAMES_98)}
        self.i_yaw_err = idx["yaw_error_to_target"]
        self.i_yaw_d = idx["yaw_delta"]
        self.i_pitch_d = idx["pitch_delta"]
        self.i_hspd = idx["horizontal_speed"]
        self.i_vspd = idx["vertical_speed"]
        self.i_sfwd = idx["self_forward_speed"]
        self.i_tstrafe = idx["target_strafe_speed"]
        self.i_ong = idx["on_ground"]
        self.i_acchit = idx["accepted_hit"]
        self.i_hdist = idx["hit_distance"]
        self.i_hurt_age = idx["last_hurt_age_ticks"]
        self.i_bow = idx["held_bow"]
        self.i_rod = idx["held_rod"]
        self.i_proj = idx["held_projectile"]
        self.i_ekb_h = idx["expected_kb_h"]
        self.i_ekb_k = idx["expected_kb_known"]
        self.i_kb_h = idx["kb_ratio_h"]
        self.i_kb_align = idx["kb_motion_align"]
        self.i_aabb_bt4 = idx["eye_aabb_hit_bt4"]
        self.i_ray_miss = idx["hit_ray_bt4_miss"]
        self.i_hit_yaw = idx["hit_yaw_err_abs"]
        self.extra_dim = 26
        self.spec_proj = nn.Sequential(nn.Linear(4 * 41, ple_dim), nn.LayerNorm(ple_dim), nn.SiLU())

    @staticmethod
    def _diff1(x: torch.Tensor) -> torch.Tensor:
        return F.pad(x[:, 1:] - x[:, :-1], (0, 0, 1, 0))

    @staticmethod
    def _local_std5(x: torch.Tensor) -> torch.Tensor:
        xt = x.transpose(1, 2)
        m1 = F.avg_pool1d(xt, kernel_size=5, stride=1, padding=2)
        m2 = F.avg_pool1d(xt * xt, kernel_size=5, stride=1, padding=2)
        return (m2 - m1 * m1).clamp_min(1e-6).sqrt().transpose(1, 2)

    def forward(self, x_raw: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        xf = x_raw.float()
        yaw_err = xf[:, :, self.i_yaw_err : self.i_yaw_err + 1]
        yaw_d = xf[:, :, self.i_yaw_d : self.i_yaw_d + 1]
        pitch_d = xf[:, :, self.i_pitch_d : self.i_pitch_d + 1]
        hspd = xf[:, :, self.i_hspd : self.i_hspd + 1]
        vspd = xf[:, :, self.i_vspd : self.i_vspd + 1]
        sfwd = xf[:, :, self.i_sfwd : self.i_sfwd + 1]
        tstrafe = xf[:, :, self.i_tstrafe : self.i_tstrafe + 1]
        ong = xf[:, :, self.i_ong : self.i_ong + 1]
        acchit = xf[:, :, self.i_acchit : self.i_acchit + 1]
        hdist = xf[:, :, self.i_hdist : self.i_hdist + 1]
        hurt_age = xf[:, :, self.i_hurt_age : self.i_hurt_age + 1]
        is_ranged = (
            xf[:, :, self.i_bow : self.i_bow + 1]
            + xf[:, :, self.i_rod : self.i_rod + 1]
            + xf[:, :, self.i_proj : self.i_proj + 1]
        ).clamp(0.0, 1.0)
        recent_ranged = F.max_pool1d(F.pad(is_ranged.transpose(1, 2), (11, 0)), kernel_size=12, stride=1).transpose(1, 2)
        ekb_k = xf[:, :, self.i_ekb_k : self.i_ekb_k + 1]
        kb_h = xf[:, :, self.i_kb_h : self.i_kb_h + 1]
        kb_align = xf[:, :, self.i_kb_align : self.i_kb_align + 1]
        aabb_bt4 = xf[:, :, self.i_aabb_bt4 : self.i_aabb_bt4 + 1]
        ray_miss = xf[:, :, self.i_ray_miss : self.i_ray_miss + 1]
        hit_yaw = xf[:, :, self.i_hit_yaw : self.i_hit_yaw + 1]

        true_melee = (1.0 - recent_ranged) * acchit
        ranged_or_swap = recent_ranged * acchit
        melee_aabb_ex = true_melee * F.relu(aabb_bt4 - 3.0).clamp(0.0, 4.0)
        melee_lag_gap = true_melee * (hdist - aabb_bt4).clamp(-1.0, 2.5)
        melee_ray_ex = true_melee * F.relu(ray_miss - 0.12).clamp(0.0, 3.0)
        melee_yaw_norm = true_melee * (hit_yaw / 45.0).clamp(0.0, 4.0)
        touch_tap_ind = true_melee * torch.sigmoid((hit_yaw - 22.0) * 0.25) * torch.sigmoid((2.85 - aabb_bt4) * 4.0)
        kbm_hitbox_ind = true_melee * F.relu(ray_miss - 0.14).clamp(0.0, 2.0) * torch.sigmoid((24.0 - hit_yaw) * 0.25)

        wallpin_ind = ekb_k * torch.sigmoid((0.05 - hspd) * 45.0) * torch.sigmoid((0.15 - kb_h) * 20.0) * (ong > 0.5).float()
        true_anti_kb = (
            ekb_k
            * torch.sigmoid((0.28 - kb_h) * 20.0)
            * torch.sigmoid((0.20 - kb_align) * 8.0)
            * torch.sigmoid((hspd - 0.14) * 20.0)
        )
        true_anti_kb_5 = F.avg_pool1d(true_anti_kb.transpose(1, 2), kernel_size=5, stride=1, padding=2).transpose(1, 2)
        kb_aligned_legit = ekb_k * torch.sigmoid((kb_align - 0.25) * 8.0)
        kb_forward_resist = ekb_k * torch.sigmoid((sfwd - 0.10) * 20.0) * torch.sigmoid((0.25 - kb_h) * 18.0)
        unhurt_air_spd = (1.0 - ong) * (hurt_age > 12.0).float() * hspd.clamp(0.0, 3.0)

        d1_ye = (self._diff1(yaw_err) / 20.0).clamp(-5.0, 5.0)
        d2_ye = self._diff1(d1_ye).clamp(-5.0, 5.0)
        d1_yd = (self._diff1(yaw_d) / 20.0).clamp(-5.0, 5.0)
        d2_yd = self._diff1(d1_yd).clamp(-5.0, 5.0)
        d1_pd = (self._diff1(pitch_d) / 15.0).clamp(-5.0, 5.0)
        d1_hs = (self._diff1(hspd) * 5.0).clamp(-5.0, 5.0)
        d1_vs = (self._diff1(vspd) * 5.0).clamp(-5.0, 5.0)
        aim_lock = torch.exp(-yaw_err.abs() / 5.0) * (tstrafe.abs() + 0.05).clamp(0.0, 1.5)
        std_blk = self._local_std5(torch.cat([yaw_err / 20.0, yaw_d / 20.0, hspd * 3.0, vspd * 3.0], dim=-1)).clamp(0.0, 5.0)

        extra = torch.cat([
            true_melee, ranged_or_swap, melee_aabb_ex, melee_lag_gap,
            melee_ray_ex, melee_yaw_norm, touch_tap_ind, kbm_hitbox_ind,
            wallpin_ind, true_anti_kb, true_anti_kb_5, kb_aligned_legit, kb_forward_resist, unhurt_air_spd,
            d1_ye, d2_ye, d1_yd, d2_yd, d1_pd, d1_hs, d1_vs, aim_lock, std_blk,
        ], dim=-1)

        sig4 = torch.cat([yaw_d / 20.0, yaw_err / 20.0, hspd * 3.0, vspd * 3.0], dim=-1)
        sig4 = sig4 - sig4.mean(dim=1, keepdim=True)
        fft_mag = torch.log1p(torch.fft.rfft(sig4, dim=1).abs())
        spec_cond = self.spec_proj(fft_mag.reshape(xf.shape[0], -1).to(x_raw.dtype)).unsqueeze(1)
        return extra.to(x_raw.dtype), spec_cond


class _LegitWorldModel(nn.Module):
    """Causal 1D-Conv next-tick kinematic surprise sensor trained on clean play (Core 1)."""

    KIN_NAMES = (
        "horizontal_speed", "vertical_speed", "yaw_delta", "pitch_delta",
        "kb_ratio_h", "kb_ratio_v", "speed_accel_h", "speed_accel_v",
    )

    def __init__(self, in_dim: int = 98, hidden: int = 64):
        super().__init__()
        idx = {n: i for i, n in enumerate(FEATURE_NAMES_98)}
        self.register_buffer("kin_idx", torch.tensor([idx[n] for n in self.KIN_NAMES], dtype=torch.long))
        self.in_proj = nn.Linear(in_dim, hidden)
        self.dw1 = nn.Conv1d(hidden, hidden, kernel_size=5, padding=0, groups=hidden)
        self.norm1 = nn.LayerNorm(hidden)
        self.pw1 = nn.Sequential(nn.Linear(hidden, hidden * 2), nn.SiLU(), nn.Linear(hidden * 2, hidden))
        self.dw2 = nn.Conv1d(hidden, hidden, kernel_size=5, padding=0, groups=hidden)
        self.norm2 = nn.LayerNorm(hidden)
        self.head = nn.Linear(hidden, len(self.KIN_NAMES))
        self.out_dim = len(self.KIN_NAMES) + 1

    def compute_surprise(self, xn: torch.Tensor) -> torch.Tensor:
        xf = xn.float()
        h = self.in_proj(xf)
        h = h + self.dw1(F.pad(h.transpose(1, 2), (4, 0))).transpose(1, 2)
        h = h + self.pw1(self.norm1(h))
        h = self.norm2(h + self.dw2(F.pad(h.transpose(1, 2), (4, 0))).transpose(1, 2))
        pred_next = self.head(h[:, :-1, :])
        actual_next = xf[:, 1:, :].index_select(-1, self.kin_idx)
        err = (actual_next - pred_next).abs().clamp(0.0, 12.0)
        err_log = torch.log1p(err)
        l2 = torch.log1p(torch.sqrt((err * err).mean(dim=-1, keepdim=True) + 1e-6))
        return F.pad(torch.cat([err_log, l2], dim=-1), (0, 0, 1, 0)).to(xn.dtype)


class _SpectraLoopCore(nn.Module):
    """Shared mHC-4 Looped Conformer-MoE backbone for Spectra-3.2.1 Core 0 (PhysFFT) & Core 1 (WorldPhys)."""

    def __init__(
        self,
        input_dim: int,
        sequence_length: int,
        d_model: int,
        heads: int,
        conv_layers: int,
        attn_layers: int,
        loop_steps: int,
        n_streams: int,
        ple_dim: int,
        attn_ffn_hidden: int,
        shared_ffn_hidden: int,
        seq_expert_hidden: int,
        head_expert_hidden: int,
        num_experts: int,
        top_k: int,
        with_world_model: bool = False,
        num_aux: int = 6,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.d_model = d_model
        self.loop_steps = loop_steps
        self.n_streams = n_streams
        self.num_experts = num_experts
        self.top_k = top_k
        self.with_world_model = with_world_model

        self.register_buffer("in_mean", torch.zeros(1, 1, input_dim, dtype=torch.float32))
        self.register_buffer("in_inv_std", torch.ones(1, 1, input_dim, dtype=torch.float32))

        if with_world_model:
            self.world_model = _LegitWorldModel(in_dim=input_dim, hidden=64)
            self.phys_stem: nn.Module = _PhysicsStemV3(ple_dim=ple_dim)
            rich_in = input_dim + self.phys_stem.extra_dim + self.world_model.out_dim
            self.wm_gate = nn.Parameter(torch.ones(1, 1, self.world_model.out_dim) * 0.5)
        else:
            self.world_model = None
            self.phys_stem = _PhysicsStemV2(ple_dim=ple_dim)
            rich_in = input_dim + self.phys_stem.extra_dim
            self.wm_gate = None

        self.stem_proj = nn.Linear(rich_in, d_model, bias=True)
        self.stem_norm = nn.LayerNorm(d_model)
        self.ple_stem = nn.Sequential(nn.Linear(rich_in, ple_dim, bias=True), nn.LayerNorm(ple_dim), nn.SiLU())
        self.spec_gate = nn.Parameter(torch.zeros(1, 1, ple_dim))

        self.conv_blocks = nn.ModuleList([_DenseResConvSiLU(d_model, dilation=1 << b) for b in range(conv_layers)])
        self.stream_init_proj = nn.Linear(d_model, n_streams * d_model, bias=True)

        cos, sin = _build_rope_cache(sequence_length, d_model // heads, theta=256.0)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        self.step_embeddings = nn.Parameter(torch.zeros(loop_steps, 1, 1, d_model))
        self.anchor_gates = nn.Parameter(torch.full((loop_steps, 1, 1, d_model), -1.0))
        self.attn_blocks = nn.ModuleList([
            _SplitHeadRoPERelBiasAttn(
                d_model=d_model,
                heads=heads,
                sequence_length=sequence_length,
                ple_dim=ple_dim,
                has_val_residual=(i > 0),
                has_ffn=(i < attn_layers - 1),
                ffn_hidden=attn_ffn_hidden,
            )
            for i in range(attn_layers)
        ])
        self.attn_mhc = nn.ModuleList([_MHCStreamMixer(n_streams) for _ in range(loop_steps)])
        self.moe_mhc = nn.ModuleList([_MHCStreamMixer(n_streams) for _ in range(loop_steps)])

        self.moe_in_norm = nn.LayerNorm(d_model)
        self.shared_ffn = _SwiGLUBias(d_model, shared_ffn_hidden, d_model)
        self.moe_router_norm = nn.LayerNorm(d_model * 2)
        self.moe_router = nn.Linear(d_model * 2, num_experts)
        self.moe_experts = nn.ModuleList([_SwiGLUBias(d_model, seq_expert_hidden, d_model) for _ in range(num_experts)])

        self.stream_out_logits = nn.Parameter(torch.zeros(n_streams))
        self.pool_norm = nn.LayerNorm(d_model)
        self.pool_gate = nn.Linear(d_model, 1)
        self.pool_gate_burst = nn.Linear(d_model, 1)
        self.pool_fuse = nn.Linear(d_model * 3, d_model * 2)
        self.final_norm = nn.LayerNorm(d_model * 2)
        self.step_delta_scale = nn.Parameter(torch.full((max(1, loop_steps - 1),), 0.75))

        self.shared_head = nn.Linear(d_model * 2, 1)
        self.head_router = nn.Linear(d_model * 2, num_experts)
        self.head_experts = nn.ModuleList([_SwiGLUBias(d_model * 2, head_expert_hidden, 1) for _ in range(num_experts)])

        if with_world_model:
            self.aux_head = nn.Linear(d_model * 2, num_aux)
            self.aux_to_green = nn.Sequential(nn.Linear(num_aux, 16), nn.SiLU(), nn.Linear(16, 1))
            self.aux_res_scale = nn.Parameter(torch.zeros(1))
            self.tick_anomaly_head = nn.Sequential(
                nn.LayerNorm(d_model),
                nn.Linear(d_model, d_model // 2),
                nn.SiLU(),
                nn.Linear(d_model // 2, 1),
            )
            self.peak_res_scale = nn.Parameter(torch.zeros(1))

    def _route_topk(self, logits: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        probs = torch.softmax(logits.float(), dim=-1)
        vals, idx = torch.topk(probs, self.top_k, dim=-1, largest=True, sorted=True)
        return idx, vals / vals.sum(dim=-1, keepdim=True).clamp_min(1e-12)

    def _apply_seq_moe(self, h: torch.Tensor) -> torch.Tensor:
        h2 = self.moe_in_norm(h)
        shared_out = self.shared_ffn(h2)
        summary = torch.cat([h2.mean(dim=1), h2.amax(dim=1)], dim=-1)
        topk_idx, topk_w = self._route_topk(self.moe_router(self.moe_router_norm(summary)))

        b, t, d = h2.shape
        k = self.top_k
        flat_idx = topk_idx.reshape(-1)
        w_gu = torch.stack([torch.cat([e.gate_proj.weight, e.up_proj.weight], dim=0).t() for e in self.moe_experts], dim=0)
        b_gu = torch.stack([torch.cat([e.gate_proj.bias, e.up_proj.bias], dim=0) for e in self.moe_experts], dim=0)
        w_dn = torch.stack([e.down_proj.weight.t() for e in self.moe_experts], dim=0)
        b_dn = torch.stack([e.down_proj.bias for e in self.moe_experts], dim=0)

        x_rep = h2.unsqueeze(1).expand(b, k, t, d).reshape(b * k, t, d)
        gu = torch.bmm(x_rep, w_gu[flat_idx]) + b_gu[flat_idx].unsqueeze(1)
        gp, up = gu.chunk(2, dim=-1)
        dn = torch.bmm(F.silu(gp) * up, w_dn[flat_idx]) + b_dn[flat_idx].unsqueeze(1)
        exp_out = (dn.view(b, k, t, d) * topk_w.to(dn.dtype).unsqueeze(-1).unsqueeze(-1)).sum(dim=1)
        return shared_out + exp_out

    def _pool_and_head(self, streams: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        w_out = torch.softmax(self.stream_out_logits.float(), dim=0).to(streams.dtype)
        h_mix = torch.einsum("n,btnd->btd", w_out, streams)
        hp = self.pool_norm(h_mix)
        w_global = torch.softmax(self.pool_gate(hp).float(), dim=1).to(hp.dtype)
        w_burst = torch.softmax(self.pool_gate_burst(hp).float() * 2.0, dim=1).to(hp.dtype)
        pooled = self.final_norm(self.pool_fuse(torch.cat([(hp * w_global).sum(dim=1), (hp * w_burst).sum(dim=1), hp.amax(dim=1)], dim=-1)))

        base_logits = self.shared_head(pooled)
        head_idx, head_w = self._route_topk(self.head_router(pooled))
        b = pooled.shape[0]
        k = self.top_k
        flat_idx = head_idx.reshape(-1)
        p_rep = pooled.unsqueeze(1).expand(b, k, -1).reshape(b * k, -1)

        w_gu = torch.stack([torch.cat([e.gate_proj.weight, e.up_proj.weight], dim=0).t() for e in self.head_experts], dim=0)
        b_gu = torch.stack([torch.cat([e.gate_proj.bias, e.up_proj.bias], dim=0) for e in self.head_experts], dim=0)
        w_dn = torch.stack([e.down_proj.weight.t() for e in self.head_experts], dim=0)
        b_dn = torch.stack([e.down_proj.bias for e in self.head_experts], dim=0)

        gu = torch.bmm(p_rep.unsqueeze(1), w_gu[flat_idx]).squeeze(1) + b_gu[flat_idx]
        gp, up = gu.chunk(2, dim=-1)
        dn = torch.bmm((F.silu(gp) * up).unsqueeze(1), w_dn[flat_idx]).squeeze(1) + b_dn[flat_idx]
        logits = base_logits + (dn.view(b, k, -1) * head_w.to(dn.dtype).unsqueeze(-1)).sum(dim=1)

        if self.with_world_model:
            aux_prob = torch.sigmoid(self.aux_head(pooled).float()).to(pooled.dtype)
            aux_res = torch.tanh(self.aux_res_scale).to(logits.dtype) * self.aux_to_green(aux_prob)
            tick_scores = self.tick_anomaly_head(h_mix).squeeze(-1)
            top4_mean = torch.topk(tick_scores.float(), k=4, dim=1).values.mean(dim=1, keepdim=True).to(logits.dtype)
            peak_res = torch.tanh(self.peak_res_scale).to(logits.dtype) * top4_mean
            logits = logits + aux_res + peak_res

        return logits, pooled

    def forward_with_pooled(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        xn = ((x.float() - self.in_mean) * self.in_inv_std).clamp(-12.0, 12.0)
        phys_ex, spec_cond = self.phys_stem(x)
        if self.with_world_model and self.world_model is not None and self.wm_gate is not None:
            wm_surp = self.world_model.compute_surprise(xn) * torch.sigmoid(self.wm_gate).to(xn.dtype)
            x_rich = torch.cat([xn.to(phys_ex.dtype), phys_ex, wm_surp.to(phys_ex.dtype)], dim=-1)
        else:
            x_rich = torch.cat([xn.to(phys_ex.dtype), phys_ex], dim=-1)
        ple_cond = self.ple_stem(x_rich) + torch.tanh(self.spec_gate).to(x_rich.dtype) * spec_cond

        h = self.stem_norm(self.stem_proj(x_rich))
        for blk in self.conv_blocks:
            h = blk(h)

        h_anchor = h
        b, t, d = h.shape
        streams = h.unsqueeze(2).expand(b, t, self.n_streams, d) + 0.1 * self.stream_init_proj(h).view(b, t, self.n_streams, d)

        prev_logit: torch.Tensor | None = None
        pooled_final: torch.Tensor | None = None
        for r in range(self.loop_steps):
            h_in = self.attn_mhc[r].read(streams) + self.step_embeddings[r].to(streams.dtype)
            h_in = h_in + torch.sigmoid(self.anchor_gates[r]).to(streams.dtype) * h_anchor
            h_attn = h_in
            v_first = None
            for ablk in self.attn_blocks:
                h_attn, v_first = ablk(h_attn, ple_cond, self.rope_cos, self.rope_sin, v_first)
            streams = self.attn_mhc[r].mix_and_write(streams, h_attn - h_in)

            moe_delta = self._apply_seq_moe(self.moe_mhc[r].read(streams))
            streams = self.moe_mhc[r].mix_and_write(streams, moe_delta)

            raw_r, pooled_r = self._pool_and_head(streams)
            if r == 0 or prev_logit is None:
                cur_logit = raw_r
            else:
                scale = torch.tanh(self.step_delta_scale[r - 1]).to(raw_r.dtype)
                cur_logit = prev_logit + scale * (raw_r - prev_logit)
            prev_logit = cur_logit
            pooled_final = pooled_r

        assert prev_logit is not None and pooled_final is not None
        return prev_logit, pooled_final


class _SwarmQueen(nn.Module):
    """Cross-window Transformer refining DualCore logits over up to K=7 windows (320-tick context)."""

    def __init__(self, embed_dim: int = 614, d_q: int = 160, heads: int = 4, layers: int = 2, max_k: int = 7):
        super().__init__()
        self.embed_dim = embed_dim
        self.max_k = max_k
        self.in_proj = nn.Linear(embed_dim + 3, d_q)
        self.in_norm = nn.LayerNorm(d_q)
        self.pos_emb = nn.Parameter(torch.zeros(1, max_k, d_q))
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_q,
            nhead=heads,
            dim_feedforward=d_q * 2,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=layers, enable_nested_tensor=False)
        self.out_norm = nn.LayerNorm(d_q * 2)
        self.delta_head = nn.Sequential(nn.Linear(d_q * 2, d_q), nn.SiLU(), nn.Dropout(0.0), nn.Linear(d_q, 1))
        self.alpha = nn.Parameter(torch.tensor(0.5))

    def forward(self, embeds: torch.Tensor, base_logits: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        b, k, e = embeds.shape
        mask_f = valid_mask.float().unsqueeze(-1)
        denom = mask_f.sum(dim=1, keepdim=True).clamp_min(1.0)
        mean_emb = (embeds * mask_f).sum(dim=1, keepdim=True) / denom
        dev_norm = (embeds - mean_emb).norm(dim=-1, keepdim=True) / math.sqrt(e)
        feat = torch.cat([embeds, base_logits.clamp(-10.0, 10.0), torch.sigmoid(base_logits), dev_norm], dim=-1)
        h = self.in_norm(self.in_proj(feat)) + self.pos_emb[:, self.max_k - k :, :]
        h = self.encoder(h, src_key_padding_mask=~valid_mask)
        cur_h = h[:, -1, :]
        ctx_h = (h * mask_f).sum(dim=1) / denom.squeeze(1)
        return base_logits[:, -1, :] + self.alpha * self.delta_head(self.out_norm(torch.cat([cur_h, ctx_h], dim=-1)))


class SpectraDualCoreSwarm(nn.Module):
    """Spectra-Open-3.2.1 DualCore (PhysFFT 7.0M + WorldPhys 8.1M) + Swarm-320t Queen (0.57M)."""

    def __init__(self, meta: Dict[str, str]):
        super().__init__()
        input_dim = int(meta.get("input_dim", 98))
        seq_len = int(meta.get("sequence_length", 80))
        self.w0 = float(meta.get("core0_weight", 0.42))
        self.w1 = float(meta.get("core1_weight", 0.58))
        self.gate_idx = int(meta.get("gate_idx", 1))
        self.gate_green_logit = float(meta.get("gate_green_logit", 7.0))
        self.sprt_drift = float(meta.get("sprt_drift", 0.50))
        self.sprt_decay_floor = float(meta.get("sprt_decay_floor", -0.60))
        self.sprt_cap = float(meta.get("sprt_cap", 4.20))
        self.sprt_kick_thr = float(meta.get("sprt_kick_thr", 7.50))

        self.core0 = _SpectraLoopCore(
            input_dim=input_dim,
            sequence_length=seq_len,
            d_model=int(meta["core0_d_model"]),
            heads=int(meta["core0_heads"]),
            conv_layers=int(meta["core0_conv_layers"]),
            attn_layers=int(meta["core0_attn_layers"]),
            loop_steps=int(meta["core0_loop_steps"]),
            n_streams=int(meta["core0_n_streams"]),
            ple_dim=int(meta["core0_ple_dim"]),
            attn_ffn_hidden=int(meta["core0_attn_ffn_hidden"]),
            shared_ffn_hidden=int(meta["core0_shared_ffn_hidden"]),
            seq_expert_hidden=int(meta["core0_seq_expert_hidden"]),
            head_expert_hidden=int(meta["core0_head_expert_hidden"]),
            num_experts=int(meta["core0_num_experts"]),
            top_k=int(meta["core0_top_k"]),
            with_world_model=False,
        )
        self.core1 = _SpectraLoopCore(
            input_dim=input_dim,
            sequence_length=seq_len,
            d_model=int(meta["core1_d_model"]),
            heads=int(meta["core1_heads"]),
            conv_layers=int(meta["core1_conv_layers"]),
            attn_layers=int(meta["core1_attn_layers"]),
            loop_steps=int(meta["core1_loop_steps"]),
            n_streams=int(meta["core1_n_streams"]),
            ple_dim=int(meta["core1_ple_dim"]),
            attn_ffn_hidden=int(meta["core1_attn_ffn_hidden"]),
            shared_ffn_hidden=int(meta["core1_shared_ffn_hidden"]),
            seq_expert_hidden=int(meta["core1_seq_expert_hidden"]),
            head_expert_hidden=int(meta["core1_head_expert_hidden"]),
            num_experts=int(meta["core1_num_experts"]),
            top_k=int(meta["core1_top_k"]),
            with_world_model=True,
            num_aux=int(meta.get("core1_num_aux", 6)),
        )
        has_swarm = int(meta.get("swarm_max_k", 0)) > 0 and meta.get("architecture", "") != "spectra-dualcore"
        if has_swarm:
            self.swarm: _SwarmQueen | None = _SwarmQueen(
                embed_dim=int(meta["swarm_embed_dim"]),
                d_q=int(meta["swarm_d_q"]),
                heads=int(meta["swarm_heads"]),
                layers=int(meta["swarm_layers"]),
                max_k=int(meta["swarm_max_k"]),
            )
        else:
            self.swarm = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Single-window DualCore fused green_logit for input [B, 80, 98]."""
        l0, _ = self.core0.forward_with_pooled(x)
        l1, _ = self.core1.forward_with_pooled(x)
        return self.w0 * l0 + self.w1 * l1

    @torch.no_grad()
    def score_sequence(self, x_seq: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Run full DualCore + Swarm-320t cross-window refinement on a match sequence [N, 80, 98].

        Returns:
            swarm_logits: [N] refined green_logit per window
            gate_logits:  [N] fast-gate core green_logit per window (for SPRT gating)
        """
        l0, e0 = self.core0.forward_with_pooled(x_seq)
        l1, e1 = self.core1.forward_with_pooled(x_seq)
        w_mean = self.w0 * l0 + self.w1 * l1
        gate_logits = (l1 if self.gate_idx == 1 else l0)[:, 0]
        if self.swarm is None:
            return w_mean[:, 0], gate_logits

        l_stack = torch.cat([l0, l1], dim=1)
        l_min = l_stack.min(dim=1, keepdim=True).values
        l_max = l_stack.max(dim=1, keepdim=True).values
        l_std = l_stack.std(dim=1, unbiased=False, keepdim=True)
        e_full = torch.cat([e0, e1, l_stack, w_mean, l_min, l_max, l_std], dim=1)

        n, ed = e_full.shape
        k_max = self.swarm.max_k
        dev = x_seq.device
        eb = torch.zeros((n, k_max, ed), dtype=e_full.dtype, device=dev)
        lb = torch.zeros((n, k_max, 1), dtype=w_mean.dtype, device=dev)
        mb = torch.zeros((n, k_max), dtype=torch.bool, device=dev)
        for t in range(n):
            st = max(0, t + 1 - k_max)
            ln = t + 1 - st
            eb[t, k_max - ln :] = e_full[st : t + 1]
            lb[t, k_max - ln :] = w_mean[st : t + 1]
            mb[t, k_max - ln :] = True

        q_logits = self.swarm(eb, lb, mb)[:, 0]
        return q_logits, gate_logits


class PRISM26SplitHeadMoE(nn.Module):
    """PRISM-Open-2.6-Plus1 (98-dim Split-Head RoPE+RelBias Attention + 22-Expert SwiGLU MoE, single-pass no-loop)."""

    def __init__(self, meta: Dict[str, str]):
        super().__init__()
        input_dim = int(meta.get("input_dim", 98))
        seq_len = int(meta.get("sequence_length", 80))
        d_model = int(meta["d_model"])
        heads = int(meta["heads"])
        conv_layers = int(meta["conv_layers"])
        attn_layers = int(meta["attn_layers"])
        ple_dim = int(meta["ple_dim"])
        attn_ffn_hidden = int(meta["attn_ffn_hidden"])
        shared_ffn_hidden = int(meta["shared_ffn_hidden"])
        seq_expert_hidden = int(meta["seq_expert_hidden"])
        head_expert_hidden = int(meta["head_expert_hidden"])
        num_experts = int(meta["num_experts"])
        self.top_k = int(meta["top_k"])

        self.register_buffer("in_mean", torch.zeros(1, 1, input_dim, dtype=torch.float32))
        self.register_buffer("in_inv_std", torch.ones(1, 1, input_dim, dtype=torch.float32))

        self.stem_proj = nn.Linear(input_dim, d_model, bias=True)
        self.stem_norm = nn.LayerNorm(d_model)
        self.ple_stem = nn.Sequential(nn.Linear(input_dim, ple_dim, bias=True), nn.LayerNorm(ple_dim), nn.SiLU())
        self.conv_blocks = nn.ModuleList([_DenseResConvSiLU(d_model, dilation=1 << b) for b in range(conv_layers)])

        cos, sin = _build_rope_cache(seq_len, d_model // heads, theta=256.0)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        self.attn_blocks = nn.ModuleList([
            _SplitHeadRoPERelBiasAttn(
                d_model=d_model,
                heads=heads,
                sequence_length=seq_len,
                ple_dim=ple_dim,
                has_val_residual=(i > 0),
                has_ffn=(i < attn_layers - 1),
                ffn_hidden=attn_ffn_hidden,
            )
            for i in range(attn_layers)
        ])

        self.moe_in_norm = nn.LayerNorm(d_model)
        self.shared_ffn = _SwiGLUBias(d_model, shared_ffn_hidden, d_model)
        self.moe_router_norm = nn.LayerNorm(d_model * 2)
        self.moe_router = nn.Linear(d_model * 2, num_experts)
        self.moe_experts = nn.ModuleList([_SwiGLUBias(d_model, seq_expert_hidden, d_model) for _ in range(num_experts)])

        self.pool_norm = nn.LayerNorm(d_model)
        self.pool_gate = nn.Linear(d_model, 1)
        self.final_norm = nn.LayerNorm(d_model * 2)
        self.shared_head = nn.Linear(d_model * 2, 1)
        self.head_router = nn.Linear(d_model * 2, num_experts)
        self.head_experts = nn.ModuleList([_SwiGLUBias(d_model * 2, head_expert_hidden, 1) for _ in range(num_experts)])

    def _route_topk(self, logits: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        probs = torch.softmax(logits.float(), dim=-1)
        vals, idx = torch.topk(probs, self.top_k, dim=-1, largest=True, sorted=True)
        return idx, vals / vals.sum(dim=-1, keepdim=True).clamp_min(1e-12)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xn = ((x.float() - self.in_mean) * self.in_inv_std).clamp(-12.0, 12.0)
        ple_cond = self.ple_stem(xn)
        h = self.stem_norm(self.stem_proj(xn))
        for blk in self.conv_blocks:
            h = blk(h)

        v_first = None
        for ablk in self.attn_blocks:
            h, v_first = ablk(h, ple_cond, self.rope_cos, self.rope_sin, v_first)

        h2 = self.moe_in_norm(h)
        shared_out = self.shared_ffn(h2)
        summary = torch.cat([h2.mean(dim=1), h2.amax(dim=1)], dim=-1)
        seq_idx, seq_w = self._route_topk(self.moe_router(self.moe_router_norm(summary)))

        b, t, d = h2.shape
        k = self.top_k
        flat_idx = seq_idx.reshape(-1)
        w_gu = torch.stack([torch.cat([e.gate_proj.weight, e.up_proj.weight], dim=0).t() for e in self.moe_experts], dim=0)
        b_gu = torch.stack([torch.cat([e.gate_proj.bias, e.up_proj.bias], dim=0) for e in self.moe_experts], dim=0)
        w_dn = torch.stack([e.down_proj.weight.t() for e in self.moe_experts], dim=0)
        b_dn = torch.stack([e.down_proj.bias for e in self.moe_experts], dim=0)

        x_rep = h2.unsqueeze(1).expand(b, k, t, d).reshape(b * k, t, d)
        gu = torch.bmm(x_rep, w_gu[flat_idx]) + b_gu[flat_idx].unsqueeze(1)
        gp, up = gu.chunk(2, dim=-1)
        dn = torch.bmm(F.silu(gp) * up, w_dn[flat_idx]) + b_dn[flat_idx].unsqueeze(1)
        seq_x = h + shared_out + (dn.view(b, k, t, d) * seq_w.to(dn.dtype).unsqueeze(-1).unsqueeze(-1)).sum(dim=1)

        hp = self.pool_norm(seq_x)
        gate_w = torch.softmax(self.pool_gate(hp), dim=1)
        pooled = self.final_norm(torch.cat([(hp * gate_w).sum(dim=1), hp.amax(dim=1)], dim=-1))

        head_idx, head_w = self._route_topk(self.head_router(pooled))
        flat_h = head_idx.reshape(-1)
        p_rep = pooled.unsqueeze(1).expand(b, k, -1).reshape(b * k, 1, -1)
        hw_gu = torch.stack([torch.cat([e.gate_proj.weight, e.up_proj.weight], dim=0).t() for e in self.head_experts], dim=0)
        hb_gu = torch.stack([torch.cat([e.gate_proj.bias, e.up_proj.bias], dim=0) for e in self.head_experts], dim=0)
        hw_dn = torch.stack([e.down_proj.weight.t() for e in self.head_experts], dim=0)
        hb_dn = torch.stack([e.down_proj.bias for e in self.head_experts], dim=0)

        h_gu = torch.bmm(p_rep, hw_gu[flat_h]) + hb_gu[flat_h].unsqueeze(1)
        hg, hu = h_gu.chunk(2, dim=-1)
        h_dn = (torch.bmm(F.silu(hg) * hu, hw_dn[flat_h]).squeeze(1) + hb_dn[flat_h]).view(b, k, -1)
        return self.shared_head(pooled) + (h_dn * head_w.to(h_dn.dtype).unsqueeze(-1)).sum(dim=1)


# ---------------------------------------------------------------------------
# Zero-dependency Safetensors Loader & Auto-Builder
# ---------------------------------------------------------------------------
def load_safetensors_raw(path: Path) -> Tuple[Dict[str, torch.Tensor], Dict[str, str]]:
    """Read FP32 / FP16 / I64 safetensors with stdlib + numpy only (no safetensors package required)."""
    with open(path, "rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(hdr_len).decode("utf-8"))
        payload = f.read()
    meta = {str(k): str(v) for k, v in (header.pop("__metadata__", {}) or {}).items()}
    state: Dict[str, torch.Tensor] = {}
    for name, info in header.items():
        dt = info["dtype"]
        start, end = info["data_offsets"]
        if dt == "F32":
            arr = np.frombuffer(payload, dtype="<f4", count=(end - start) // 4, offset=start).reshape(info["shape"]).copy()
            state[name] = torch.from_numpy(arr)
        elif dt == "F16":
            arr = np.frombuffer(payload, dtype="<f2", count=(end - start) // 2, offset=start).reshape(info["shape"]).astype(np.float32)
            state[name] = torch.from_numpy(arr)
        elif dt == "I64":
            arr = np.frombuffer(payload, dtype="<i8", count=(end - start) // 8, offset=start).reshape(info["shape"]).copy()
            state[name] = torch.from_numpy(arr)
        else:
            raise ValueError(f"Unsupported dtype {dt} for tensor {name}")
    return state, meta


def load_model(path: str | Path, device: str = "cpu") -> Tuple[nn.Module, Dict[str, str]]:
    """Load any Scaxe-AntiCheat-OSS .safetensors checkpoint in eval mode."""
    state, meta = load_safetensors_raw(Path(path))
    arch = meta.get("architecture", "")
    input_dim = int(meta.get("input_dim", INPUT_DIM))
    seq_len = int(meta.get("sequence_length", SEQUENCE_LENGTH))

    if arch == "conformer":
        model: nn.Module = PRCConformer(
            input_dim=input_dim,
            sequence_length=seq_len,
            d_model=int(meta["d_model"]),
            heads=int(meta["heads"]),
            layers=int(meta["layers"]),
        )
    elif arch == "conformer-moe":
        model = PRISMConformerMoE(
            input_dim=input_dim,
            sequence_length=seq_len,
            d_model=int(meta["d_model"]),
            heads=int(meta["heads"]),
            layers=int(meta["layers"]),
            num_experts=int(meta["num_experts"]),
            top_k=int(meta["top_k"]),
        )
    elif arch == "nano-conformer-micro-moe":
        model = PRISMNanoMicroMoE(
            input_dim=input_dim,
            sequence_length=seq_len,
            d_model=int(meta["d_model"]),
            stem_r=int(meta["stem_r"]),
            layers=int(meta["layers"]),
            heads=int(meta["heads"]),
            r_bot=int(meta["r_bot"]),
            num_experts=int(meta["num_experts"]),
            top_k=int(meta["top_k"]),
            exp_ff=int(meta["exp_ff"]),
            head_ff=int(meta["head_ff"]),
        )
    elif arch == "prism-2.6-splithead-moe":
        model = PRISM26SplitHeadMoE(meta)
    elif arch in ("spectra-dualcore-swarm", "spectra-dualcore"):
        model = SpectraDualCoreSwarm(meta)
    else:
        raise ValueError(f"Unknown architecture in metadata: {arch!r}")

    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    return model, meta


@torch.no_grad()
def predict_green_prob(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Return P(legitimate) in [0, 1] for input shape [B, 80, 84]."""
    return torch.sigmoid(model(x)).squeeze(-1)


def main() -> None:
    ap = argparse.ArgumentParser(description="Run inference or export ONNX for Scaxe-AntiCheat-OSS models.")
    ap.add_argument("weights", type=Path, help="Path to .safetensors file")
    ap.add_argument("--export-onnx", type=Path, default=None, help="Optional output .onnx path")
    ap.add_argument("--bench", type=int, default=50, help="Benchmark iterations on CPU (batch=1)")
    args = ap.parse_args()

    model, meta = load_model(args.weights, device="cpu")
    seq_len = int(meta.get("sequence_length", SEQUENCE_LENGTH))
    in_dim = int(meta.get("input_dim", INPUT_DIM))
    dummy = torch.zeros(1, seq_len, in_dim, dtype=torch.float32)
    with torch.no_grad():
        logit = float(model(dummy).item())
        p_green = float(torch.sigmoid(torch.tensor(logit)).item())

    t0 = time.perf_counter()
    with torch.no_grad():
        for _ in range(max(1, args.bench)):
            model(dummy)
    ms = (time.perf_counter() - t0) * 1000.0 / max(1, args.bench)

    print(
        f"Loaded {meta.get('model_id', args.weights.name)} "
        f"(arch={meta.get('architecture')}, params={sum(p.numel() for p in model.parameters()):,})"
    )
    print(f"Dummy zero-window output: logit={logit:+.4f}, p_green={p_green:.4f}, avg_cpu_latency={ms:.2f} ms/window")

    if args.export_onnx is not None:
        torch.onnx.export(
            model,
            dummy,
            str(args.export_onnx),
            input_names=["features"],
            output_names=["green_logit"],
            dynamic_axes={"features": {0: "batch"}, "green_logit": {0: "batch"}},
            opset_version=17,
        )
        print(f"Exported ONNX -> {args.export_onnx}")


if __name__ == "__main__":
    main()
