#!/usr/bin/env python3
"""Standalone PyTorch inference & ONNX export for Scaxe-AntiCheat-OSS (Legacy 84-dim models).

Supported checkpoints (auto-detected from safetensors __metadata__):
  - PRC-Open-0.5.5-1M.safetensors            (conformer,                983,546 params)
  - PRISM-Open-0.7.3-4.8M-A890K.safetensors  (conformer-moe,          4,838,844 total / 883,624 active)
  - PRISM-Open-0.7.1-97K-A9.9K.safetensors   (nano-conformer-micro-moe,  96,612 total /   9,928 active)

Usage:
  python model.py PRISM-Open-0.7.3-4.8M-A890K.safetensors
  python model.py PRISM-Open-0.7.1-97K-A9.9K.safetensors --export-onnx prism_071_nano.onnx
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
# Zero-dependency Safetensors Loader & Auto-Builder
# ---------------------------------------------------------------------------
def load_safetensors_raw(path: Path) -> Tuple[Dict[str, torch.Tensor], Dict[str, str]]:
    """Read FP32 safetensors with stdlib only (no external safetensors package required)."""
    with open(path, "rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(hdr_len).decode("utf-8"))
        payload = f.read()
    meta = {str(k): str(v) for k, v in (header.pop("__metadata__", {}) or {}).items()}
    state: Dict[str, torch.Tensor] = {}
    for name, info in header.items():
        if info["dtype"] != "F32":
            raise ValueError(f"Unsupported dtype {info['dtype']} for tensor {name}")
        start, end = info["data_offsets"]
        arr = np.frombuffer(payload, dtype="<f4", count=(end - start) // 4, offset=start).reshape(info["shape"]).copy()
        state[name] = torch.from_numpy(arr)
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
    dummy = torch.zeros(1, SEQUENCE_LENGTH, INPUT_DIM, dtype=torch.float32)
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
