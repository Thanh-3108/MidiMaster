"""Deep Generative Multi-Track MIDI Transformer (Llama-style with RoPE + SwiGLU + KV-Cache).

Implemented with real-valued RoPE and DirectML-compatible attention fallback so it
trains and generates reliably on AMD DirectML (privateuseone), NVIDIA CUDA, and CPU.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class MidiModelConfig:
    vocab_size: int = 1024
    n_layer: int = 10
    n_head: int = 8
    n_kv_head: int = 8
    n_embd: int = 512
    seq_len: int = 1536
    dropout: float = 0.1
    rope_theta: float = 10000.0
    tie_word_embeddings: bool = True

    def __post_init__(self) -> None:
        if self.n_embd % self.n_head != 0:
            raise ValueError(f"n_embd ({self.n_embd}) must be divisible by n_head ({self.n_head})")
        if self.head_dim % 2 != 0:
            raise ValueError(f"head_dim ({self.head_dim}) must be even for RoPE")
        if self.n_head % self.n_kv_head != 0:
            raise ValueError(f"n_head ({self.n_head}) must be divisible by n_kv_head ({self.n_kv_head})")

    @property
    def head_dim(self) -> int:
        return self.n_embd // self.n_head


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f = x.float()
        normed = x_f * torch.rsqrt(x_f.pow(2).mean(-1, keepdim=True) + self.eps)
        return (normed * self.weight.float()).type_as(x)


def precompute_rope(dim: int, max_seq_len: int, theta: float = 10000.0) -> Tuple[torch.Tensor, torch.Tensor]:
    """Precompute real-valued cosine and sine tables (DirectML-safe, no complex ops)."""
    inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
    t = torch.arange(max_seq_len, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)  # (T, dim/2)
    emb = torch.cat([freqs, freqs], dim=-1)  # (T, dim)
    return emb.cos(), emb.sin()


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    pos_offset: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Apply rotary position embeddings to query and key tensors of shape (B, H, T, D)."""
    T = q.shape[2]
    if pos_offset + T > cos.shape[0]:
        raise ValueError(f"RoPE sequence length {pos_offset + T} exceeds buffer limit {cos.shape[0]}")
    c = cos[pos_offset : pos_offset + T].unsqueeze(0).unsqueeze(0).to(q.dtype)
    s = sin[pos_offset : pos_offset + T].unsqueeze(0).unsqueeze(0).to(q.dtype)
    return (q * c) + (_rotate_half(q) * s), (k * c) + (_rotate_half(k) * s)


class CausalSelfAttention(nn.Module):
    """Multi-Head / Grouped-Query Causal Self-Attention with optional KV cache."""

    def __init__(self, cfg: MidiModelConfig) -> None:
        super().__init__()
        self.n_head = cfg.n_head
        self.n_kv_head = cfg.n_kv_head
        self.head_dim = cfg.head_dim
        self.n_rep = cfg.n_head // cfg.n_kv_head
        self.dropout_p = cfg.dropout

        self.q_proj = nn.Linear(cfg.n_embd, cfg.n_head * self.head_dim, bias=False)
        self.k_proj = nn.Linear(cfg.n_embd, cfg.n_kv_head * self.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.n_embd, cfg.n_kv_head * self.head_dim, bias=False)
        self.o_proj = nn.Linear(cfg.n_head * self.head_dim, cfg.n_embd, bias=False)
        self.resid_drop = nn.Dropout(cfg.dropout)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_cache: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        B, T, C = x.shape
        q = self.q_proj(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_kv_head, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_kv_head, self.head_dim).transpose(1, 2)

        pos_offset = kv_cache[0].shape[2] if kv_cache is not None else 0
        q, k = apply_rope(q, k, cos, sin, pos_offset=pos_offset)

        if kv_cache is not None:
            k = torch.cat([kv_cache[0], k], dim=2)
            v = torch.cat([kv_cache[1], v], dim=2)
        next_cache = (k, v) if use_cache else None

        if self.n_rep > 1:
            k_attn = k.repeat_interleave(self.n_rep, dim=1)
            v_attn = v.repeat_interleave(self.n_rep, dim=1)
        else:
            k_attn, v_attn = k, v

        is_dml = x.device.type == "privateuseone"
        if not is_dml and hasattr(F, "scaled_dot_product_attention") and (kv_cache is None or T == 1):
            drop_p = self.dropout_p if self.training else 0.0
            y = F.scaled_dot_product_attention(
                q, k_attn, v_attn,
                is_causal=(T > 1 and kv_cache is None),
                dropout_p=drop_p,
            )
        else:
            scale = 1.0 / math.sqrt(self.head_dim)
            att = torch.matmul(q, k_attn.transpose(-2, -1)).float() * scale
            if T > 1:
                S = k_attn.shape[2]
                mask = torch.triu(
                    torch.full((T, S), float("-inf"), device=x.device, dtype=torch.float32),
                    diagonal=S - T + 1,
                )
                att = att + mask.unsqueeze(0).unsqueeze(0)
            att = F.softmax(att, dim=-1).type_as(q)
            if self.training and self.dropout_p > 0:
                att = F.dropout(att, p=self.dropout_p)
            y = torch.matmul(att, v_attn)

        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_drop(self.o_proj(y)), next_cache


class SwiGLUFFN(nn.Module):
    """SwiGLU Feed-Forward Network."""

    def __init__(self, cfg: MidiModelConfig) -> None:
        super().__init__()
        hidden = int((8 * cfg.n_embd) / 3)
        hidden = ((hidden + 63) // 64) * 64
        self.gate_proj = nn.Linear(cfg.n_embd, hidden, bias=False)
        self.up_proj = nn.Linear(cfg.n_embd, hidden, bias=False)
        self.down_proj = nn.Linear(hidden, cfg.n_embd, bias=False)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x)))


class TransformerBlock(nn.Module):
    def __init__(self, cfg: MidiModelConfig) -> None:
        super().__init__()
        self.norm1 = RMSNorm(cfg.n_embd)
        self.attn = CausalSelfAttention(cfg)
        self.norm2 = RMSNorm(cfg.n_embd)
        self.ffn = SwiGLUFFN(cfg)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_cache: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        h, next_cache = self.attn(self.norm1(x), cos, sin, kv_cache=kv_cache, use_cache=use_cache)
        x = x + h
        x = x + self.ffn(self.norm2(x))
        return x, next_cache


class MidiMasterModel(nn.Module):
    """Deep Autoregressive & Infilling Transformer for Expressive Multi-Track MIDI."""

    def __init__(self, cfg: MidiModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.emb_drop = nn.Dropout(cfg.dropout)
        self.layers = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.n_layer)])
        self.norm_f = RMSNorm(cfg.n_embd)
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        if cfg.tie_word_embeddings:
            self.lm_head.weight = self.tok_emb.weight

        cos, sin = precompute_rope(cfg.head_dim, cfg.seq_len * 2, cfg.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(
        self,
        idx: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        pad_id: int = 0,
        kv_caches: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
        use_cache: bool = False,
        gradient_checkpointing: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[List[Tuple[torch.Tensor, torch.Tensor]]]]:
        if gradient_checkpointing and self.training and (kv_caches is not None or use_cache):
            raise ValueError("kv_caches/use_cache cannot be combined with gradient_checkpointing during training")
        x = self.emb_drop(self.tok_emb(idx))
        next_caches: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = [] if use_cache else None

        for i, layer in enumerate(self.layers):
            layer_cache = kv_caches[i] if kv_caches is not None else None
            if gradient_checkpointing and self.training and not use_cache:
                x, c = torch.utils.checkpoint.checkpoint(
                    layer, x, self.rope_cos, self.rope_sin, None, False, use_reentrant=False
                )
            else:
                x, c = layer(x, self.rope_cos, self.rope_sin, kv_cache=layer_cache, use_cache=use_cache)
            if next_caches is not None and c is not None:
                next_caches.append(c)

        x = self.norm_f(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
                ignore_index=pad_id,
            )
        return logits, loss, next_caches


def build_model_from_profile(profile_cfg: Dict[str, object], vocab_size: int) -> MidiMasterModel:
    """Instantiate MidiMasterModel from a YAML profile dictionary."""
    cfg = MidiModelConfig(
        vocab_size=vocab_size,
        n_layer=int(profile_cfg["n_layer"]),
        n_head=int(profile_cfg["n_head"]),
        n_kv_head=int(profile_cfg["n_kv_head"]),
        n_embd=int(profile_cfg["n_embd"]),
        seq_len=int(profile_cfg["seq_len"]),
        dropout=float(profile_cfg.get("dropout", 0.1)),
        rope_theta=float(profile_cfg.get("rope_theta", 10000.0)),
        tie_word_embeddings=bool(profile_cfg.get("tie_word_embeddings", True)),
    )
    return MidiMasterModel(cfg)
