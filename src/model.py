"""Gün 4 — Sıfırdan Llama Tarzı ~124M Decoder-Only Transformer (`TurkishGPT`).

Modern mimari bileşenleri:
- RMSNorm (float32 hesaplama ile sayısal kararlılık)
- RoPE (Rotary Positional Embeddings — göreceli konum bilgisi, mutlak pos embedding yok)
- SwiGLU MLP (3 projeksiyonlu kapılı aktivasyon; d_ff=2560 ile toplam ~124.3M parametre)
- Causal Self-Attention + PyTorch SDPA (A100/L4 üzerinde otomatik FlashAttention backend)
- Weight Tying (tok_emb ve lm_head ağırlıkları paylaşılır; ~25.2M parametre tasarrufu)
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ModelConfig:
    vocab_size: int = 32768
    max_seq_len: int = 1024
    n_layer: int = 12
    d_model: int = 768
    n_head: int = 12
    d_ff: int = 2560
    norm_eps: float = 1e-5
    rope_theta: float = 10000.0
    dropout: float = 0.0
    tie_embeddings: bool = True

    def __post_init__(self) -> None:
        if self.d_model % self.n_head != 0:
            raise ValueError(f"d_model ({self.d_model}) n_head ({self.n_head}) sayısına tam bölünmeli")
        if (self.d_model // self.n_head) % 2 != 0:
            raise ValueError("RoPE için head_dim çift sayı olmalı")

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_head

    @classmethod
    def from_json(cls, path: Path | str) -> "ModelConfig":
        return cls(**json.loads(Path(path).read_text(encoding="utf-8")))


class RMSNorm(nn.Module):
    """LayerNorm'a göre mean-centering atlar; daha hızlı ve modern LLM standardı."""

    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f32 = x.float()
        normed = x_f32 * torch.rsqrt(x_f32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (normed * self.weight.float()).type_as(x)


def precompute_rope_cache(
    max_seq_len: int,
    head_dim: int,
    theta: float = 10000.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """RoPE cos/sin tablolarını önceden hesaplar: shape (max_seq_len, head_dim // 2)."""
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    positions = torch.arange(max_seq_len, dtype=torch.float32)
    freqs = torch.outer(positions, inv_freq)  # (T, head_dim/2)
    return torch.cos(freqs), torch.sin(freqs)


def apply_rotary_emb(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x: (B, n_head, T, head_dim); cos/sin: (T, head_dim // 2)."""
    orig_dtype = x.dtype
    x_f32 = x.float()
    x1 = x_f32[..., 0::2]
    x2 = x_f32[..., 1::2]
    cos_b = cos.unsqueeze(0).unsqueeze(0)  # (1, 1, T, head_dim/2)
    sin_b = sin.unsqueeze(0).unsqueeze(0)
    out1 = x1 * cos_b - x2 * sin_b
    out2 = x1 * sin_b + x2 * cos_b
    out = torch.stack((out1, out2), dim=-1).flatten(-2)
    return out.to(orig_dtype)


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.n_head = cfg.n_head
        self.head_dim = cfg.head_dim
        self.dropout = cfg.dropout
        self.wqkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.wo = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.resid_dropout = nn.Dropout(cfg.dropout)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_cache: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        bsz, seq_len, d_model = x.shape
        qkv = self.wqkv(x)
        q, k, v = qkv.split(d_model, dim=-1)

        q = q.view(bsz, seq_len, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(bsz, seq_len, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(bsz, seq_len, self.n_head, self.head_dim).transpose(1, 2)

        q = apply_rotary_emb(q, cos, sin)
        k = apply_rotary_emb(k, cos, sin)

        if kv_cache is not None:
            past_k, past_v = kv_cache
            k = torch.cat((past_k, k), dim=2)
            v = torch.cat((past_v, v), dim=2)
        new_cache = (k, v)

        attn_drop = self.dropout if self.training else 0.0
        # Prefill (kv_cache=None): is_causal=True -> FlashAttention.
        # Decode (seq_len==1): tüm geçmiş key'ler zaten <= start_pos -> is_causal=False.
        # Çoklu token devam (ör. <result>...</result>): açık attn_mask verilir.
        if attn_mask is not None:
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=attn_drop, is_causal=False)
        else:
            use_causal = (kv_cache is None) and (seq_len > 1)
            out = F.scaled_dot_product_attention(q, k, v, dropout_p=attn_drop, is_causal=use_causal)

        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, d_model)
        return self.resid_dropout(self.wo(out)), new_cache


class SwiGLU(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.w_gate = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.w_up = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.w_down = nn.Linear(cfg.d_ff, cfg.d_model, bias=False)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.w_down(F.silu(self.w_gate(x)) * self.w_up(x)))


class TransformerBlock(nn.Module):
    """Pre-Norm Decoder bloğu: derin ağlarda gradient akışını kararlı tutar."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.norm1 = RMSNorm(cfg.d_model, eps=cfg.norm_eps)
        self.attn = CausalSelfAttention(cfg)
        self.norm2 = RMSNorm(cfg.d_model, eps=cfg.norm_eps)
        self.mlp = SwiGLU(cfg)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_cache: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        attn_out, new_cache = self.attn(self.norm1(x), cos, sin, kv_cache=kv_cache, attn_mask=attn_mask)
        x = x + attn_out
        x = x + self.mlp(self.norm2(x))
        return x, new_cache


class TurkishGPT(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.n_layer)])
        self.final_norm = RMSNorm(cfg.d_model, eps=cfg.norm_eps)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)

        if cfg.tie_embeddings:
            self.lm_head.weight = self.tok_emb.weight

        cos, sin = precompute_rope_cache(cfg.max_seq_len, cfg.head_dim, cfg.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        self.apply(self._init_weights)
        # Residual çıkış projeksiyonlarını katman derinliğine göre ölçekle (GPT-2/Llama init)
        resid_std = 0.02 / math.sqrt(2 * cfg.n_layer)
        for block in self.blocks:
            nn.init.normal_(block.attn.wo.weight, mean=0.0, std=resid_std)
            nn.init.normal_(block.mlp.w_down.weight, mean=0.0, std=resid_std)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self,
        idx: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        past_kvs: Optional[list[tuple[torch.Tensor, torch.Tensor]]] = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]] | tuple[torch.Tensor, Optional[torch.Tensor], list[tuple[torch.Tensor, torch.Tensor]]]:
        _, seq_len = idx.shape
        start_pos = past_kvs[0][0].size(2) if past_kvs is not None else 0
        if start_pos + seq_len > self.cfg.max_seq_len:
            raise ValueError(f"start_pos + seq_len ({start_pos + seq_len}) > max_seq_len ({self.cfg.max_seq_len})")

        x = self.drop(self.tok_emb(idx))
        cos = self.rope_cos[start_pos : start_pos + seq_len]
        sin = self.rope_sin[start_pos : start_pos + seq_len]

        attn_mask = None
        if past_kvs is not None and seq_len > 1:
            # Çoklu token devamında (ör. <result>...</result> eklerken) kesin causal mask
            total_k = start_pos + seq_len
            q_pos = torch.arange(start_pos, total_k, device=idx.device).unsqueeze(1)
            k_pos = torch.arange(0, total_k, device=idx.device).unsqueeze(0)
            attn_mask = k_pos <= q_pos  # (seq_len, total_k) bool mask

        new_kvs: list[tuple[torch.Tensor, torch.Tensor]] = []
        for i, block in enumerate(self.blocks):
            layer_kv = past_kvs[i] if past_kvs is not None else None
            x, layer_new_kv = block(x, cos, sin, kv_cache=layer_kv, attn_mask=attn_mask)
            if use_cache:
                new_kvs.append(layer_new_kv)

        x = self.final_norm(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            # ignore_index=-100 SFT assistant-only loss masking ile doğrudan uyumludur.
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-100)
        if use_cache:
            return logits, loss, new_kvs
        return logits, loss

    def count_parameters(self) -> dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        emb = self.tok_emb.weight.numel()
        non_emb = total - emb
        return {"total": total, "embedding": emb, "non_embedding": non_emb}

    def estimate_mfu(self, tokens_per_sec: float, device_peak_flops: float) -> float:
        """PaLM / Chinchilla yaklaşık MFU hesabı: 6 * N_non_emb * tok/s / peak_flops."""
        n_params = self.count_parameters()["total"]
        # Yaklaşık forward+backward FLOP/token: 6N + 12*L*H*Q*T
        c = self.cfg
        flops_per_token = 6 * n_params + 12 * c.n_layer * c.n_head * c.head_dim * c.max_seq_len
        achieved = flops_per_token * tokens_per_sec
        return achieved / device_peak_flops

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 0.8,
        top_k: int = 50,
        top_p: float = 0.9,
        repetition_penalty: float = 1.0,
        eos_id: Optional[int] = None,
        stop_token_ids: Optional[list[int]] = None,
        use_kv_cache: bool = True,
    ) -> torch.Tensor:
        """KV-cache, top-k, top-p (nucleus) ve repetition_penalty destekli üretim."""
        was_training = self.training
        self.eval()

        stop_set: set[int] = set(stop_token_ids or [])
        if eos_id is not None:
            stop_set.add(eos_id)

        past_kvs = None
        # İlk prefill: bağlam max_seq_len'i aşıyorsa sondan kırp
        if idx.size(1) > self.cfg.max_seq_len:
            idx = idx[:, -self.cfg.max_seq_len :]

        for step in range(max_new_tokens):
            if use_kv_cache:
                if past_kvs is None:
                    logits, _, past_kvs = self(idx, use_cache=True)
                else:
                    if past_kvs[0][0].size(2) >= self.cfg.max_seq_len:
                        # Context penceresi dolduysa cache sıfırlayıp son pencereyi yeniden hesapla
                        idx_win = idx[:, -(self.cfg.max_seq_len - 1) :]
                        logits, _, past_kvs = self(idx_win, use_cache=True)
                    else:
                        logits, _, past_kvs = self(idx[:, -1:], past_kvs=past_kvs, use_cache=True)
            else:
                idx_cond = idx[:, -self.cfg.max_seq_len :]
                logits, _ = self(idx_cond)

            next_logits = logits[:, -1, :].float()

            # Repetition penalty (Keskar et al. — tekrar döngülerini engeller)
            if repetition_penalty != 1.0:
                window = idx[:, -128:]
                for b in range(idx.size(0)):
                    seen_ids = torch.unique(window[b])
                    vals = next_logits[b, seen_ids]
                    next_logits[b, seen_ids] = torch.where(
                        vals > 0, vals / repetition_penalty, vals * repetition_penalty
                    )

            if temperature <= 0.0:
                next_id = torch.argmax(next_logits, dim=-1, keepdim=True)
            else:
                next_logits = next_logits / temperature
                if top_k is not None and top_k > 0:
                    k = min(top_k, next_logits.size(-1))
                    v, _ = torch.topk(next_logits, k)
                    next_logits[next_logits < v[:, [-1]]] = -float("inf")
                if top_p is not None and 0.0 < top_p < 1.0:
                    sorted_logits, sorted_indices = torch.sort(next_logits, descending=True)
                    cum_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                    sorted_mask = cum_probs > top_p
                    sorted_mask[..., 1:] = sorted_mask[..., :-1].clone()
                    sorted_mask[..., 0] = False
                    mask = sorted_mask.scatter(1, sorted_indices, sorted_mask)
                    next_logits[mask] = -float("inf")
                probs = F.softmax(next_logits, dim=-1)
                next_id = torch.multinomial(probs, num_samples=1)

            idx = torch.cat((idx, next_id), dim=1)
            if stop_set and all(int(tok) in stop_set for tok in next_id.view(-1).tolist()):
                break

        if was_training:
            self.train()
        return idx
