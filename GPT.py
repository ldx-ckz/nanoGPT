from torch.distributed import init_process_group, destroy_process_group
import argparse
import hashlib
import shutil
from kv_cache import LayerCache, append_kv, stable_topk
from checkpoint import atomic_save, inference_state, prune_checkpoints
from bisect import bisect_right
import json
import os
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
import math
from dataclasses import asdict, dataclass
from pathlib import Path
import torch
import torch.nn as nn
from torch.nn import functional as F
import time
import inspect
import numpy as np

PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIRS = {
    "wikitext": "wikitext103",
    "tinystory": "tinystories",
}


class RoPE(nn.Module):
    def __init__(self, config, base=10000.0, head_dim=None):
        super().__init__()
        if head_dim is None:
            head_dim = config.n_embed//config.n_head
        assert head_dim % 2 == 0
        inv_freq = base**(
            -torch.arange(0, head_dim, 2, dtype=torch.float32)
            / head_dim
        )
        pos = torch.arange(config.block_size, dtype=torch.float32)
        angels = pos[:, None]*inv_freq[None, :]
        self.register_buffer(
            "cos_cached",
            angels.cos()[None, None, :, :],
            persistent=False,
        )
        self.register_buffer(
            "sin_cached",
            angels.sin()[None, None, :, :],
            persistent=False,
        )

    def forward(self, x, offset=0):
        T = x.size(-2)
        end = T+offset
        assert end <= self.cos_cached.size(-2)
        cos = self.cos_cached[:, :, offset:end, :]
        sin = self.sin_cached[:, :, offset:end, :]
        x_float = x.float()
        x_even = x_float[..., 0::2]
        x_odd = x_float[..., 1::2]
        rot_even = x_even*cos-x_odd*sin
        rot_odd = x_even*sin+x_odd*cos

        rot = torch.stack(
            (rot_even, rot_odd), dim=-1
        ).flatten(-2)
        return rot.to(dtype=x.dtype)


class DSAIndexer(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.n_head = config.dsa_index_heads
        self.head_dim = config.dsa_index_dim
        self.rope_dim = config.mla_rope_dim
        assert self.rope_dim % 2 == 0
        self.q_proj = nn.Linear(
            config.n_embed, self.n_head*self.head_dim, bias=False)
        self.k_proj = nn.Linear(config.n_embed, self.head_dim, bias=False)
        self.k_norm = nn.LayerNorm(self.head_dim)
        self.weight_proj = nn.Linear(config.n_embed, self.n_head, bias=False)
        self.rope = RoPE(config, head_dim=self.rope_dim)

    def forward(self, x, past_kv=None, offset=0):
        x = x.detach()
        B, T, _ = x.size()
        q = self.q_proj(x).view(B, T, self.n_head,
                                self.head_dim).transpose(1, 2)
        k = self.k_norm(self.k_proj(x)).unsqueeze(1)
        q = torch.cat((
            self.rope(q[..., :self.rope_dim], offset=offset),
            q[..., self.rope_dim:]
        ), dim=-1)
        k = torch.cat((
            self.rope(k[..., :self.rope_dim], offset=offset),
            k[..., self.rope_dim:]
        ), dim=-1)
        k = append_kv(past_kv, 2, k, offset)
        weights = self.weight_proj(x).transpose(1, 2).unsqueeze(-1)
        with torch.autocast(device_type=x.device.type, enabled=False):
            similarity = q.float()@k.float().transpose(-2, -1)
            similarity = F.relu(similarity*self.head_dim**-0.5)
            scores = (similarity*weights.float()*self.n_head**-0.5).sum(dim=1)
        return scores, k


class CausalSelfAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        assert config.n_embed % config.n_head == 0
        self.n_head = config.n_head
        self.n_embed = config.n_embed
        self.head_dim = config.n_embed//config.n_head
        self.use_mla = config.attention in ("mla", "dsa")
        self.use_dsa = config.attention == "dsa"
        self.use_gpt2 = config.attention == "gpt2"
        if self.use_dsa:
            assert config.dsa_topk > 0
            self.topk = config.dsa_topk
            self.indexer = DSAIndexer(config)
        if self.use_mla:
            self.kv_rank = config.mla_kv_rank
            self.rope_dim = config.mla_rope_dim
            assert self.kv_rank > 0
            assert 0 < self.rope_dim < self.head_dim
            assert self.rope_dim % 2 == 0
            self.cont_dim = self.head_dim-self.rope_dim
            self.q_proj = nn.Linear(self.n_embed, self.n_embed, bias=False)
            self.kv_down = nn.Linear(
                self.n_embed, self.kv_rank+self.rope_dim, bias=False)
            self.kv_norm = RMSNorm(self.kv_rank)
            self.kv_up = nn.Linear(self.kv_rank, self.n_head*(
                self.cont_dim+self.head_dim), bias=False)
        else:
            self.c_attn = nn.Linear(
                config.n_embed, config.n_embed*3, bias=self.use_gpt2)
        self.c_proj = nn.Linear(
            config.n_embed, config.n_embed, bias=self.use_gpt2)
        self.c_proj.GPT2_SCALE_INIT = 1
        self.rope = None if self.use_gpt2 else RoPE(
            config, head_dim=self.rope_dim if self.use_mla else None)

    def _mla_parts(self, x, past_kv, past_len):
        B, T, _ = x.size()
        q = self.q_proj(x).view(B, T, self.n_head,
                                self.head_dim).transpose(1, 2)
        q_cont, q_rope = q.split((self.cont_dim, self.rope_dim), dim=-1)
        q_rope = self.rope(q_rope, offset=past_len)
        latent, k_rope = self.kv_down(x).split(
            (self.kv_rank, self.rope_dim), dim=-1)
        latent = self.kv_norm(latent)
        k_rope = self.rope(k_rope.unsqueeze(1), offset=past_len)
        latent = append_kv(past_kv, 0, latent, past_len)
        k_rope = append_kv(past_kv, 1, k_rope, past_len)
        return q_cont, q_rope, latent, k_rope

    def _mla_qkv(self, x, past_kv, past_len, use_cache):
        B = x.size(0)
        q_cont, q_rope, latent, k_rope = self._mla_parts(x, past_kv, past_len)
        new_cache = (latent, k_rope) if use_cache else None
        S = latent.size(-2)
        kv = self.kv_up(latent).reshape(B, S, self.n_head, -1).transpose(1, 2)
        k_cont, v = kv.split((self.cont_dim, self.head_dim), dim=-1)
        q = torch.cat((q_cont, q_rope), dim=-1)
        k = torch.cat((k_cont, k_rope.expand(-1, self.n_head, -1, -1)), dim=-1)
        return q, k, v, new_cache

    def _latent_decode(self, x, cache, offset, dsa_sparse):
        q, q_rope, latent, k_rope = self._mla_parts(x, cache, offset)
        if self.use_dsa:
            scores, _ = self.indexer(x, cache, offset)
            if dsa_sparse and scores.size(-1) > self.topk:
                ids = stable_topk(scores[:, 0], self.topk)
                latent = latent.gather(1, ids.unsqueeze(-1).expand(-1, -1, self.kv_rank))
                k_rope = k_rope.gather(2, ids[:, None, :, None].expand(-1, 1, -1, self.rope_dim))
        weights = self.kv_up.weight.view(self.n_head, -1, self.kv_rank)
        wk, wv = weights.split((self.cont_dim, self.head_dim), dim=1)
        scores = (q @ wk) @ latent[:, None].transpose(-2, -1)
        scores = scores + q_rope @ k_rope.transpose(-2, -1)
        probs = (scores.float() * self.head_dim**-0.5).softmax(-1).to(latent.dtype)
        y = (probs @ latent[:, None]) @ wv.transpose(-2, -1)
        return self.c_proj(y.reshape_as(x)), cache, x.new_zeros((), dtype=torch.float32)

    def _dsa_attention(self, x, past_kv, use_cache, dsa_sparse, return_aux_loss):
        B, T, C = x.size()
        past_len = past_kv[0].size(-2) if past_kv else 0
        q, k, v, mla_cache = self._mla_qkv(x, past_kv, past_len, use_cache)
        scores, index_k = self.indexer(x, past_kv, past_len)
        S = k.size(-2)
        q_pos = past_len+torch.arange(T, device=x.device)
        k_pos = torch.arange(S, device=x.device)
        causal = k_pos[None, :] <= q_pos[:, None]
        allowed = causal.unsqueeze(0).expand(B, -1, -1)
        if dsa_sparse:
            r_scores = scores.detach().masked_fill(~allowed, -torch.inf)
            indices = r_scores.argsort(
                dim=-1, descending=True, stable=True
            )[..., :min(self.topk, S)]
            selected = torch.zeros_like(allowed)
            selected.scatter_(-1, indices, True)
            allowed = selected & allowed
        aux_loss = x.new_zeros((), dtype=torch.float32)
        if return_aux_loss:
            with torch.autocast(device_type=x.device.type, enabled=False):
                with torch.no_grad():
                    teacher = torch.zeros_like(scores, dtype=torch.float32)
                    for head in range(self.n_head):
                        attention_scores = (q[:, head].float() @
                                            k[:, head].float().transpose(-2, -1)) *\
                            self.head_dim**-0.5
                        attention_scores = attention_scores.masked_fill(
                            ~allowed, -torch.inf
                        )
                        teacher += attention_scores.softmax(dim=-1)
                    teacher /= self.n_head
                index_log_probs = scores.float().masked_fill(
                    ~allowed, -torch.inf
                ).log_softmax(dim=-1)
                index_log_probs = index_log_probs.masked_fill(~allowed, 0.0)
                aux_loss = F.kl_div(
                    index_log_probs, teacher, reduction="sum"
                )/(B*T)
        y = F.scaled_dot_product_attention(
            q, k, v, attn_mask=allowed.unsqueeze(1),
            is_causal=False
        )
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        y = self.c_proj(y)
        new_cache = None
        if use_cache:
            new_cache = (*mla_cache, index_k)
        return y, new_cache, aux_loss

    def forward(self, x, past_kv=None, use_cache=False, dsa_sparse=True, return_aux_loss=False):
        if (self.use_mla and isinstance(past_kv, LayerCache) and past_kv.absorb
                and past_kv and x.size(1) == 1 and not return_aux_loss):
            return self._latent_decode(x, past_kv, past_kv[0].size(-2), dsa_sparse)
        if self.use_dsa:
            return self._dsa_attention(
                x, past_kv, use_cache, dsa_sparse, return_aux_loss)
        B, T, C = x.size()
        past_len = past_kv[0].size(-2) if past_kv else 0
        if self.use_mla:
            q, k, v, new_cache = self._mla_qkv(x, past_kv, past_len, use_cache)
        else:
            qkv = self.c_attn(x)
            q, k, v = qkv.split(self.n_embed, dim=-1)
            q = q.view(B, T, self.n_head, C//self.n_head).transpose(1, 2)
            k = k.view(B, T, self.n_head, C//self.n_head).transpose(1, 2)
            v = v.view(B, T, self.n_head, C//self.n_head).transpose(1, 2)
            if self.rope is not None:
                q = self.rope(q, offset=past_len)
                k = self.rope(k, offset=past_len)
            k = append_kv(past_kv, 0, k, past_len)
            v = append_kv(past_kv, 1, v, past_len)
            new_cache = (k, v) if use_cache else None
        if past_len == 0:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        elif T == 1:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        else:
            q_pos = past_len+torch.arange(T, device=x.device)
            k_pos = torch.arange(k.size(-2), device=x.device)
            mask = k_pos[None, :] <= q_pos[:, None]
            y = F.scaled_dot_product_attention(
                q, k, v, attn_mask=mask, is_causal=False)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        y = self.c_proj(y)
        return y, new_cache, x.new_zeros((), dtype=torch.float32)


class SwiGLU(nn.Module):
    def __init__(self, config, hidden_dim=None):
        super().__init__()

        dim = config.n_embed
        if hidden_dim is None:
            hidden_dim = 8 * dim // 3

        self.gate_proj = nn.Linear(dim, hidden_dim, bias=False)
        self.up_proj = nn.Linear(dim, hidden_dim, bias=False)
        self.down_proj = nn.Linear(hidden_dim, dim, bias=False)

        self.down_proj.GPT2_SCALE_INIT = 1

    def forward(self, x):
        gate = F.silu(self.gate_proj(x))
        value = self.up_proj(x)
        return self.down_proj(gate * value)


class MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.swg = SwiGLU(config)

    def forward(self, x):
        return self.swg(x)


class MoE(nn.Module):
    def __init__(self, config):
        super().__init__()
        use_shared = config.ffn == "moe-shared"
        self.top_k = 3 if use_shared else 2
        num_experts = 7 if use_shared else 4
        dense_width = 8*config.n_embed//3
        expert_width = dense_width//(self.top_k+int(use_shared))
        self.router = nn.Linear(config.n_embed, num_experts, bias=False)
        self.experts = nn.ModuleList(
            SwiGLU(config, hidden_dim=expert_width)
            for _ in range(num_experts)
        )
        self.shared_expert = SwiGLU(
            config, hidden_dim=expert_width) if use_shared else None
        self.register_buffer(
            "router_bias",
            torch.zeros(num_experts, dtype=torch.float32)
            if config.moe_balance == "bias" else None,
        )

    @torch.no_grad()
    def update_router_bias(self, counts, rate):
        loads = counts.float()
        direction = (loads.mean()-loads).sign()
        self.router_bias.add_(direction, alpha=rate)

    def route(self, flat):
        with torch.autocast(device_type=flat.device.type, enabled=False):
            scores = F.linear(flat.float(), self.router.weight.float()).sigmoid()
            selection = scores if self.router_bias is None else scores + self.router_bias
            ids = selection.topk(self.top_k, dim=-1).indices
            weights = scores.gather(-1, ids)
            return scores, ids, weights / weights.sum(-1, keepdim=True).clamp_min(1e-8)

    def forward(self, x, return_stats=False):
        flat = x.reshape(-1, x.size(-1))
        scores, expert_ids, weights = self.route(flat)
        order = expert_ids.flatten().argsort()
        tokens = order // self.top_k
        sizes = torch.bincount(expert_ids.flatten(), minlength=len(self.experts)).tolist()
        groups = flat.index_select(0, tokens).split(sizes)
        values = torch.cat([expert(group) for expert, group in zip(self.experts, groups) if group.size(0)])
        weighted = values.float() * weights.flatten().index_select(0, order).unsqueeze(1)
        out = torch.zeros_like(flat)
        out.index_add_(0, tokens, weighted.to(flat.dtype))
        if self.shared_expert is not None:
            out = out + self.shared_expert(flat)

        out = out.reshape_as(x)
        if not return_stats:
            return out
        B, T, _ = x.size()
        E = scores.size(-1)
        selected = F.one_hot(expert_ids, num_classes=E).view(
            B, T, self.top_k, E)
        counts = selected.sum(dim=(1, 2))
        if self.router_bias is not None:
            return out, (scores.new_zeros(()), counts)
        f = counts.float()*(E/(T*self.top_k))
        probs = scores/scores.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        P = probs.view(B, T, E).mean(dim=1)
        balance_loss = (f*P).sum(dim=-1).mean()
        return out, (balance_loss, counts)


class GPT2MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        dim = config.n_embed
        self.c_fc = nn.Linear(dim, dim*4)
        self.gelu = nn.GELU(approximate="tanh")
        self.c_proj = nn.Linear(4*dim, dim)
        self.c_proj.GPT2_SCALE_INIT = 1

    def forward(self, x):
        return self.c_proj(self.gelu(self.c_fc(x)))


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        normalized = x.float() * torch.rsqrt(x.float().square().mean(dim=-1, keepdim=True)
                                             + self.eps)
        return (normalized * self.weight).to(x.dtype)


class Block(nn.Module):
    def __init__(self, config):
        super().__init__()
        use_gpt2 = config.attention == "gpt2"
        norm = nn.LayerNorm if use_gpt2 else RMSNorm
        self.ln_1 = norm(config.n_embed)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = norm(config.n_embed)
        if config.ffn in ("moe", "moe-shared"):
            if use_gpt2:
                raise ValueError(
                    "MoE requires the modern transformer backbone")
            self.mlp = MoE(config)
        elif config.ffn == "dense":
            self.mlp = GPT2MLP(config) if use_gpt2 else MLP(config)
        else:
            raise ValueError(f"Unknown FFN type: {config.ffn}")

    def forward(self, x, past_kv=None, use_cache=False, dsa_sparse=True, return_aux_loss=False, return_moe_stats=False):
        attn_out, new_cache, aux_loss = self.attn(
            self.ln_1(x), past_kv=past_kv, use_cache=use_cache,
            dsa_sparse=dsa_sparse, return_aux_loss=return_aux_loss)
        x = x + attn_out
        ffn_input = self.ln_2(x)
        moe_stats = None
        if return_moe_stats and isinstance(self.mlp, MoE):
            ffn_out, moe_stats = self.mlp(ffn_input, return_stats=True)
        else:
            ffn_out = self.mlp(ffn_input)
        return x+ffn_out, new_cache, aux_loss, moe_stats


@dataclass
class GPTConfig:

    block_size: int = 1024
    vocab_size: int = 50257
    n_layers: int = 12
    n_head: int = 12
    n_embed: int = 768
    attention: str = "mha"
    mla_kv_rank: int = 192
    mla_rope_dim: int = 16
    dsa_index_heads: int = 2
    dsa_index_dim: int = 32
    dsa_topk: int = 128
    ffn: str = "dense"
    moe_balance: str = "aux"


class GPT(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.use_gpt2 = config.attention == "gpt2"
        norm = nn.LayerNorm if self.use_gpt2 else RMSNorm
        self.transformer = nn.ModuleDict()
        self.transformer["wte"] = nn.Embedding(
            config.vocab_size, config.n_embed)
        if self.use_gpt2:
            self.transformer["wpe"] = nn.Embedding(
                config.block_size, config.n_embed)
        self.transformer["h"] = nn.ModuleList([
            Block(config) for _ in range(config.n_layers)
        ])
        self.transformer["ln_f"] = norm(config.n_embed)
        self.lm_head = nn.Linear(config.n_embed, config.vocab_size, bias=False)
        self.transformer.wte.weight = self.lm_head.weight
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            std = 0.02
            if hasattr(module, "GPT2_SCALE_INIT"):
                std *= (2*self.config.n_layers)**-0.5
            torch.nn.init.normal_(module.weight, mean=0.0, std=std)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def static_cache(self, capacity, absorb=True):
        if not 0 < capacity <= self.config.block_size:
            raise ValueError("Invalid cache capacity")
        return [LayerCache(capacity, absorb) for _ in self.transformer.h]

    def forward(self, idx, targets=None, past_kv=None, use_cache=False, dsa_sparse=True,
                return_aux_loss=False, return_moe_stats=False, last_only=False):
        B, T = idx.size()
        n_layers = len(self.transformer.h)
        if past_kv is None:
            past_kv = [None]*n_layers
        else:
            assert len(past_kv) == n_layers

        if isinstance(past_kv[0], LayerCache) and (not use_cache or torch.is_grad_enabled()):
            raise ValueError("Static cache requires use_cache=True and gradients disabled")
        past_lengths = [
            0 if not cache else cache[0].size(-2)
            for cache in past_kv
        ]
        assert len(set(past_lengths)) == 1
        past_len = past_lengths[0]

        assert past_len+T <= self.config.block_size, (f"Cannot forward sequence of length {past_len+T}, "
                                                      f"block size is only {self.config.block_size}")
        x = self.transformer.wte(idx)
        if self.use_gpt2:
            pos = torch.arange(past_len, past_len+T, device=idx.device)
            x += self.transformer.wpe(pos)
        new_past_kv = [] if use_cache else None
        moe_losses, moe_counts = [], []
        aux_loss = x.new_zeros((), dtype=torch.float32)
        for layer_idx, block in enumerate(self.transformer.h):
            x, layer_cache, layer_aux, layer_moe = block(
                x, past_kv=past_kv[layer_idx], use_cache=use_cache, dsa_sparse=dsa_sparse, return_aux_loss=return_aux_loss, return_moe_stats=return_moe_stats,)
            aux_loss += layer_aux
            if layer_moe is not None:
                layer_balance, layer_counts = layer_moe
                moe_losses.append(layer_balance)
                moe_counts.append(layer_counts)
            if use_cache:
                previous = past_kv[layer_idx]
                new_past_kv.append(previous if isinstance(previous, LayerCache) else layer_cache)
        if last_only:
            if targets is not None:
                raise ValueError("last_only requires inference without targets")
            x = x[:, -1:]
        x = self.transformer.ln_f(x)
        logits = self.lm_head(x)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)), targets.view(-1))
        if return_moe_stats:
            balance_loss = torch.stack(moe_losses).mean(
            ) if moe_losses else aux_loss.new_zeros(())
            counts = torch.stack(moe_counts) if moe_counts else None
            return logits, loss, new_past_kv, aux_loss / n_layers, balance_loss, counts
        if return_aux_loss:
            return logits, loss, new_past_kv, aux_loss / n_layers
        return logits, loss, new_past_kv

    def configure_optimizers(self, weight_decay, learning_rate, device):
        param_dict = {pn: p for pn, p in self.named_parameters()}
        param_dict = {pn: p for pn, p in param_dict.items() if p.requires_grad}
        decay_params = [p for n, p in param_dict.items() if p.dim() >= 2]
        nodecay_params = [p for n, p in param_dict.items() if p.dim() < 2]
        optim_groups = [
            {'params': decay_params, 'weight_decay': weight_decay},
            {'params': nodecay_params, 'weight_decay': 0.0}
        ]
        num_decay_params = sum(p.numel() for p in decay_params)
        num_nodecay_params = sum(p.numel() for p in nodecay_params)
        print(
            f"num decayed parameter tensors: {len(decay_params)}, with {num_decay_params:,} parameters")
        print(
            f"num non-decayed parameter tensors: {len(nodecay_params)}, with {num_nodecay_params:,} parameters")
        fused_available = 'fused' in inspect.signature(
            torch.optim.AdamW).parameters
        use_fused = fused_available and str(device).startswith("cuda")
        if master_process:
            print(f"using fused AdamW: {use_fused}")
        optimizer = torch.optim.AdamW(optim_groups, lr=learning_rate, betas=(
            0.9, 0.95), eps=1e-8, fused=use_fused)
        return optimizer


def load_tokens(filename):
    npt = np.load(filename).astype(np.int32)
    ptt = torch.tensor(npt, dtype=torch.long)
    return ptt


class DataLoaderLite:
    def __init__(self, B, T, process_rank, num_processes, split, data_root=None):
        self.B = B
        self.T = T
        self.process_rank = process_rank
        self.num_processes = num_processes
        assert split in {'train', 'val', 'test'}
        data_root = Path(
            data_root) if data_root is not None else PROJECT_DIR / 'wikitext103'
        shards = sorted(data_root.glob(f'*_{split}_*.npy'))
        self.shards = shards
        assert len(shards) > 0, f"no shards found for {split}"
        if master_process:
            print(f"found {len(shards)} shards for {split}")
        self.ends = []
        total = 0
        for path in shards:
            array = np.load(path, mmap_mode='r', allow_pickle=False)
            if array.ndim != 1 or len(array) == 0:
                raise ValueError(f'Invalid token shard: {path}')
            total += len(array)
            self.ends.append(total)
            del array
        self.total_tokens = total
        if total < B*T*num_processes + 1:
            raise ValueError(
                f'{split} has {total} tokens; batch needs at least {B*T*num_processes + 1}')
        self.reset()

    def reset(self):
        self.position = 0
        self.cur_shard = 0
        self.tokens = load_tokens(self.shards[self.cur_shard])

    def _read_tokens(self, start, count):
        parts = []
        while count:
            start %= self.total_tokens
            shard = bisect_right(self.ends, start)
            if shard != self.cur_shard:
                self.cur_shard = shard
                self.tokens = load_tokens(self.shards[shard])
            shard_start = self.ends[shard - 1] if shard else 0
            offset = start - shard_start
            take = min(count, len(self.tokens) - offset)
            parts.append(self.tokens[offset:offset + take])
            start += take
            count -= take
        return parts[0] if len(parts) == 1 else torch.cat(parts)

    def next_batch(self):
        B, T = self.B, self.T
        buf = self._read_tokens(self.position + B*T*self.process_rank, B*T + 1)
        x = (buf[:-1]).view(B, T)
        y = (buf[1:]).view(B, T)
        self.position = (self.position + B*T *
                         self.num_processes) % self.total_tokens
        return x, y


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train the GPT baseline on WikiText-103")
    parser.add_argument(
        "--moe-balance", choices=("aux", "bias"), default="aux")
    parser.add_argument("--moe-bias-update-rate", type=float, default=0.001)
    parser.add_argument("--n-layers", type=int, default=GPTConfig.n_layers)
    parser.add_argument("--n-embed", type=int, default=GPTConfig.n_embed)
    parser.add_argument("--n-head", type=int, default=GPTConfig.n_head)
    parser.add_argument("--ffn", choices=("dense", "moe",
                        "moe-shared"), default="dense")
    parser.add_argument("--moe-balance-weight", type=float, default=0.003)
    parser.add_argument("--data-dir", default=DATA_DIRS["wikitext"],
                        help="Shard directory, relative to the project or absolute")
    parser.add_argument("--batch-size", type=int,
                        default=16, help="Sequences per GPU")
    parser.add_argument("--seq-len", type=int, default=1024)
    parser.add_argument("--total-batch-size", type=int,
                        default=65536, help="Global tokens per optimizer update")
    budget = parser.add_mutually_exclusive_group()
    budget.add_argument("--max-steps", type=int)
    budget.add_argument("--train-tokens", type=int,
                        help="Rounded up to whole optimizer updates")
    parser.add_argument("--max-lr", type=float, default=6e-4)
    parser.add_argument("--warmup-steps", type=int)
    parser.add_argument("--eval-interval", type=int, default=100)
    parser.add_argument("--val-batches", type=int, default=20)
    parser.add_argument("--checkpoint-interval", type=int, default=500)
    parser.add_argument("--keep-last", type=int, default=0)
    parser.add_argument("--save-best", action="store_true")
    parser.add_argument("--output-dir", default="runs/wikitext103",
                        help="Run directory; logs and checkpoints are stored inside")
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--attention", choices=("gpt2",
                        "mha", "mla", "dsa"), default="mha")
    parser.add_argument("--dsa-warmup-steps", type=int, default=200)
    parser.add_argument("--dsa-loss-weight", type=float, default=1.0)
    parser.add_argument("--dsa-topk", type=int, default=128)
    parser.add_argument("--resume", type=str,
                        help="Resume training from a checkpoint.",)
    args = parser.parse_args()
    if args.keep_last < 0:
        parser.error("--keep-last must be nonnegative")
    if args.ffn == "dense" and args.moe_balance == "bias":
        parser.error("--moe-balance bias requires a MoE FFN")
    if not math.isfinite(args.moe_bias_update_rate) or args.moe_bias_update_rate < 0:
        parser.error("--moe-bias-update-rate must be finite and nonnegative")
    if args.ffn != "dense" and args.attention == "gpt2":
        parser.error("MoE requires --attention mha, mla or dsa")
    if not math.isfinite(args.moe_balance_weight) or args.moe_balance_weight < 0:
        parser.error("--moe-balance-weight must be finite and nonnegative")
    if args.total_batch_size <= 0 or (args.train_tokens is not None and args.train_tokens <= 0):
        parser.error("Global batch size and token budget must be positive")
    if args.max_steps is None:
        args.train_tokens = args.train_tokens if args.train_tokens is not None else 300_000_000
        args.max_steps = math.ceil(args.train_tokens / args.total_batch_size)
    if args.warmup_steps is None:
        args.warmup_steps = min(
            args.max_steps - 1, math.ceil(args.max_steps * 0.03))
    if any(value <= 0 for value in (args.batch_size, args.total_batch_size, args.max_steps, args.eval_interval, args.val_batches, args.checkpoint_interval)):
        parser.error("Batch sizes, steps and intervals must be positive")
    if not 1 <= args.seq_len <= 1024 or not 0 <= args.warmup_steps < args.max_steps:
        parser.error(
            "Require 1 <= seq-len <= 1024 and 0 <= warmup-steps < max-steps")
    if args.max_lr <= 0 or (args.train_tokens is not None and args.train_tokens <= 0):
        parser.error("Learning rate and token budget must be positive")
    if args.dsa_warmup_steps < 0 or args.dsa_loss_weight <= 0 or args.dsa_topk <= 0:
        parser.error(
            "Require nonnegative DSA warmup and positive loss weight/topk")
    return args


def collect_rng_states(device, distributed):
    local_state = {
        "cpu_rng_state": torch.get_rng_state(),
        "cuda_rng_state": (
            torch.cuda.get_rng_state(device)
            if torch.device(device).type == "cuda" else None
        ),
    }
    if not distributed:
        return [local_state]

    states = [None] * dist.get_world_size()
    dist.all_gather_object(states, local_state)
    return states


def checkpoint_rng_state(checkpoint, rank, world_size):
    if checkpoint.get("world_size") != world_size:
        raise ValueError(
            "Resume requires the same world_size as the checkpoint.")
    if "rng_states" in checkpoint:
        states = checkpoint["rng_states"]
        if len(states) != world_size:
            raise ValueError(
                "Checkpoint RNG state count does not match world_size.")
        return states[rank]
    if world_size == 1:
        return checkpoint
    raise ValueError("Checkpoint lacks per-rank RNG states for DDP resume.")


master_process = True


def main():
    global master_process
    args = parse_args()
    ddp = int(os.environ.get('RANK', -1)) != -1
    if ddp:
        assert torch.cuda.is_available()
        ddp_rank = int(os.environ['RANK'])
        ddp_local_rank = int(os.environ['LOCAL_RANK'])
        ddp_world_size = int(os.environ['WORLD_SIZE'])
        device = f'cuda:{ddp_local_rank}'
        torch.cuda.set_device(device)
        init_process_group(backend='nccl')
        master_process = ddp_rank == 0
    else:
        ddp_rank = 0
        ddp_local_rank = 0
        ddp_world_size = 1
        master_process = True
        device = "cpu"
        if torch.cuda.is_available():
            device = "cuda"
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device = "mps"
        print(f"using device: {device}")

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(args.seed)

    device_type = "cuda" if device.startswith("cuda") else "cpu"

    total_batch_size = args.total_batch_size
    B = args.batch_size
    T = args.seq_len
    data_root = PROJECT_DIR / args.data_dir
    manifest_path = data_root / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            "Run python wikitext.py first; complete manifest.json is required")
    manifest_sha256 = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    assert total_batch_size % (B*T*ddp_world_size) == 0
    grad_accum_steps = total_batch_size//(B*T*ddp_world_size)
    if master_process:
        print(f"total desired batch size: {total_batch_size}")
        print(f"=> calculated gradient accumulation steps: {grad_accum_steps}")

    train_loader = DataLoaderLite(
        B=B, T=T, process_rank=ddp_rank, num_processes=ddp_world_size, split='train', data_root=data_root)
    val_loader = DataLoaderLite(
        B=B, T=T, process_rank=ddp_rank, num_processes=ddp_world_size, split='val', data_root=data_root)

    torch.set_float32_matmul_precision('high')

    raw_model = GPT(GPTConfig(
        vocab_size=50304,
        attention=args.attention,
        dsa_topk=args.dsa_topk,
        ffn=args.ffn,
        n_layers=args.n_layers,
        n_embed=args.n_embed,
        n_head=args.n_head,
        moe_balance=args.moe_balance
    )).to(device)
    model = raw_model
    if os.environ.get("TORCH_COMPILE_DISABLE") != "1":
        model = torch.compile(model)
    if ddp:
        model = DDP(model, device_ids=[ddp_local_rank],
                    find_unused_parameters=args.ffn != "dense",)

    max_steps = args.max_steps
    max_lr = args.max_lr
    min_lr = max_lr*0.1
    warmup_steps = args.warmup_steps

    def get_lr(it):
        if it < warmup_steps:
            return max_lr*(it+1)/warmup_steps
        if it > max_steps:
            return min_lr
        decay_ratio = (it-warmup_steps)/(max_steps-warmup_steps)
        assert 0 <= decay_ratio <= 1
        coeff = 0.5*(1.0+math.cos(math.pi*decay_ratio))
        return min_lr + coeff*(max_lr-min_lr)

    optimizer = raw_model.configure_optimizers(
        weight_decay=0.1, learning_rate=max_lr, device=device)

    start_step = 0
    best_val = math.inf
    if args.resume:
        checkpoint = torch.load(
            args.resume,
            map_location='cpu',
            weights_only=True,
        )
        rng_state = checkpoint_rng_state(checkpoint, ddp_rank, ddp_world_size)
        saved_args = checkpoint["training_config"]
        resume_keys = (
            "batch_size", "seq_len", "total_batch_size",
            "max_steps", "max_lr", "warmup_steps",
            "dsa_warmup_steps", "dsa_loss_weight",
        )
        for key in resume_keys:
            if getattr(args, key) != saved_args[key]:
                raise ValueError(
                    f"Resume setting differs from checkpoint: {key}")
        saved_manifest = checkpoint.get("manifest_sha256")
        if saved_manifest is None:
            if args.data_dir != saved_args["data_dir"]:
                raise ValueError(
                    "Legacy checkpoint requires the original data_dir.")
        elif saved_manifest != manifest_sha256:
            raise ValueError("Dataset manifest differs from checkpoint.")
        saved_model_config = asdict(GPTConfig(**checkpoint["config"]))
        if asdict(raw_model.config) != saved_model_config:
            raise ValueError("Model config differs from checkpoint.")
        if args.ffn != "dense":
            balance_key = (
                "moe_bias_update_rate" if args.moe_balance == "bias"
                else "moe_balance_weight")

            if getattr(args, balance_key) != saved_args.get(balance_key):
                raise ValueError(
                    f"Resume setting differs from checkpoint: {balance_key}")
        best_val = checkpoint.get("best_val", math.inf)
        start_step = checkpoint["completed_steps"]
        if not 0 <= start_step < max_steps:
            raise ValueError(
                "Checkpoint has no remaining updates in this training plan.")
        cuda_rng_state = rng_state["cuda_rng_state"]
        if (cuda_rng_state is not None) != (device_type == "cuda"):
            raise ValueError(
                "Use the same device type as the original training run.")
        raw_model.load_state_dict(checkpoint["model"], strict=True)
        optimizer.load_state_dict(checkpoint["optimizer"])
        train_loader.position = checkpoint["train_position"]
        torch.set_rng_state(rng_state["cpu_rng_state"])
        if cuda_rng_state is not None:
            torch.cuda.set_rng_state(cuda_rng_state, device=device)
        if master_process:
            print(
                f"Resuming at step {start_step}, train position {train_loader.position}")
        del checkpoint, rng_state

    run_dir = PROJECT_DIR / args.output_dir
    log_dir = run_dir / "log"
    checkpoints_dir = run_dir / "checkpoints"
    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(checkpoints_dir, exist_ok=True)
    log_file = log_dir / "log.txt"
    metrics_file = log_dir / "metrics.jsonl"
    if master_process:
        (run_dir / "training_config.json").write_text(json.dumps(vars(args),
                                                                 indent=2), encoding="utf-8")
        print(
            f"dataset: {data_root.name}; train tokens: {train_loader.total_tokens:,}; val tokens: {val_loader.total_tokens:,}")
        print(
            f"planned updates: {max_steps}; planned training tokens: {max_steps * total_batch_size:,}")
        print(f"Output: {run_dir.resolve()} ({shutil.disk_usage(run_dir).free / 2**30:.1f} GiB free)")
        if args.resume and metrics_file.exists():
            records = metrics_file.read_text(encoding="utf-8").splitlines()
            records = [line for line in records if json.loads(line)["completed_steps"] <= start_step]
            metrics_file.write_text("".join(line + "\n" for line in records), encoding="utf-8")
        else:
            metrics_file.write_text("", encoding="utf-8")
        log_path = log_file
        if args.resume and log_path.is_file():
            lines = log_path.read_text(
                encoding="utf-8").splitlines(keepends=True)
            log_path.write_text(
                "".join(line for line in lines if line.strip()
                        and int(line.split()[0]) < start_step),
                encoding="utf-8",
            )
        else:
            log_path.write_text("", encoding="utf-8")

    for step in range(start_step, max_steps):
        t0 = time.time()
        val_loss = None
        last_step = (step == max_steps-1)
        dsa_sparse = step >= args.dsa_warmup_steps
        if step % args.eval_interval == 0 or last_step:
            model.eval()
            val_loader.reset()
            with torch.no_grad():
                val_loss_accum = 0.0
                val_loss_steps = min(
                    args.val_batches, val_loader.total_tokens // (B*T*ddp_world_size))
                for _ in range(val_loss_steps):
                    x, y = val_loader.next_batch()
                    x, y = x.to(device), y.to(device)
                    with torch.autocast(device_type=device_type, dtype=torch.bfloat16):
                        logits, loss, _ = model(x, y, dsa_sparse=dsa_sparse)
                    loss = loss/val_loss_steps
                    val_loss_accum += loss.detach()
            if ddp:
                dist.all_reduce(val_loss_accum, op=dist.ReduceOp.AVG)
            if master_process:
                val_loss = val_loss_accum.item()
                if args.save_best and val_loss < best_val:
                    best_val = val_loss
                    atomic_save(inference_state(raw_model, args, manifest_sha256, step, val_loss),
                                checkpoints_dir / "best.pt")
                print(f"validation loss: {val_loss_accum.item():.4f}")
                with open(log_file, "a") as f:
                    f.write(f"{step} val {val_loss_accum.item():.4f}\n")

        model.train()
        optimizer.zero_grad()
        loss_accum = 0.0
        index_loss_accum = torch.zeros((), device=device)
        moe_loss_accum = torch.zeros((), device=device)
        moe_counts_accum = None
        moe_seq_load_accum = torch.zeros((), device=device)
        for micro_step in range(grad_accum_steps):
            x, y = train_loader.next_batch()
            x, y = x.to(device), y.to(device)
            if ddp:
                model.require_backward_grad_sync = (
                    micro_step == grad_accum_steps-1)
            with torch.autocast(device_type=device_type, dtype=torch.bfloat16):
                _, ce_loss, _, index_loss, moe_loss, counts = model(
                    x, y, dsa_sparse=dsa_sparse, return_aux_loss=True, return_moe_stats=True,)
                total_loss = ce_loss+args.dsa_loss_weight * \
                    index_loss+args.moe_balance_weight*moe_loss
            if counts is not None:
                moe_loss_accum += moe_loss.detach()/grad_accum_steps
                seq_loads = counts.float()
                seq_ratios = seq_loads.amax(dim=-1)/seq_loads.mean(dim=-1)
                moe_seq_load_accum += seq_ratios.mean()/grad_accum_steps
                counts = counts.sum(dim=1)
                if moe_counts_accum is None:
                    moe_counts_accum = torch.zeros_like(counts)
                moe_counts_accum += counts
            loss_accum += ce_loss.detach()/grad_accum_steps
            index_loss_accum += index_loss.detach()/grad_accum_steps
            (total_loss / grad_accum_steps).backward()
        if ddp:
            dist.all_reduce(loss_accum, op=dist.ReduceOp.AVG)
            dist.all_reduce(index_loss_accum, op=dist.ReduceOp.AVG)
            if moe_counts_accum is not None:
                dist.all_reduce(moe_loss_accum, op=dist.ReduceOp.AVG)
                dist.all_reduce(moe_counts_accum, op=dist.ReduceOp.SUM)
                dist.all_reduce(moe_seq_load_accum, op=dist.ReduceOp.AVG)
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        lr = get_lr(step)
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr
        optimizer.step()
        if args.moe_balance == "bias":
            for block, layer_counts in zip(
                raw_model.transformer.h, moe_counts_accum, strict=True
            ):
                block.mlp.update_router_bias(
                    layer_counts, args.moe_bias_update_rate)
        if device_type == "cuda":
            torch.cuda.synchronize()
        t1 = time.time()
        dt = t1 - t0
        tokens_processed = train_loader.B * \
            train_loader.T * grad_accum_steps * ddp_world_size
        tokens_per_sec = tokens_processed / dt
        if master_process:
            print(f"step {step:5d} | loss: {loss_accum.item():.6f} | lr {lr:.4e} | norm: {norm:.4f} | dt: {dt*1000:.2f}ms | tok/sec: {tokens_per_sec:.2f} | index_kl: {index_loss_accum.item():.6f}")
            record = dict(completed_steps=step+1, trained_tokens=(step+1)*total_batch_size,
                          train_loss=loss_accum.item(), lr=lr, grad_norm=norm.item(),
                          index_kl=index_loss_accum.item(), step_seconds=dt, tokens_per_second=tokens_per_sec,
                          peak_allocated_bytes=torch.cuda.max_memory_allocated(device) if device_type == "cuda" else 0)
            if val_loss is not None:
                record.update(val_loss=val_loss, val_completed_steps=step)
            with open(log_file, "a") as f:
                f.write(f"{step} train {loss_accum.item():.6f}\n")
                f.write(f"{step} index_kl {index_loss_accum.item():.6f}\n")
                f.write(f"{step} step_seconds {dt:.6f}\n")
                if moe_counts_accum is not None:
                    loads = moe_counts_accum.float()
                    ratios = loads.amax(dim=-1)/loads.mean(dim=-1)
                    f.write(f"{step} moe_aux {moe_loss_accum.item():.6f}\n")
                    f.write(f"{step} moe_max_load {ratios.max().item():.6f}\n")
                    f.write(
                        f"{step} moe_seq_load {moe_seq_load_accum.item():.6f}\n")

                    record.update(moe_aux=moe_loss_accum.item(), moe_max_load=ratios.max().item(),
                                  moe_seq_load=moe_seq_load_accum.item())
            with metrics_file.open("a", encoding="utf-8") as file:
                file.write(json.dumps(record, allow_nan=False) + "\n")

        if (step + 1) % args.checkpoint_interval == 0 or last_step:
            rng_states = collect_rng_states(device, ddp)
            if master_process:
                checkpoints_path = checkpoints_dir / f"model_{step + 1:05d}.pt"
                checkpoint = {
                    'best_val': best_val,
                    'model': raw_model.state_dict(),
                    'config': asdict(raw_model.config),
                    'step': step,
                    'completed_steps': step + 1,
                    'training_config': vars(args),
                    'trained_tokens': (step + 1) * total_batch_size,
                    'optimizer': optimizer.state_dict(),
                    'train_position': train_loader.position,
                    'manifest_sha256': manifest_sha256,
                    'rng_states': rng_states,
                    'world_size': ddp_world_size,
                }
                atomic_save(checkpoint, checkpoints_path)
                if args.keep_last:
                    prune_checkpoints(checkpoints_dir, args.keep_last, step+1)
                print(f"saved checkpoint: {checkpoints_path}")

    if device_type == "cuda":
        peak_bytes = torch.tensor(
            torch.cuda.max_memory_allocated(device), device=device)
        if ddp:
            dist.all_reduce(peak_bytes, op=dist.ReduceOp.MAX)
        if master_process:
            print(f"peak_cuda_allocated_bytes={peak_bytes.item()}")

    if ddp:
        destroy_process_group()


if __name__ == "__main__":
    main()
