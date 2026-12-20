import argparse
import json
import math
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from GPT import MoE, load_tokens
from kv_cache import stable_topk
from predict import load_checkpoint_model


def parameters(module):
    return sum(p.numel() for p in module.parameters()) if module is not None else 0


@torch.inference_mode()
def analyze(model, tokens):
    total = parameters(model)
    active = total
    ffn_weights = router = shared = 0
    routing = []
    selection = []
    x = model.transformer.wte(tokens)
    if model.use_gpt2:
        x = x + model.transformer.wpe(torch.arange(x.size(1), device=x.device))
    for block in model.transformer.h:
        attn = block.attn
        z = block.ln_1(x)
        if attn.use_dsa:
            q, k, _, _ = attn._mla_qkv(z, None, 0, False)
            scores = attn.indexer(z)[0][:, -1]
            top = min(attn.topk, x.size(1))
            ids = stable_topk(scores, top)
            logits = (q[:, :, -1:] @ k.transpose(-2, -1)) * attn.head_dim**-0.5
            teacher = logits.softmax(-1).mean(1).squeeze(1)
            mask = torch.zeros_like(teacher).scatter_(1, ids, 1)
            selection.append(dict(mass=(mask*teacher).sum(-1).mean().item(),
                                  recall=mask.gather(1, teacher.topk(top).indices).mean().item(),
                                  fraction=top/x.size(1)))
        x = x + attn(z)[0]
        mlp = block.mlp
        z = block.ln_2(x)
        if isinstance(mlp, MoE):
            ids = mlp.route(z.flatten(0, 1))[1]
            counts = torch.bincount(ids.flatten(), minlength=len(mlp.experts)).float()
            p = counts / counts.sum()
            routing.append(dict(counts=counts.int().tolist(), relative_load=(counts/counts.mean()).tolist(),
                                cv=(counts.std(unbiased=False)/counts.mean()).item(),
                                entropy_bits=-torch.special.xlogy(p, p).sum().item()/math.log(2),
                                under_10pct_mean=(counts < 0.1*counts.mean()).float().mean().item(),
                                bias=None if mlp.router_bias is None else mlp.router_bias.tolist()))
            router += parameters(mlp.router)
            shared += parameters(mlp.shared_expert)
            inactive = (len(mlp.experts)-mlp.top_k)*parameters(mlp.experts[0])
            active -= inactive
            ffn_weights += parameters(mlp) - inactive
        else:
            ffn_weights += sum(p.numel() for p in mlp.parameters() if p.ndim == 2)
        x = x + mlp(z)
    return dict(total_parameters=total, active_parameters=active, router_parameters=router,
                shared_parameters=shared, ffn_linear_flops_per_token=2*ffn_weights,
                windows=tokens.size(0), length=tokens.size(1), routing=routing, selection=selection)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("wikitext103"))
    parser.add_argument("--windows", type=int, default=4)
    parser.add_argument("--length", type=int, default=1024)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True, mmap=True)
    model = load_checkpoint_model(state, device)
    del state
    if args.windows < 1 or not 1 <= args.length <= model.config.block_size:
        parser.error("Invalid window count or context length")
    data = torch.cat([load_tokens(p) for p in sorted(args.data_dir.glob("*_val_*.npy"))])
    tokens = data[:args.windows*args.length].view(args.windows, args.length).to(device)
    report = analyze(model, tokens)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
