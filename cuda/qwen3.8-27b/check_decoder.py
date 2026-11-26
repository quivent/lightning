"""Replay sibling and chained three-token inputs through the full FP32 Qwen text decoder."""

import argparse
import ctypes
import json
from contextlib import nullcontext
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open
from transformers import AutoConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import (
    Qwen3_5DecoderLayer,
    Qwen3_5RMSNorm,
    Qwen3_5TextRotaryEmbedding,
    l2norm,
    torch_recurrent_gated_delta_rule,
)


def attention(layer, hidden, rotary, chain):
    length = hidden.shape[0]
    pos = torch.arange(length, device=hidden.device)
    mask = torch.full((length, length), -torch.inf, device=hidden.device).triu_(1)
    if not chain:
        pos[-1] = pos[-2]
        mask[-1, -2] = -torch.inf
    embeds = rotary(hidden[None], pos[None, None])
    return layer(
        hidden[None], attention_mask=mask[None, None], position_embeddings=embeds
    )[0]


def gated(layer, hidden, lib, stream, chain):
    normalized = layer.input_layernorm(hidden)
    gdn = layer.linear_attn
    raw = gdn.in_proj_qkv(normalized).contiguous()
    prefix = len(raw) - 3
    raw_slots = raw[-3:]
    history = F.pad(raw[:prefix], (0, 0, max(0, 3 - prefix), 0))[-3:].contiguous()
    mixed = torch.empty_like(raw_slots)
    status = lib.convolve_slots(
        history.data_ptr(),
        raw_slots.data_ptr(),
        gdn.conv1d.weight.data_ptr(),
        int(chain),
        mixed.data_ptr(),
        stream,
    )
    if status:
        raise RuntimeError(f"convolve_slots returned {status}")
    q, k, v = [
        a.reshape(3, -1, 128).contiguous()
        for a in mixed.split([2048, 2048, 6144], dim=1)
    ]
    q, k = l2norm(q) / 128**0.5, l2norm(k)
    betas = gdn.in_proj_b(normalized).sigmoid()
    log_decay = -gdn.A_log.exp() * F.softplus(gdn.in_proj_a(normalized) + gdn.dt_bias)
    beta, decay = betas[-3:], log_decay[-3:].exp()
    initial = torch.zeros(48, 128, 128, device=hidden.device)
    if prefix:
        conv = F.silu(gdn.conv1d(raw[:prefix].T[None])[0, :, :prefix].T)
        pq, pk, pv = [
            a.reshape(1, prefix, -1, 128) for a in conv.split([2048, 2048, 6144], dim=1)
        ]
        prefix_out, state = torch_recurrent_gated_delta_rule(
            pq.repeat_interleave(3, 2),
            pk.repeat_interleave(3, 2),
            pv,
            log_decay[:prefix][None],
            betas[:prefix][None],
            output_final_state=True,
            use_qk_l2norm_in_kernel=True,
        )
        initial = state[0].transpose(-1, -2).contiguous()
    out, deltas = torch.empty_like(v), torch.empty_like(v)
    status = lib.evaluate_slots(
        *(t.data_ptr() for t in [initial, q, k, v, decay, beta]),
        int(chain),
        deltas.data_ptr(),
        out.data_ptr(),
        stream,
    )
    if status:
        raise RuntimeError(f"evaluate_slots returned {status}")
    if prefix:
        out = torch.cat((prefix_out[0], out))
    z = gdn.in_proj_z(normalized).reshape(-1, 128)
    core = gdn.norm(out.reshape(-1, 128), z).reshape(len(hidden), -1)
    hidden = hidden + gdn.out_proj(core)
    return hidden + layer.mlp(layer.post_attention_layernorm(hidden))


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("library", type=Path)
    parser.add_argument("inputs", type=Path)
    parser.add_argument(
        "--prompt", type=int, default=0, help="Benchmark prompt row to use"
    )
    parser.add_argument(
        "--pack", type=Path, help="Use packed CUDA projections for every candidate slot"
    )
    args = parser.parse_args()
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    config = AutoConfig.from_pretrained(args.model).text_config
    config._attn_implementation = "eager"
    lib = ctypes.CDLL(str(args.library.resolve()))
    ptr, integer = ctypes.c_void_p, ctypes.c_int
    lib.convolve_slots.argtypes = [ptr] * 3 + [integer, ptr, ptr]
    lib.evaluate_slots.argtypes = [ptr] * 6 + [integer, ptr, ptr, ptr]
    stream = torch.cuda.current_stream().cuda_stream
    packed = None
    if args.pack:
        from projections import PackedProjections

        packed = PackedProjections(args.pack, lib)
    index = json.loads((args.model / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]

    def load(key, ids=None):
        with safe_open(args.model / index[key], framework="pt") as f:
            value = (
                f.get_tensor(key)
                if ids is None
                else torch.stack([f.get_slice(key)[i : i + 1][0] for i in ids])
            )
        return value.to("cuda", torch.float32)

    records = [json.loads(line) for line in args.inputs.read_text().splitlines()]
    row = records[args.prompt]
    ids = row["prompt_ids"] + row["tokens"][:2]
    if len(set(ids[-3:])) < 3:
        ids[-1] = next(t for t in row["tokens"][2:] if t not in ids[-3:-1])
    language = "model.language_model."
    embed = load(language + "embed_tokens.weight", ids)
    rotary = Qwen3_5TextRotaryEmbedding(config).to("cuda")
    branch = {True: embed.clone(), False: embed.clone()}
    # The reference evaluates each linear path independently with the upstream decoder.
    paths = [tuple(range(len(ids))), (*range(len(ids) - 2), len(ids) - 1)]
    refs = {path: embed[list(path)].clone() for path in paths}
    for i, kind in enumerate(config.layer_types):
        with torch.device("meta"):
            layer = Qwen3_5DecoderLayer(config, i)
        prefix = f"{language}layers.{i}."
        layer.load_state_dict(
            {key[len(prefix) :]: load(key) for key in index if key.startswith(prefix)},
            assign=True,
        )
        layer.eval()
        with packed.layer(layer, prefix) if packed else nullcontext():
            for chain, hidden in branch.items():
                branch[chain] = (
                    gated(layer, hidden, lib, stream, chain)
                    if kind == "linear_attention"
                    else attention(layer, hidden, rotary, chain)
                )
        for path in paths:
            if kind == "linear_attention":
                refs[path] = layer(refs[path][None], position_embeddings=None)[0]
            else:
                refs[path] = attention(layer, refs[path], rotary, True)
        del layer
    norm = Qwen3_5RMSNorm(config.hidden_size, eps=config.rms_norm_eps).to("cuda")
    norm.weight.copy_(load(language + "norm.weight"))
    head = load("lm_head.weight")
    output_head = (
        packed.load("lm_head.weight") if packed else lambda x: F.linear(x, head)
    )
    for chain, states in branch.items():
        expected = refs[paths[0]].clone()
        if not chain:
            expected[-1] = refs[paths[1]][-1]
        logits = output_head(norm(states[-3:]))
        gold = F.linear(norm(expected[-3:]), head)
        got, wanted = logits.argmax(-1).tolist(), gold.argmax(-1).tolist()
        if got != wanted or not torch.isfinite(logits).all():
            raise ValueError(f"Logit mismatch for chain={chain}: {got} vs {wanted}")
        print(
            json.dumps(
                {
                    "packed": bool(packed),
                    "prompt": args.prompt,
                    "chain": chain,
                    "input_ids": ids,
                    "layers": len(config.layer_types),
                    "argmax": got,
                    "eager_argmax": wanted,
                    "max_logit_error": (logits - gold).abs().amax(-1).tolist(),
                }
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
