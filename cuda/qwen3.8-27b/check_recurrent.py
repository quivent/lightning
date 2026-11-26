"""Compare three speculative CUDA slots with Transformers on real first-layer projections."""

import argparse
import ctypes
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open
from transformers.models.qwen3_5.modeling_qwen3_5 import (
    l2norm,
    torch_recurrent_gated_delta_rule,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("library", type=Path)
    parser.add_argument(
        "inputs", type=Path, help="Qwen benchmark JSONL with prompt and output IDs"
    )
    args = parser.parse_args()
    lib = ctypes.CDLL(str(args.library.resolve()))
    ptr, integer = ctypes.c_void_p, ctypes.c_int
    lib.evaluate_slots.argtypes = [ptr] * 6 + [integer, ptr, ptr, ptr]
    lib.commit_slots.argtypes = [ptr] * 4 + [integer, integer, ptr]
    lib.convolve_slots.argtypes = [ptr, ptr, ptr, integer, ptr, ptr]
    lib.commit_convolution.argtypes = [ptr, ptr, integer, integer, ptr]
    stream = torch.cuda.current_stream().cuda_stream
    index = json.loads((args.model / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]

    def load(key, ids=None):
        key = "model.language_model." + key
        with safe_open(args.model / index[key], framework="pt") as shard:
            if ids is None:
                data = shard.get_tensor(key)
            else:
                table = shard.get_slice(key)
                data = torch.stack([table[i : i + 1][0] for i in ids])
        return data.to("cuda", torch.float32)

    def layer(name):
        return load("layers.0.linear_attn." + name)

    row = json.loads(args.inputs.open().readline())
    ids = row["prompt_ids"][:12] + row["tokens"][:3]
    embeddings = load("embed_tokens.weight", ids)
    norm = load("layers.0.input_layernorm.weight")
    eps = json.loads((args.model / "config.json").read_text())["text_config"][
        "rms_norm_eps"
    ]
    x = (
        embeddings
        * torch.rsqrt(embeddings.square().mean(-1, keepdim=True) + eps)
        * (1 + norm)
    )
    raw = F.linear(x, layer("in_proj_qkv.weight"))
    conv = layer("conv1d.weight").squeeze(1)
    beta = F.linear(x, layer("in_proj_b.weight")).sigmoid()
    g = -layer("A_log").exp() * F.softplus(
        F.linear(x, layer("in_proj_a.weight")) + layer("dt_bias")
    )
    decay = g.exp()
    zero = torch.zeros(1, 48, 128, 128, device="cuda")
    prefix = list(range(len(ids) - 3))

    def projections(path):
        window = raw[path[-4:]]
        mixed = F.silu((window.T * conv[:, -len(window) :]).sum(-1))
        q, k, v = mixed.split([2048, 2048, 6144])
        return q.reshape(16, 128), k.reshape(16, 128), v.reshape(48, 128)

    def reference(state, token, q, k, v):
        q, k = [a.repeat_interleave(3, dim=0)[None, None] for a in [q, k]]
        out, after = torch_recurrent_gated_delta_rule(
            q,
            k,
            v[None, None],
            g[token][None, None],
            beta[token][None, None],
            initial_state=state.clone(),
            output_final_state=True,
            use_qk_l2norm_in_kernel=True,
        )
        return out[0, 0], after

    initial = zero
    for i in prefix:
        _, initial = reference(initial, i, *projections(prefix[: i + 1]))

    for chain in (False, True):
        paths = [prefix + [len(prefix)], prefix + [len(prefix), len(prefix) + 1]]
        paths.append((paths[1] if chain else paths[0]) + [len(prefix) + 2])
        q, k, v = [
            torch.stack(col) for col in zip(*(projections(path) for path in paths))
        ]
        states, expected = [], []
        for slot, path in enumerate(paths):
            parent = initial if slot == 0 else states[slot - 1 if chain else 0]
            out, state = reference(parent, path[-1], q[slot], k[slot], v[slot])
            expected.append(out)
            states.append(state)
        raw_slots = raw[-3:].contiguous()
        history = raw[prefix[-3:]].contiguous()
        mixed = torch.empty_like(raw_slots)
        status = lib.convolve_slots(
            history.data_ptr(),
            raw_slots.data_ptr(),
            conv.data_ptr(),
            int(chain),
            mixed.data_ptr(),
            stream,
        )
        if status:
            raise RuntimeError(f"convolve_slots returned {status}")
        mixed_target = torch.cat([q.flatten(1), k.flatten(1), v.flatten(1)], dim=1)
        conv_error = (mixed - mixed_target).abs().max().item()
        torch.testing.assert_close(mixed, mixed_target, atol=2e-5, rtol=1e-4)
        q, k, v = [
            a.reshape(3, -1, 128).contiguous()
            for a in mixed.split([2048, 2048, 6144], dim=1)
        ]
        q, k = l2norm(q).div(128**0.5).contiguous(), l2norm(k).contiguous()
        base = initial[0].transpose(-1, -2).contiguous()
        gates, rates = decay[-3:].contiguous(), beta[-3:].contiguous()
        deltas, outputs = torch.empty_like(v), torch.empty_like(v)
        inputs = [base, q, k, v, gates, rates]
        status = lib.evaluate_slots(
            *(t.data_ptr() for t in inputs),
            int(chain),
            deltas.data_ptr(),
            outputs.data_ptr(),
            stream,
        )
        if status:
            raise RuntimeError(f"evaluate_slots returned {status}")
        target = torch.stack(expected)
        torch.testing.assert_close(outputs, target, atol=2e-5, rtol=1e-4)
        for slot in range(3):
            committed = base.clone()
            status = lib.commit_slots(
                committed.data_ptr(),
                k.data_ptr(),
                gates.data_ptr(),
                deltas.data_ptr(),
                int(chain),
                slot,
                stream,
            )
            if status:
                raise RuntimeError(f"commit_slots returned {status}")
            saved = history.clone()
            status = lib.commit_convolution(
                saved.data_ptr(), raw_slots.data_ptr(), int(chain), slot, stream
            )
            if status:
                raise RuntimeError(f"commit_convolution returned {status}")
            torch.testing.assert_close(saved, raw[paths[slot][-3:]], atol=0, rtol=0)
            packed_target = states[slot][0].transpose(-1, -2)
            torch.testing.assert_close(committed, packed_target, atol=2e-5, rtol=1e-4)
            print(
                json.dumps(
                    {
                        "chain": chain,
                        "accepted_slot": slot,
                        "convolution_max_abs": conv_error,
                        "output_max_abs": (outputs[slot] - target[slot])
                        .abs()
                        .max()
                        .item(),
                        "state_max_abs": (committed - packed_target).abs().max().item(),
                    }
                )
            )
        torch.testing.assert_close(base, initial[0].transpose(-1, -2), atol=0, rtol=0)


if __name__ == "__main__":
    main()
