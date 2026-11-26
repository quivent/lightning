"""Run Qwen3.8-27B greedy decoding in one cooperative CUDA kernel per request."""

import argparse
import ctypes
import json
import time
from pathlib import Path

import numpy as np
import torch


class Qwen:
    def __init__(self, data, groups=None, native_mtp=False, three_bit=False):
        self.data = data
        self.groups = groups or min(
            160, torch.cuda.get_device_properties(0).multi_processor_count
        )
        if (
            not 1
            <= self.groups
            <= torch.cuda.get_device_properties(0).multi_processor_count
        ):
            raise ValueError("Invalid grid size")
        pack = data / ("q3-pack" if three_bit else "pack")
        spec = json.loads((pack / "layout.json").read_text())
        mat = np.zeros((642, 3), np.uint64)
        small = np.zeros((64, 9), np.uint64)

        def matrix(slot, key):
            r = spec[key]
            if "group_offset" in r:
                mat[slot] = r["packed_word"], r["group_offset"], 0
            else:
                mat[slot] = r["packed_word"], r["exception_row"], r["exponent_base"]

        for l in range(64):
            prefix = f"model.language_model.layers.{l}."
            roles = [
                "mlp.gate_proj.weight",
                "mlp.up_proj.weight",
                "mlp.down_proj.weight",
            ]
            if l % 4 == 3:
                roles += [
                    "self_attn.q_proj.weight",
                    None,
                    None,
                    None,
                    "self_attn.o_proj.weight",
                    "self_attn.k_proj.weight",
                    "self_attn.v_proj.weight",
                ]
                norms = [
                    "input_layernorm.weight",
                    "post_attention_layernorm.weight",
                    None,
                    None,
                    None,
                    None,
                    "self_attn.q_norm.weight",
                    "self_attn.k_norm.weight",
                ]
            else:
                roles += [
                    "linear_attn." + s
                    for s in (
                        "in_proj_qkv.weight",
                        "in_proj_z.weight",
                        "in_proj_b.weight",
                        "in_proj_a.weight",
                        "out_proj.weight",
                    )
                ]
                norms = [
                    "input_layernorm.weight",
                    "post_attention_layernorm.weight",
                ] + [
                    "linear_attn." + s
                    for s in ("conv1d.weight", "dt_bias", "A_log", "norm.weight")
                ]
            for i, k in enumerate(roles):
                if k:
                    matrix(l * 10 + i, prefix + k)
            for i, k in enumerate(norms):
                if k:
                    small[l, i] = spec[prefix + k]["bf16_offset"]
        matrix(640, "model.language_model.embed_tokens.weight")
        matrix(641, "lm_head.weight")
        sm = np.append(
            small.reshape(-1),
            np.uint64(spec["model.language_model.norm.weight"]["bf16_offset"]),
        )

        def upload(file, dtype):
            return torch.from_numpy(np.memmap(file, mode="c", dtype=dtype)).to("cuda")

        def empty(n):
            return torch.empty(n, device="cuda", dtype=torch.float32)

        files = (
            (
                ("codes.bin", np.uint32),
                ("scales.bin", np.uint16),
                ("outliers.bin", np.uint32),
            )
            if three_bit
            else (
                ("packed.bin", np.uint32),
                ("exrow.bin", np.uint32),
                ("exent.bin", np.uint32),
            )
        )
        self.buffers = [upload(pack / name, dtype) for name, dtype in files]
        self.buffers += [
            torch.from_numpy(mat).cuda(),
            torch.from_numpy(sm).cuda(),
            upload(pack / "small.bin", np.uint16),
            empty(self.groups * 2 * 3 * 5120),
            empty(3 * 3 * 17408),
            empty(4 * 48 * 48 * 128 * 128),
            empty(4 * 48 * 3 * 10240),
            empty((16 + int(native_mtp)) * 2 * 2050 * 1024),
            empty(self.groups * 2054),
            upload(data / "qwen-followers/ctx.bin", np.uint32),
            upload(data / "qwen-followers/next4.bin", np.uint32),
        ]
        if native_mtp:
            mp = data / "mtp-pack"
            spec = json.loads((mp / "layout.json").read_text())
            mat = np.zeros((11, 3), np.uint64)
            for i, k in enumerate(
                [
                    "mlp.gate_proj.weight",
                    "mlp.up_proj.weight",
                    "mlp.down_proj.weight",
                    "self_attn.q_proj.weight",
                    None,
                    None,
                    None,
                    "self_attn.o_proj.weight",
                    "self_attn.k_proj.weight",
                    "self_attn.v_proj.weight",
                ]
            ):
                if k:
                    matrix(i, "mtp.layers.0." + k)
            matrix(10, "mtp.fc.weight")
            norms = np.zeros(12, np.uint64)
            for i, k in [
                (0, "layers.0.input_layernorm.weight"),
                (1, "layers.0.post_attention_layernorm.weight"),
                (6, "layers.0.self_attn.q_norm.weight"),
                (7, "layers.0.self_attn.k_norm.weight"),
                (9, "pre_fc_norm_hidden.weight"),
                (10, "pre_fc_norm_embedding.weight"),
                (11, "norm.weight"),
            ]:
                norms[i] = spec["mtp." + k]["bf16_offset"]
            self.buffers += [
                upload(mp / name, np.uint32)
                for name in ("packed.bin", "exrow.bin", "exent.bin")
            ]
            self.buffers += [
                torch.from_numpy(mat).cuda(),
                torch.from_numpy(norms).cuda(),
                upload(mp / "small.bin", np.uint16),
                empty(self.groups * 3 * 2 * 5120),
            ]
        self.bindings = torch.tensor(
            [t.data_ptr() for t in self.buffers], device="cuda", dtype=torch.uint64
        )
        kernel_name = (
            ("qwen-q3-mtp.so" if native_mtp else "qwen-q3.so")
            if three_bit
            else ("qwen-mtp.so" if native_mtp else "qwen-turn.so")
        )
        self.lib = ctypes.CDLL(str((data / kernel_name).resolve()))
        ptr = ctypes.c_void_p
        u = ctypes.c_uint
        self.lib.run_turn.argtypes = [ptr, ptr, u, u, u, ptr, ptr, u, ptr]
        torch.cuda.synchronize()

    def run(self, ids, count, guessing=True):
        if (
            not ids
            or min(ids) < 0
            or max(ids) >= 248320
            or count < 1
            or len(ids) + count - 1 > 2048
        ):
            raise ValueError(
                "Expected valid Qwen text IDs fitting the 2048-position cache"
            )
        inp = torch.tensor(ids, dtype=torch.int32, device="cuda")
        out = torch.empty(count, dtype=torch.int32, device="cuda")
        stats = torch.zeros(8, dtype=torch.int32, device="cuda")
        status = self.lib.run_turn(
            self.bindings.data_ptr(),
            inp.data_ptr(),
            len(ids),
            count,
            int(guessing),
            out.data_ptr(),
            stats.data_ptr(),
            self.groups,
            torch.cuda.current_stream().cuda_stream,
        )
        if status:
            raise RuntimeError(f"CUDA cooperative launch returned {status}")
        tokens = out.tolist()
        passes, accepted = stats[:2].tolist()
        if passes + accepted != len(ids) + count - 1:
            raise RuntimeError("Incorrect number of committed positions")
        return tokens, passes, accepted


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("output", type=Path, nargs="?")
    p.add_argument("--rounds", type=int, default=1)
    p.add_argument("--mtp", action="store_true")
    p.add_argument("--three-bit", action="store_true")
    p.add_argument("--ids", nargs="+", type=int, help="Generate from these input IDs")
    p.add_argument("--count", type=int, default=120)
    args = p.parse_args()
    d = args.data.resolve()
    if args.ids:
        model = Qwen(d, native_mtp=args.mtp, three_bit=args.three_bit)
        tokens, passes, accepted = model.run(args.ids, args.count)
        print(json.dumps({"tokens": tokens, "passes": passes, "accepted": accepted}))
        return
    if args.output is None or args.rounds < 1:
        p.error("Benchmarking requires an output file and at least one round")
    rows = [
        json.loads(line)
        for path in [d / "baseline.jsonl", d / "additional.jsonl"]
        for line in path.read_text().splitlines()
    ]
    m = Qwen(d, native_mtp=args.mtp, three_bit=args.three_bit)
    warm = m.run(rows[0]["prompt_ids"], 12)
    plain = m.run(rows[0]["prompt_ids"], 12, False)
    if warm[0] != plain[0]:
        raise ValueError(f"Guess verification failed: {warm[0]} vs {plain[0]}")
    print("First completion", warm, flush=True)
    with args.output.open("x", buffering=1) as out:
        for rep in range(args.rounds):
            for row in rows if rep % 2 == 0 else reversed(rows):
                ids = row["prompt_ids"]
                t = time.perf_counter()
                first = m.run(ids, 1)
                ft = time.perf_counter() - t
                t = time.perf_counter()
                tokens, passes, accepted = m.run(ids, 120)
                full = time.perf_counter() - t
                if tokens[:1] != first[0]:
                    raise RuntimeError("First token mismatch")
                print(
                    json.dumps(
                        {
                            "set": row["set"],
                            "prompt": row["prompt"],
                            "round": rep + 1,
                            "prompt_ids": ids,
                            "tokens": tokens,
                            "first_s": ft,
                            "full_s": full,
                            "passes": passes,
                            "accepted": accepted,
                        }
                    ),
                    file=out,
                )


if __name__ == "__main__":
    main()
