"""Single-launch, three-slot Gemma 4 31B runner for BF16 and NVFP4 text weights."""

import argparse
import json
import sys
from pathlib import Path

import cupy as cp
import numpy as np

sys.path.append(str(Path(__file__).resolve().parents[1] / "gemma4-e2b"))
from run import MAX_POS, VOCAB, upload
from run import Gemma as E2B


class Gemma31B(E2B):
    def __init__(
        self,
        data,
        groups=None,
        followers=None,
        nvfp4=None,
        assistant=None,
        extra_proposal=None,
        fourth_proposal=None,
    ):
        if extra_proposal not in (None, "history", "assistant") or (
            extra_proposal and nvfp4 is None
        ):
            raise ValueError(
                "Extra proposals require an NVFP4 target and a supported proposer"
            )
        if fourth_proposal is not None and (
            extra_proposal != "assistant"
            or fourth_proposal not in ("history", "assistant")
        ):
            raise ValueError(
                "A fourth proposal requires three assistant proposals first"
            )
        self.slots = (
            3 + int(extra_proposal is not None) + int(fourth_proposal is not None)
        )
        device = cp.cuda.Device().attributes
        if not device["CooperativeLaunch"]:
            raise RuntimeError("Requires cooperative launch")
        sm = device["MultiProcessorCount"]
        self.groups = min(168, sm) if groups is None else groups
        if not 1 <= self.groups <= sm:
            raise ValueError("Use at most one block per SM")
        kernel_name = (
            "kernel-followers.cubin" if followers is not None else "kernel.cubin"
        )
        if nvfp4 is not None:
            if assistant is None or followers is not None:
                raise ValueError(
                    "NVFP4 requires the assistant and the standard follower tables"
                )
            kernel_name = (
                "nvfp4-tiled-"
                + "-".join(p for p in (extra_proposal, fourth_proposal) if p)
                + ".cubin"
                if extra_proposal
                else "nvfp4-tiled.cubin"
            )
        self.kernel = cp.RawModule(
            path=str(data / kernel_name), enable_cooperative_groups=True
        ).get_function("lithos_forward")
        if nvfp4 is None:
            self.bind_lossless(data)
        else:
            from nvfp4 import bind_nvfp4

            bind_nvfp4(self, nvfp4)
        self.next4, self.pairs, self.policy = [
            upload(data / "guess" / name, np.uint32)
            for name in ("next4.bin", "ctx.bin", "policy.bin")
        ]
        if [v.size for v in (self.next4, self.pairs, self.policy)] != [
            4 * VOCAB,
            4 * (1 << 23),
            343,
        ]:
            raise ValueError("Unexpected follower tables")
        if followers is not None:
            self.next4, self.pairs = self.follower_overlay(followers)
        self.kv = cp.empty(2 * 60 * MAX_POS * 4096, cp.uint32)
        self.exchange = cp.empty(2 * self.slots * (21504 + self.groups), cp.uint32)
        self.scratch = cp.empty(
            self.slots * (self.groups * (2 * 5376 + 32 * 512) + 2 * 60 * 4096),
            cp.float32,
        )
        self.history = cp.empty(self.groups * (MAX_POS + 8), cp.uint32)

        if assistant is not None:
            from assistant import bind_assistant

            cubin = kernel_name if nvfp4 is not None else "kernel-assistant.cubin"
            bind_assistant(self, assistant, data / cubin)

    def bind_lossless(self, data):
        packed = data / "pack"
        expected_bytes = {
            "packed.bin": 46044020736,
            "norm.bin": 2663032,
            "exrow.bin": 17966700,
            "exent.bin": 15809508,
            "tab.bin": 1021 * 3 * 8,
            "layout.bin": 60 * 24 * 8,
            "globals.bin": 5 * 8,
        }
        for name, size in expected_bytes.items():
            if (packed / name).stat().st_size != size:
                raise ValueError(f"Unexpected 31B binding size for {name}")
        norms = upload(packed / "norm.bin", np.uint16)
        self.weights = [norms, norms]
        self.layout = upload(packed / "layout.bin", np.uint64)
        self.globals = upload(packed / "globals.bin", np.uint64)
        self.pack = [
            upload(packed / name, t)
            for name, t in (
                ("packed.bin", np.uint32),
                ("tab.bin", np.uint64),
                ("exrow.bin", np.uint32),
                ("exent.bin", np.uint32),
            )
        ]

    def follower_overlay(self, followers):
        context = upload(followers / "ctx.bin", np.uint32)
        singles = upload(followers / "next4.bin", np.uint32)
        if (
            context.size != 4 * (1 << 23)
            or singles.size != 4 * VOCAB
            or self.pairs.size != context.size
        ):
            raise ValueError("Unexpected sizes for the follower tables")
        return singles, cp.concatenate((context, self.pairs))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("ids", type=int, nargs="+")
    parser.add_argument("--count", type=int, default=1)
    parser.add_argument("--no-guess", action="store_true")
    parser.add_argument(
        "--followers", type=Path, help="Use the 31B follower tables and overlay kernel"
    )
    parser.add_argument(
        "--assistant",
        type=Path,
        help="Use Google's BF16 31B assistant safetensors checkpoint",
    )
    parser.add_argument(
        "--nvfp4",
        type=Path,
        help="Compressed-tensors NVFP4 checkpoint, used with --assistant",
    )
    parser.add_argument("--extra-proposal", choices=["history", "assistant"])
    parser.add_argument(
        "--fourth-proposal",
        choices=["history", "assistant"],
        help="Extend a three-assistant chain with one more proposal",
    )
    args = parser.parse_args()
    model = Gemma31B(
        args.data.resolve(),
        followers=args.followers,
        nvfp4=args.nvfp4,
        assistant=args.assistant,
        extra_proposal=args.extra_proposal,
        fourth_proposal=args.fourth_proposal,
    )
    print(json.dumps(model.run(args.ids, args.count, not args.no_guess)))
