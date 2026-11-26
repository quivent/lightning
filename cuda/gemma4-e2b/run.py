"""Run the cooperative Gemma 4 E2B text kernel on a single CUDA device."""

import argparse
import json
from pathlib import Path

import cupy as cp
import numpy as np

TRIAL = Path(__file__).resolve().parents[2] / "reference/gemma4-e2b"
MAX_POS = 2048
VOCAB = 262144


def upload(path, dtype):
    data = np.memmap(path, mode="r", dtype=dtype)
    out = cp.empty(data.size, dtype=dtype)
    chunk = (32 << 20) // data.itemsize
    for start in range(0, data.size, chunk):
        out[start : start + chunk].set(data[start : start + chunk])
    return out


class Gemma:
    def __init__(self, data, groups=None):
        device = cp.cuda.Device().attributes
        if not device["CooperativeLaunch"]:
            raise RuntimeError("This kernel requires CUDA cooperative launch")
        self.groups = (
            min(128, device["MultiProcessorCount"]) if groups is None else groups
        )
        if not 1 <= self.groups <= device["MultiProcessorCount"]:
            raise ValueError("Use at most one block per SM")
        self.kernel = cp.RawModule(
            path=str(data / "kernel.cubin"), enable_cooperative_groups=True
        ).get_function("lithos_forward")
        fields = list(
            map(
                int,
                (TRIAL / "gemma4_e2b.lion").read_text().removesuffix("⏹").split("›"),
            )
        )
        if fields[:4] != [12, 35, 1536, VOCAB] or len(fields) != 756:
            raise ValueError("Expected Gemma E2B schema-12 cargo")
        shards = [
            data / "model" / f"model-0000{i}-of-00003.safetensors" for i in (1, 2)
        ]
        for path, expected in zip(shards, fields[9:11]):
            with path.open("rb") as f:
                if int.from_bytes(f.read(8), "little") + 8 != expected:
                    raise ValueError(f"Cargo header mismatch for {path}")

        layout = np.zeros((35, 24), np.uint64)
        source = np.asarray(fields[21:], dtype=np.uint64).reshape(35, 21)
        layout[:, :4] = source[:, :4]
        layout[:, 4:21] = (source[:, 4:] + fields[9]) // 2
        global_offsets = [
            (fields[8 + shard] + offset) // 2
            for shard, offset in zip(fields[11:21:2], fields[12:21:2])
        ]
        # The projections and tied embedding live in the packed file. From the
        # first shard the kernel only needs these learned norms and layer scales.
        original = np.memmap(shards[0], mode="r", dtype=np.uint16)
        norms = []
        offset = 0

        def take(start, count):
            nonlocal offset
            start = int(start)
            norms.append(original[start : start + count])
            previous = offset
            offset += count
            return previous

        for row in layout:
            width = int(row[1])
            for role, count in (
                (0, 1536),
                (2, width),
                (4, width),
                (7, 1536),
                (8, 1536),
                (12, 1536),
                (15, 1536),
                (16, 1),
            ):
                row[4 + role] = take(row[4 + role], count)
        global_offsets[4] = take(global_offsets[4], 1536)
        self.weights = [cp.asarray(np.concatenate(norms)), upload(shards[1], np.uint16)]
        self.layout = cp.asarray(layout)
        self.globals = cp.asarray(global_offsets, dtype=cp.uint64)
        self.pack = [
            upload(data / "pack" / name, dtype)
            for name, dtype in [
                ("packed.bin", np.uint32),
                ("tab.bin", np.uint64),
                ("exrow.bin", np.uint32),
                ("exent.bin", np.uint32),
            ]
        ]
        if [x.nbytes for x in self.pack] != [3419226112, 14328, 4850772, 1303284]:
            raise ValueError("Expected the packed tables for the pinned E2B weights")
        self.next4, self.pairs, self.policy = [
            upload(data / "guess" / name, np.uint32)
            for name in ("next4.bin", "ctx.bin", "policy.bin")
        ]
        if [v.size for v in (self.next4, self.pairs, self.policy)] != [
            4 * VOCAB,
            4 * (1 << 23),
            343,
        ]:
            raise ValueError("Unexpected follower table dimensions")
        self.kv = cp.empty(2 * 15 * MAX_POS * 512, cp.uint32)
        self.exchange = cp.empty(2 * 3 * 12288 + 6 * self.groups, cp.uint32)
        self.scratch = cp.zeros(
            self.groups * (3 * 53248 + 2 * 15 * 3 * 512), cp.float32
        )
        self.history = cp.empty(self.groups * (MAX_POS + 8), cp.uint32)

    def run(self, tokens, count, guessing=True, device_timing=False):
        if not tokens or min(tokens) < 0 or max(tokens) >= VOCAB:
            raise ValueError("Expected nonempty Gemma token IDs in vocabulary")
        # The last prompt position predicts the first output token.
        steps = len(tokens) + count - 1
        if not 1 <= count or steps > MAX_POS:
            raise ValueError("Turn must fit the 2048-position KV cache")
        ids = cp.asarray(tokens, dtype=cp.uint32)
        result = cp.empty(steps, cp.uint32)
        stats = cp.zeros(16, cp.uint32)
        u = np.uint32
        args = (
            ids,
            result,
            *self.weights,
            self.layout,
            self.globals,
            self.kv,
            u(steps),
            u(len(tokens)),
            u(self.groups),
            self.exchange,
            self.scratch,
            *self.pack,
            self.next4,
            self.history,
            stats,
            u(guessing),
            self.pairs,
            self.policy,
            *getattr(self, "extra_args", ()),
        )
        start, stop = cp.cuda.Event(), cp.cuda.Event()
        start.record()
        self.kernel((self.groups,), (self.kernel.max_threads_per_block,), args)
        stop.record()
        stop.synchronize()
        turn = {
            "tokens": result[len(tokens) - 1 :].get().tolist(),
            "passes": int(stats[0].get()),
            "accepted": int(stats[1].get()),
            "gpu_ms": cp.cuda.get_elapsed_time(start, stop),
        }
        if device_timing:
            counters = stats.get()
            begin, first, end = map(int, counters[8:14].view(np.uint64))
            if not begin or not begin <= first <= end:
                raise ValueError("Build the timing cubin with -DLIGHTNING_TIMESTAMPS")
            turn["through_first_pass_ms"] = (first - begin) / 1e6
            turn["after_first_pass_ms"] = (end - first) / 1e6
            turn["tokens_after_first_pass"] = count - int(counters[14])
        return turn


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("tokens", nargs="+", type=int)
    parser.add_argument("--count", type=int, default=16)
    parser.add_argument("--groups", type=int)
    parser.add_argument("--no-guess", action="store_true")
    parser.add_argument(
        "--device-timing", action="store_true", help="Read a LIGHTNING_TIMESTAMPS build"
    )
    options = parser.parse_args()
    model = Gemma(options.data.resolve(), options.groups)
    print(
        json.dumps(
            model.run(
                options.tokens,
                options.count,
                not options.no_guess,
                options.device_timing,
            )
        )
    )
