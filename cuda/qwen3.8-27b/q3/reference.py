"""Decode the on-disk Q3 format into eager FP32 Torch weights for reference scoring."""

import json
import math

import numpy as np
import torch


class Q3Weights:
    def __init__(self, directory):
        self.layout = json.loads((directory / "layout.json").read_text())
        self.codes = np.memmap(directory / "codes.bin", mode="r", dtype=np.uint32)
        self.scales = np.memmap(directory / "scales.bin", mode="r", dtype=np.float16)
        self.outliers = np.memmap(directory / "outliers.bin", mode="r", dtype=np.uint32)
        self.small = np.memmap(directory / "small.bin", mode="r", dtype=np.uint16)
        self.offsets = torch.arange(32, device="cuda")
        self.levels = torch.tensor([0.2451, 0.756, 1.3439, 2.152], device="cuda")

    def load(self, key):
        entry = self.layout[key]
        count = math.prod(entry["shape"])
        if "bf16_offset" in entry:
            start = entry["bf16_offset"]
            raw = torch.from_numpy(self.small[start : start + count].copy())
            return (
                raw.view(torch.bfloat16)
                .to("cuda", torch.float32)
                .reshape(entry["shape"])
            )
        groups = count // 128
        result = torch.empty((groups, 128), device="cuda", dtype=torch.float32)
        for offset in range(0, groups, 16384):
            n = min(16384, groups - offset)
            begin = entry["group_offset"] + offset
            word = entry["packed_word"] + offset * 12
            words = torch.from_numpy(self.codes[word : word + n * 12].copy()).to(
                "cuda", torch.int64
            )
            bits = (words.view(n, 4, 3, 1) >> self.offsets) & 1
            scales = torch.from_numpy(self.scales[begin : begin + n].copy()).to(
                "cuda", torch.float32
            )
            values = (
                self.levels[bits[:, :, 0] + 2 * bits[:, :, 1]] * scales[:, None, None]
            )
            values = torch.where(bits[:, :, 2].bool(), -values, values).view(n, 128)
            metadata = torch.from_numpy(self.outliers[begin : begin + n].copy()).to(
                "cuda", torch.int64
            )
            exact = (metadata >> 16).to(torch.int16).view(torch.bfloat16).float()
            values[torch.arange(n, device="cuda"), metadata & 127] = exact
            result[offset : offset + n].copy_(values)
        return result.reshape(entry["shape"])
