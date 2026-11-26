"""Load one decoder layer's lossless matrix rows and project three candidate slots together."""

import ctypes
import json
from contextlib import contextmanager

import numpy as np
import torch


class PackedProjections:
    def __init__(self, pack, lib):
        self.layout = json.loads((pack / "layout.json").read_text())
        self.words, self.rows, self.entries = [
            np.memmap(pack / name, mode="r", dtype=np.uint32)
            for name in ("packed.bin", "exrow.bin", "exent.bin")
        ]
        self.kernel = lib.project_slots
        ptr = ctypes.c_void_p
        self.kernel.argtypes = [
            ptr,
            ptr,
            ptr,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_uint,
            ptr,
            ptr,
            ptr,
        ]

    def load(self, key):
        spec = self.layout[key]
        rows, columns = spec["shape"]
        start = spec["packed_word"]
        values = self.words[start : start + rows * columns // 8 * 3]
        pos = spec["exception_row"]
        offsets = self.rows[pos : pos + rows + 1]
        entries = self.entries[int(offsets[0]) : int(offsets[-1])]

        def upload(array):
            return torch.from_numpy(np.array(array, copy=True)).to("cuda")

        packed = [upload(values), upload(offsets - offsets[0]), upload(entries)]

        def forward(x):
            shape = x.shape
            flat = x.reshape(-1, columns)
            if len(flat) != 3:
                raise ValueError("Expected three candidate rows")
            flat = flat.contiguous()
            out = torch.empty((3, rows), dtype=torch.float32, device=x.device)
            status = self.kernel(
                *(t.data_ptr() for t in packed),
                spec["exponent_base"],
                rows,
                columns,
                flat.data_ptr(),
                out.data_ptr(),
                torch.cuda.current_stream().cuda_stream,
            )
            if status:
                raise RuntimeError(f"project_slots returned {status}")
            return out.reshape(*shape[:-1], rows)

        return forward

    @contextmanager
    def layer(self, module, prefix):
        saved = []
        try:
            for name, child in module.named_modules():
                if not isinstance(child, torch.nn.Linear):
                    continue
                project = self.load(prefix + name + ".weight")
                previous = child.forward

                def forward(x, dense=previous, three=project):
                    count = x.numel() // x.shape[-1]
                    if count < 3:
                        return dense(x)
                    flat = x.reshape(count, x.shape[-1])
                    tail = three(flat[-3:])
                    result = torch.cat((dense(flat[:-3]), tail)) if count > 3 else tail
                    return result.reshape(*x.shape[:-1], result.shape[-1])

                saved.append((child, vars(child).get("forward")))
                child.forward = forward
            yield
        finally:
            for child, previous in saved:
                if previous is None:
                    del child.forward
                else:
                    child.forward = previous
