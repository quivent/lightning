"""Row-wise lossless BF16 packing shared by the dense CUDA decoders."""

import ctypes
import subprocess
from pathlib import Path

import numpy as np


def load_row_codec(dest):
    libpath = dest / "pack_rows.so"
    subprocess.run(
        [
            "c++",
            "-O3",
            "-march=native",
            "-shared",
            "-fPIC",
            str(Path(__file__).with_name("pack_rows.cpp")),
            "-o",
            str(libpath),
        ],
        check=True,
    )
    lib = ctypes.CDLL(str(libpath))
    func = lib.pack_rows
    ptr = ctypes.c_void_p
    func.argtypes = [ptr, ctypes.c_int, ctypes.c_int, ctypes.c_int, ptr, ptr, ptr, ptr]
    verify = lib.verify_rows
    verify.argtypes = [
        ptr,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ptr,
        ptr,
        ptr,
        ctypes.c_uint32,
    ]
    libpath.unlink()
    return func, verify


def write_matrix(a, key, codec, pk, xr, xe):
    func, verify = codec
    sample = a.ravel()[::257]
    counts = np.bincount((sample >> 7) & 255, minlength=256)
    base = int(np.convolve(counts, np.ones(16, dtype=np.int64), "valid").argmax())
    description = pk.tell() // 4, xr.tell() // 4, base
    offsets = [xe.tell() // 4]
    rows, cols = a.shape
    chunk = max(1, (1 << 21) // cols)
    for start in range(0, rows, chunk):
        block = a[start : start + chunk]
        words = np.empty((block.size // 8, 3), np.uint32)
        rc = np.empty(len(block), np.uint32)
        entries = np.empty(block.size, np.uint32)
        written = ctypes.c_uint32()
        func(
            block.ctypes.data,
            len(block),
            cols,
            base,
            words.ctypes.data,
            rc.ctypes.data,
            entries.ctypes.data,
            ctypes.byref(written),
        )
        entries = entries[: written.value]
        if not verify(
            block.ctypes.data,
            len(block),
            cols,
            base,
            words.ctypes.data,
            rc.ctypes.data,
            entries.ctypes.data,
            written.value,
        ):
            raise ValueError(f"Lossless check failed for {key} at row {start}")
        words.tofile(pk)
        entries.tofile(xe)
        offsets.extend((offsets[-1] + np.cumsum(rc, dtype=np.uint64)).tolist())
    np.asarray(offsets, np.uint32).tofile(xr)
    return description
