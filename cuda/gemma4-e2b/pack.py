"""Pack the text matvecs in the Metal trial's 12-bit lossless format."""

import argparse
import tempfile
from pathlib import Path

import numpy as np

TRIAL = Path(__file__).resolve().parents[2] / "reference/gemma4-e2b"
CHUNK = 1 << 24


def tables(fields):
    for layer in range(35):
        start = 21 + 21 * layer
        _, width, mid, kv_source = fields[start : start + 4]
        query = 8 * width
        shapes = {
            1: (query, 1536),
            6: (1536, query),
            9: (mid, 1536),
            10: (mid, 1536),
            11: (1536, mid),
            13: (256, 1536),
            14: (1536, 256),
        }
        if layer == kv_source:
            shapes.update({3: (width, 1536), 5: (width, 1536)})
        for role, (rows, columns) in sorted(shapes.items()):
            yield layer * 17 + role, 1, fields[start + 4 + role], rows, columns
    yield 595, fields[15], fields[16], 8960, 1536
    yield 596, fields[11], fields[12], 262144, 1536


def encode(codes):
    f = codes.reshape(-1, 8)
    out = np.empty((len(f), 3), np.uint32)
    out[:, 0] = f[:, 0] | (f[:, 1] << 12) | (f[:, 2] << 24)
    out[:, 1] = (f[:, 2] >> 8) | (f[:, 3] << 4) | (f[:, 4] << 16) | (f[:, 5] << 28)
    out[:, 2] = (f[:, 5] >> 4) | (f[:, 6] << 8) | (f[:, 7] << 20)
    return out


def check_chunk(words, base, offsets, original):
    first, second, third = words.T
    fields = (
        first,
        first >> 12,
        (first >> 24) | (second << 8),
        second >> 4,
        second >> 16,
        (second >> 28) | (third << 4),
        third >> 8,
        third >> 20,
    )
    decoded = np.empty(len(original), np.uint16)
    for i, bits in enumerate(fields):
        decoded[i::8] = ((bits & 2048) << 4) | ((base << 7) + (bits & 2047))
    decoded[offsets] = original[offsets]
    if not np.array_equal(decoded, original):
        raise RuntimeError("BF16 weight changed during pack/unpack")


def pack(data, output):
    f = list(
        map(int, (TRIAL / "gemma4_e2b.lion").read_text().removesuffix("⏹").split("›"))
    )
    shards = []
    for i in (1, 2):
        file = data / "model" / f"model-0000{i}-of-00003.safetensors"
        with file.open("rb") as handle:
            if int.from_bytes(handle.read(8), "little") + 8 != f[8 + i]:
                raise ValueError(f"Weight header disagrees with Lion in {file}")
        shards.append(np.memmap(file, np.uint8, mode="r"))
    descriptors = np.zeros((597, 3), np.uint64)
    total = 0
    with (
        (output / "packed.bin").open("wb") as pk,
        (output / "exrow.bin").open("wb") as xr,
        (output / "exent.bin").open("wb") as xe,
    ):
        for slot, shard, offset, rows, cols in tables(f):
            original = np.frombuffer(
                shards[shard - 1], np.uint16, rows * cols, f[8 + shard] + offset
            )
            counts = np.zeros(256, np.int64)
            for start in range(0, len(original), CHUNK):
                x = original[start : start + CHUNK]
                counts += np.bincount((x >> 7) & 255, minlength=256)
            base = int(
                np.convolve(counts, np.ones(16, np.int64), mode="valid").argmax()
            )
            descriptors[slot] = pk.tell() // 4, xr.tell() // 4, base
            row_counts = np.zeros(rows, np.int64)
            first_exception = xe.tell() // 4
            for start in range(0, len(original), CHUNK):
                x = original[start : start + CHUNK].astype(np.uint32)
                exponent = (x >> 7) & 255
                good = (exponent >= base) & (exponent < base + 16)
                codes = np.where(
                    good, ((x >> 15) << 11) | ((exponent - base) << 7) | (x & 127), 0
                )
                words = encode(codes)
                bad = np.flatnonzero(~good)
                check_chunk(words, base, bad, x)
                words.tofile(pk)
                positions = start + bad
                row_counts += np.bincount(positions // cols, minlength=rows)
                entries = (positions % cols).astype(np.uint32) | (x[bad] << 16)
                entries.tofile(xe)
            (first_exception + np.r_[0, np.cumsum(row_counts)]).astype(
                np.uint32
            ).tofile(xr)
            total += rows * cols
        pk.write(bytes((-pk.tell()) % 16384 + 16384))
    descriptors.tofile(output / "tab.bin")
    print(f"Packed {total:,} BF16 weights")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    args = parser.parse_args()
    dest = args.data / "pack"
    if dest.exists():
        parser.error(f"{dest} already exists")
    with tempfile.TemporaryDirectory(dir=args.data) as work:
        staging = Path(work) / "pack"
        staging.mkdir()
        pack(args.data, staging)
        staging.rename(dest)
