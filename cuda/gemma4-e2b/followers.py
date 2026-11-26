"""Build stage-8 follower tables from the named corpus files in the CUDA README."""

import argparse
import json
import re
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[2]
TRIAL = ROOT / "reference/gemma4-e2b"


def encode(tokenizer, texts):
    chunks = []
    nbytes = 0
    batch = []

    def flush():
        for seq in tokenizer.encode_batch(batch, add_special_tokens=False):
            chunks.append(np.asarray(seq.ids + [0xFFFFFFFF], np.uint32))
        batch.clear()

    for txt in texts:
        if not txt.strip():
            continue
        batch.append(txt)
        nbytes += len(txt)
        if nbytes > 200000:
            flush()
            nbytes = 0
    if batch:
        flush()
    return np.concatenate(chunks)


def wiki(src, paths, limit):
    count = 0
    for path in paths:
        for batch in pq.ParquetFile(src / path).iter_batches(
            batch_size=1024, columns=["text"]
        ):
            for line in batch[0].to_pylist():
                count += len(line.encode())
                if count > limit:
                    return
                yield re.sub(r" +([.,!?;:])", r"\1", line)


def repo(prose_repo):
    size = 0
    for s in sorted(
        subprocess.check_output(["git", "-C", str(prose_repo), "ls-files", "-z"])
        .decode()
        .strip("\0")
        .split("\0")
    ):
        p = prose_repo / s
        if (
            p.suffix not in (".md", ".txt")
            or not p.is_file()
            or p.stat().st_size > 2_000_000
        ):
            continue
        size += p.stat().st_size
        if size > 40_000_000:
            break
        yield p.read_text(errors="replace")


M32 = np.uint64(0xFFFFFFFF)


def h32(ctx):
    k = len(ctx)
    h = (ctx[0] * np.uint64(0x9E3779B1)) & M32
    h ^= (ctx[1] * np.uint64(0x85EBCA6B)) & M32
    if k == 3:
        h ^= ((ctx[2] * np.uint64(0xC2B2AE35)) & M32) ^ np.uint64(0x27D4EB2F)
    return h


def c14(ctx):
    k = len(ctx)
    g = (
        ctx[0] * np.uint64(0x165667B1)
        + ctx[1] * np.uint64(0xD3A2646C)
        + (ctx[2] * np.uint64(0xFD7046C5) if k == 3 else np.uint64(0))
        + np.uint64(k)
    ) & M32
    return g >> np.uint64(18)


def keys(a, k):
    a = a.astype(np.uint64)
    n = len(a) - k
    ctx = [a[j : j + n] for j in range(k)]
    f = a[k : k + n]
    ok = f != M32
    for c in ctx:
        ok &= c != M32
    key = (h32(ctx) << np.uint64(14)) | c14(ctx) if k > 1 else ctx[0]
    return key[ok], f[ok]


def top(arrs, k, nbest):
    comp = []
    for a, w in arrs:
        key, f = keys(a, k)
        c = (key << np.uint64(18)) | f
        comp.append(np.tile(c, w) if w > 1 else c)
    c = np.concatenate(comp)
    del comp
    c.sort()
    start = np.concatenate([[True], c[1:] != c[:-1]])
    idx = np.nonzero(start)[0]
    cnt = np.diff(np.concatenate([idx, [len(c)]])).astype(np.uint64)
    u = c[idx]
    del c
    key = u >> np.uint64(18)
    fol = u & np.uint64(0x3FFFF)
    g = np.nonzero(np.concatenate([[True], key[1:] != key[:-1]]))[0]
    total = np.add.reduceat(cnt, g)
    out = np.zeros((len(g), nbest), np.uint32)
    pos = np.arange(len(u), dtype=np.uint64)
    for b in range(nbest):
        best = np.maximum.reduceat(
            (cnt << np.uint64(32)) | (np.uint64(0xFFFFFFFF) - pos), g
        )
        bi = (np.uint64(0xFFFFFFFF) - (best & M32)).astype(np.int64)
        has = (best >> np.uint64(32)) > 0
        out[:, b] = np.where(has, fol[bi], out[:, 0] if b else 0)
        cnt[bi] = 0
    return key[g], out, total


def build(arrs, out_dir):
    ntok = sum(len(a) for a, _ in arrs)
    # single tokens: four followers each; a token never seen gets the commonest followers overall
    key, out, total = top(arrs, 1, 4)
    allc = np.bincount(
        np.concatenate([a[a != 0xFFFFFFFF] for a, _ in arrs]), minlength=262144
    )
    common = np.argsort(-allc)[:4].astype(np.uint32)
    n4 = np.tile(common, (262144, 1))
    n4[key.astype(np.int64)] = out
    n4.tofile(out_dir / "next4.bin")
    print("single tokens seen", len(key), flush=True)
    N = 1 << 23
    tab = np.full((N, 4), 0xFFFFFFFF, np.uint32)
    mask = N - 1
    kept = {}
    for k in (2, 3):
        key, out, total = top(arrs, k, 2)
        m = total >= 3
        key = key[m]
        out = out[m]
        kept[k] = int(m.sum())
        place = ((key >> np.uint64(14)) & np.uint64(mask)).astype(np.int64)
        chk = (key & np.uint64(0x3FFF)).astype(np.uint32)
        order = np.argsort(place, kind="stable")
        place = place[order]
        chk = chk[order]
        out = out[order]
        # open addressing, linear probe: place the entries in rounds, each round one step further on
        todo = np.arange(len(place))
        for step in range(32):
            if len(todo) == 0:
                break
            p = (place[todo] + step) & mask
            free = tab[p, 0] == 0xFFFFFFFF
            # of the entries wanting the same free place this round, the first takes it
            first = (
                np.concatenate([[True], p[1:] != p[:-1]])
                if step == 0
                else np.zeros(len(p), bool)
            )
            if step > 0:
                o2 = np.argsort(p, kind="stable")
                ps = p[o2]
                f2 = np.concatenate([[True], ps[1:] != ps[:-1]])
                first[o2] = f2
            take = free & first
            idx = todo[take]
            tab[p[take], 0] = chk[idx]
            tab[p[take], 1] = out[idx, 0]
            tab[p[take], 2] = out[idx, 1]
            tab[p[take], 3] = 0
            todo = todo[~take]
        print(
            "contexts of",
            k,
            "tokens kept",
            kept[k],
            "not placed",
            len(todo),
            flush=True,
        )
    tab.tofile(out_dir / "ctx.bin")
    print("tokens counted", ntok, "filled", int((tab[:, 0] != 0xFFFFFFFF).sum()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--prose-repo", type=Path, default=ROOT)
    args = parser.parse_args()
    src = args.data / "corpus"
    dest = args.data / "guess"
    if dest.exists():
        parser.error(f"{dest} already exists")
    tokenizer = Tokenizer.from_file(str(args.data / "model/tokenizer.json"))
    corpora = [encode(tokenizer, repo(args.prose_repo.resolve()))]
    for name in ("stories", "stories2"):
        corpora.append(
            encode(
                tokenizer,
                (src / f"{name}.txt")
                .read_text(errors="replace")
                .split("<|endoftext|>"),
            )
        )
    corpora.append(
        encode(
            tokenizer, wiki(src, ("wiki2train.parquet", "wiki103test.parquet"), 2**32)
        )
    )
    corpora.append(encode(tokenizer, wiki(src, ("wiki103train.parquet",), 160_000_000)))
    own = [
        json.loads(l)["tokens"] + [0xFFFFFFFF]
        for l in (TRIAL / "receipts/own-texts.jsonl").read_text().splitlines()
    ]
    training = [(a, 1) for a in corpora] + [
        (np.concatenate(own).astype(np.uint32), 500)
    ]
    with tempfile.TemporaryDirectory(dir=args.data) as temp:
        output = Path(temp) / "guess"
        output.mkdir()
        build(training, output)
        policy = np.zeros((7, 7, 7), np.uint32)
        for triple in [
            "141",
            "151",
            "161",
            "241",
            "251",
            "261",
            "362",
            "404",
            "432",
            "434",
            "442",
            "444",
            "452",
            "454",
            "462",
            "464",
            "564",
        ]:
            policy[tuple(map(int, triple))] = 1
        policy.tofile(output / "policy.bin")
        output.rename(dest)
