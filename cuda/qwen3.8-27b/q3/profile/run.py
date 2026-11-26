import sys, ctypes, json, time
from pathlib import Path
import torch

C = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(C))
from runner import Qwen

d = Path(sys.argv[1]).resolve()
p = Path(sys.argv[2]).resolve()
rows = [json.loads(l) for l in (d / "q3-mtp.jsonl").read_text().splitlines()]
q = Qwen(d, native_mtp=True, three_bit=True)
lib = ctypes.CDLL(str(p))
lib.run_turn.argtypes = q.lib.run_turn.argtypes
for k in (0, 17, 35, 55):
    r = rows[k]
    ids = torch.tensor(r["prompt_ids"], device="cuda", dtype=torch.int32)
    for count in (1, 120):
        out = torch.empty(count, dtype=torch.int32, device="cuda")
        stats = torch.zeros(24, dtype=torch.int32, device="cuda")
        t = time.perf_counter()
        rc = lib.run_turn(
            q.bindings.data_ptr(),
            ids.data_ptr(),
            len(ids),
            count,
            1,
            out.data_ptr(),
            stats.data_ptr(),
            q.groups,
            torch.cuda.current_stream().cuda_stream,
        )
        assert rc == 0 and out.tolist() == r["tokens"][:count]
        dur = time.perf_counter() - t
        print(
            json.dumps(
                dict(
                    prompt_index=k,
                    count=count,
                    seconds=dur,
                    passes=stats[0].item(),
                    head_passes=stats[2].item(),
                    ns=stats[8:].view(torch.int64).tolist(),
                )
            ),
            flush=True,
        )
