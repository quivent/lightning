# Reproduce the three-proposal Gemma target run

This directory contains the experimental CUDA kernel measured on one RTX 5090. The target is Gemma 4 31B NVFP4. All three proposals come from the same BF16 assistant used in the baseline. This build specializes the four-position verifier and was tested with the runner’s default 168 cooperative blocks on that card. The residual owner logic requires at least four blocks. Use the general kernel for other verifier widths.

From the repository root, set `D` to the prepared NVFP4 data directory containing `google/model.safetensors`, `assistant/model.safetensors` and `guess/`. Use the Lightning CuPy environment and select the assigned 5090 by UUID in `CUDA_VISIBLE_DEVICES`. [Checkpoint preparation and baseline commands](../../README.md#nvfp4-target-with-googles-assistant-on-rtx-5090)

```bash
Q=cuda/gemma4-e2b
L=cuda/gemma4-31b
X="$L/experiments/target-lookahead"
R=$(mktemp -d)
for name in google assistant guess; do ln -s "$(realpath "$D/$name")" "$R/$name"; done
gzip -dc "$X/nvfp4-tiled-assistant.cubin.gz" > "$R/nvfp4-tiled-assistant.cubin"
suite=(--include-prompts "$Q/receipts/holdout.json" --include-prompts "$Q/receipts/confirmation.json" --include-prompts "$L/receipts/extended.json")
python "$Q/compare.py" lithos "$R" "$R/run.jsonl" --model 31b --rounds 1 \
  --assistant-dir "$R/assistant" --nvfp4 "$R/google/model.safetensors" \
  --extra-proposal assistant "${suite[@]}"
python "$L/check.py" "$R" "$R/run.jsonl" --nvfp4 "$R/google/model.safetensors" \
  --extra-proposal assistant "${suite[@]}" > "$R/verify.jsonl"
```

To rebuild, run `"$X/build.sh" "$R/rebuilt.cubin"`. The archived, uncompressed benchmark cubin has SHA-256 `5ca39f1a75e6bb8f83101adf5095e5fce916e627860d8c1354105965d21caa52`. Rebuilding the checked-in sources with CUDA 13.2.86 yielded identical kernel instructions (310,272 bytes). The only differing ELF section was the string table.

## Where to resume

First replay this specific cubin with guessing disabled using the command above, including both KV boundary cases. Before the rig handoff, all 6,720 benchmark output IDs were compared with the existing independent target-only receipt. A new boundary replay on this cubin is still pending.

The main kernel already supports two, three and four proposals. Port register ownership and next-projection prefetch to it, preserving its fallback for fewer blocks than verifier positions. Measure each width separately. At four learned proposals the previous Lightning kernel reached 206.66 decode tok/s and vLLM reached 213.59. [Measurements and trial sources](../../RESULTS.md#target-residuals-in-registers-and-next-projection-prefetch)
