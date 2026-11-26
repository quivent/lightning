# Three-bit Qwen3.8-27B on the RTX 5090

The encoder reads the original BF16 safetensors from Qwen checkpoint revision `e13a4f0e35203116364e3b3f3f0c82f6ef1afd3c`. It quantizes each row of the 498 two-dimensional text tensors, including the vocabulary embedding and output head. It copies the other 353 text tensors as BF16. The optional native MTP draft uses its own losslessly packed weights.

Each CUDA warp handles 128 consecutive weights. It saves the largest absolute value exactly in BF16 and uses the earliest index to break ties. It estimates the RMS of the remaining 127 values, then alternates nearest-level assignment and least-squares scale fitting four times. After rounding the scale to FP16, it assigns each ordinary weight a sign and one of four magnitudes, 0.2451, 0.756, 1.3439 or 2.152 times that scale. Each group uses 48 bytes of bitplanes, two bytes of scale and four bytes for the outlier and its position. This gives 3.375 bits per matrix weight including metadata. The persistent CUDA kernel reconstructs those weights inside the FP32 projections. [Encoder](encode.cu) · [GPU projections](project.cuh)

The text pack occupies 10.57 GiB including the small tensors and layout. The packer sampled 1,019,904 values across all matrices and verified the BF16 outlier bits. The relative RMS reconstruction error over those sampled weights was 16.93%. The packer samples groups from each matrix's first chunk. The quality evaluation below measures the resulting change in model predictions. [Pack receipt](../receipts/q3-pack.json) · [Pack file hashes](../receipts/q3-pack.sha256)

## Reproduce

Set `Q` to a data directory and `SRC` to the unpacked checkpoint. The timing runner reads `baseline.jsonl`, `additional.jsonl` and `qwen-followers/` from `Q`, as in the BF16 run. Select the intended physical GPU with `CUDA_VISIBLE_DEVICES` before running the commands. Build for the RTX 5090 from the repository root.

```sh
L=cuda/qwen3.8-27b
nvcc -O3 -arch=sm_120 -shared -Xcompiler=-fPIC "$L/q3/encode.cu" -o "$Q/encode.so"
python "$L/q3/pack.py" "$SRC" "$Q/q3-pack" "$Q/encode.so"
python "$L/pack_mtp.py" "$SRC" "$Q/mtp-pack"
nvcc -O3 -arch=sm_120 -DQWEN_THREE_BIT -shared -Xcompiler=-fPIC "$L/turn.cu" -o "$Q/qwen-q3.so"
nvcc -O3 -arch=sm_120 -DQWEN_THREE_BIT -DQWEN_NATIVE_MTP -shared -Xcompiler=-fPIC "$L/turn.cu" -o "$Q/qwen-q3-mtp.so"
python "$L/runner.py" "$Q" "$Q/q3-history.jsonl" --three-bit
python "$L/runner.py" "$Q" "$Q/q3-mtp.jsonl" --three-bit --mtp
```

For the quality comparison, `BF16_RUN` contains the previously verified 56 BF16 generations, and `WIKI_TEST` is the WikiText-103 raw test parquet from Salesforce revision `b08601e04326c79dfdd32d625aee71d232d685c3` (SHA-256 `5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91`). Select its first 16 passages with at least 64 Qwen tokens and use at most 257 tokens per passage, starting with the first token as context. Replay both sets of prefixes in eager Transformers FP32. The independent Torch decoder reconstructs each Q3 matrix from its bitplanes. The additional replay scores the Q3 kernel's own generated trajectories. The saved reference logits require approximately 9 GiB of temporary storage.

```sh
python "$L/q3/quality_inputs.py" "$BF16_RUN" "$WIKI_TEST" "$SRC/tokenizer.json" "$Q/quality-inputs.jsonl"
cat "$Q/quality-inputs.jsonl" "$Q/q3-history.jsonl" > "$Q/quality-and-own.jsonl"
python "$L/verify.py" "$SRC" "$Q/quality-inputs.jsonl" "$Q/bf16-quality.jsonl" --save-logits "$Q/reference-logits"
python "$L/verify.py" "$SRC" "$Q/quality-and-own.jsonl" "$Q/q3-quality.jsonl" --q3-pack "$Q/q3-pack" --compare-logits "$Q/reference-logits"
```
