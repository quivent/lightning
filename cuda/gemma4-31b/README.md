# Gemma 4 31B on one RTX PRO 6000

Lightning runs the dense text decoder of Google's Gemma 4 31B instruction-tuned checkpoint in one cooperative CUDA launch per request. The kernel reads BF16 checkpoint values through a lossless representation. Projections accumulate in FP32, and the residual stream, attention and KV cache use FP32.

The 31B decoder has 60 layers, a residual width of 5,376 and an MLP width of 21,504. Five layers in each group of six use sliding attention across 1,024 positions with 16 KV heads of width 256. The sixth uses full attention with four KV heads of width 512. All layers have 32 query heads. Each global layer reuses its key projection for values and applies the corresponding normalization separately.

A known token and two candidate slots share each weight read. The original E2B follower tables and third-slot policy supply the guesses. Only verified slots advance the sequence. Each attention block computes candidate KV for its own query head in shared memory. One block per KV head saves the candidate rows for a possible commit. The 2,048-position FP32 KV allocation occupies 3.75 GiB.

## Rebuild and run

Use a C++ compiler, CUDA Toolkit 13.2 and a Python environment with NumPy and CuPy 14.2.0 for CUDA 13. Run from the repository root. The benchmark used the same three follower files as the E2B trial. [Follower table rebuild and input revisions](../gemma4-e2b/README.md)

```sh
D=/workspace/gemma4-31b-data
L=cuda/gemma4-31b
Q=cuda/gemma4-e2b
mkdir -p "$D/guess"
hf download google/gemma-4-31B-it \
  --revision 842da3794eaa0b77d5f08bae87a17459d91ff475 --local-dir "$D/google"
cp /workspace/gemma4-cuda-data/guess/{ctx,next4,policy}.bin "$D/guess/"
python "$L/pack.py" "$D"
nvcc -O3 -arch=sm_120 -DLIGHTNING_GEMMA_31B -cubin "$Q/kernel.cu" -o "$D/kernel.cubin"
python "$L/runner.py" "$D" 2 105 9731 107 --count 16
python "$Q/compare.py" lithos "$D" "$D/lithos.jsonl" --model 31b
```

The packer consumes all 832 text tensors. For each large matrix it picks a 16-exponent range and stores eight 12-bit codes per three 32-bit words. The side table preserves the original BF16 bits for every exception. A second decoder walks each row and checks every bit against the source before publishing the pack. The tied embedding appears once. The small vectors and layer scalars are copied directly.

## Reproduce the comparisons

Run one engine at a time on the same GPU. The harness warms up each engine, measures a fresh one-token request, then measures a fresh 120-token request on the same pretokenized prompt. It uses greedy decoding and ignores end-of-sequence for the fixed-length comparison. Rates pool elapsed time across requests. Decode throughput divides 119 tokens by the time difference. Full-turn throughput includes prompt processing and the first output.

```sh
# In the vLLM 0.34.0 environment
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 python "$Q/compare.py" vllm "$D" "$D/vllm.jsonl" --model 31b

hf download ggml-org/gemma-4-31B-it-GGUF --revision f39d380138390ea246513ff0f087352f3cfc3a1b \
  gemma-4-31B-it-BF16.gguf --local-dir "$D/gguf"
# Use the llama-server build from commit aee03fbe804c650c300694b9564dc5e7154fbb2b.
llama-server -m "$D/gguf/gemma-4-31B-it-BF16.gguf" -ngl 999 --lazy-mode off \
  -fa on -np 1 -c 2048 --cache-ram 0 --host 127.0.0.1 --port 17487
# In a second shell while llama-server is running
python "$Q/compare.py" llama.cpp "$D" "$D/llama.jsonl" --model 31b --url http://127.0.0.1:17487
```

To measure the additional prompts, repeat each comparison with a fresh output path and `--rounds 1 --prompts "$Q/receipts/holdout.json" --include-prompts "$Q/receipts/confirmation.json"`.

## Check the tokens

`verify.py` loads the official model in FP32 with eager attention, keeps the weights in host RAM and streams them to a CUDA device for each forward. It checks the next-token argmax at every recorded position. The reference run requires enough system RAM for the expanded FP32 checkpoint. `check.py` reruns each recorded prompt with guessing disabled and checks the 1,024-position attention boundary and the last position supported by the runner.

```sh
python "$L/verify.py" "$D" "$D/lithos.jsonl"
python "$L/verify.py" "$D" "$D/lithos-extra.jsonl" \
  --include-prompts "$Q/receipts/holdout.json" --include-prompts "$Q/receipts/confirmation.json"
python "$L/check.py" "$D" "$D/lithos.jsonl" "$D/lithos-extra.jsonl" \
  --include-prompts "$Q/receipts/holdout.json" --include-prompts "$Q/receipts/confirmation.json"
```
