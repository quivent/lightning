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

The default launch uses 168 blocks of 1,024 threads on the measured 188-SM GPU. A warp handles a projection row. A 5,376-row projection divides evenly across the 5,376 warps.

The packer consumes all 832 text tensors. For each large matrix it picks a 16-exponent range and stores eight 12-bit codes per three 32-bit words. The side table preserves the original BF16 bits for every exception. A second decoder walks each row and checks every bit against the source before publishing the pack. The 46,044,020,736-byte packed matrix file has SHA-256 `0c7c884c9a7ffd101b2477ed49dfcb939dbdcb1663f831912ee4dfe55fce50a7`. The row side table holds 3,952,377 exceptions. The tied embedding appears once. The small vectors and layer scalars are copied directly.

The published BF16 GGUF contains the same 30,697,345,340 learned text values. All 411 matrices matched bit for bit. Its 421 FP32 vectors and scalars matched Google's values after exact BF16-to-FP32 expansion. The additional GGUF tensor stores rotary frequencies. Run the check with the pinned llama.cpp checkout's `gguf-py` on the Python path. [Weight audit](check_gguf.py)

```sh
PYTHONPATH="$D/llama.cpp/gguf-py" python "$L/check_gguf.py" "$D" "$D/gguf/gemma-4-31B-it-BF16.gguf"
```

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

To run the 14 additional short prompts and the four context lengths, decompress the saved sweep. Repeat each comparison with a fresh output path and the arguments below.

```sh
gzip -dc "$Q/receipts/context-sweep.json.gz" > "$D/context-sweep.json"
extra=(--rounds 1 --prompts "$Q/receipts/holdout.json" --include-prompts "$Q/receipts/confirmation.json" --include-prompts "$D/context-sweep.json")
python "$Q/compare.py" lithos "$D" "$D/lithos-extra.jsonl" --model 31b "${extra[@]}"
```

## Check the tokens

`verify.py` loads the official model in FP32 with eager attention, keeps the weights in host RAM and streams them to a CUDA device for each forward. It checks the next-token argmax at every recorded position. The reference run requires enough system RAM for the expanded FP32 checkpoint. `check.py` reruns each recorded prompt with guessing disabled and checks the 1,024-position attention boundary and the last position supported by the runner.

```sh
python "$L/verify.py" "$D" "$D/lithos.jsonl"
python "$L/verify.py" "$D" "$D/lithos-extra.jsonl" --batch 1 \
  --include-prompts "$Q/receipts/holdout.json" --include-prompts "$Q/receipts/confirmation.json" --include-prompts "$D/context-sweep.json"
python "$L/check.py" "$D" "$D/lithos.jsonl" "$D/lithos-extra.jsonl" \
  --include-prompts "$Q/receipts/holdout.json" --include-prompts "$Q/receipts/confirmation.json" --include-prompts "$D/context-sweep.json"
```

For a direct device measurement, compile the timing variant and run the same long prompts. The kernel records the first and last output commits and counts the tokens emitted after the first verified pass. The stock vLLM comparison can also be repeated with its two-token GPU n-gram proposer.

```sh
nvcc -O3 -arch=sm_120 -DLIGHTNING_GEMMA_31B -DLIGHTNING_TIMESTAMPS -cubin "$Q/kernel.cu" -o "$D/timing.cubin"
python "$L/time_commits.py" "$D" "$D/context-sweep.json" "$D/timing.cubin"
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 python "$Q/compare.py" vllm-ngram "$D" "$D/ngram.jsonl" --model 31b --rounds 1
```

## Compare two Lightning kernels on one card

The optional `LIGHTNING_SKIP_PROMPT_HEAD` build skips final normalization and vocabulary projection when every successor in the three-slot pass is supplied by the prompt. It resumes scoring on the pass that can produce the first generated token. Both builds use the same KV computation, follower policy and precision.

```sh
nvcc -O3 -arch=sm_120 -DLIGHTNING_GEMMA_31B -DLIGHTNING_SKIP_PROMPT_HEAD \
  -cubin "$Q/kernel.cu" -o "$D/skip-prompt-head.cubin"
python "$L/compare_kernels.py" "$D" "$D/skip-prompt-head.cubin" "$D/paired.jsonl"
python "$L/compare_kernels.py" "$D" "$D/skip-prompt-head.cubin" "$D/context-paired.jsonl" \
  --prompts "$D/context-sweep.json" --rounds 1
```

The runner loads the weights once and switches between the baseline and candidate kernels. It reverses their order across prompts and repetitions. Both the one-token and 120-token runs must match the recorded FP32 reference.

The 300 W Max-Q follow-up additionally compiled the fixed 31B layer dimensions into the kernel. Add `-DLIGHTNING_FIXED_31B_GEOMETRY` to the candidate build above to reproduce that variant. The packer verifies the dimensions and layer types against the checkpoint before runtime.

## Optional 31B follower bank

The optional kernel first looks up two- and three-token contexts in a Gemma 31B follower bank. An absent context falls back to the original E2B bank. Single-token candidates come from the new bank. The same three-slot policy, FP32 arithmetic, weights and KV cache verify each candidate.

The training source is the first UltraChat 200k training shard at revision `8049631c405ae6576f93f445c6b8166f76f5505a`. We sampled 384 chat prompts and 128 completion prefixes with seed 8871, using at most one input per source conversation. Screening excluded training inputs sharing a seven-word sequence or word-set Jaccard similarity above 0.4 with the short evaluation prompts. The pinned 31B BF16 model generated up to 224 greedy tokens per training input using batched vLLM. Those batches serve only to build the tables. Benchmark requests run individually. [Frozen training IDs and prompt tokens](receipts/teacher-prompts.json.gz) · [Teacher continuations](receipts/teacher.jsonl.gz)

The builder uses the first 40 million UTF-8 bytes of assistant messages, including the final complete message, and counts the 512 prompt-continuation sequences with weight 96. Regenerating from the supplied continuations reproduced both table files byte for byte. SHA-256 begins `69b6b2dfb3b6519d` for the context bank and `3acf5f70ccbaf5be` for single-token followers.

```sh
hf download HuggingFaceH4/ultrachat_200k --repo-type dataset \
  --revision 8049631c405ae6576f93f445c6b8166f76f5505a \
  data/train_sft-00000-of-00003-a3ecf92756993583.parquet --local-dir "$D/ultrachat"
python "$L/train_followers.py" "$D/google" "$D/teacher-tables" \
  --parquet "$D/ultrachat/data/train_sft-00000-of-00003-a3ecf92756993583.parquet"
nvcc -O3 -arch=sm_120 -DLIGHTNING_GEMMA_31B -DLIGHTNING_FOLLOWER_OVERLAY \
  -cubin "$Q/kernel.cu" -o "$D/kernel-followers.cubin"
python "$L/runner.py" "$D" 2 105 9731 107 --count 16 --followers "$D/teacher-tables"
python "$L/compare_kernels.py" "$D" "$D/kernel-followers.cubin" "$D/paired-followers.jsonl" \
  --rounds 1 --candidate-followers "$D/teacher-tables" \
  --include-prompts "$Q/receipts/holdout.json" --include-prompts "$Q/receipts/confirmation.json" \
  --include-prompts "$L/receipts/extended.json" --include-prompts "$D/context-sweep.json"
```

To regenerate teacher continuations in the vLLM environment, run `python "$L/train_followers.py" "$D/google" "$D/teacher.jsonl.gz" --generate` and pass that file with `--continuations` to the builder.

## In-kernel multi-token prediction

Use the same lossless target pack, follower tables and launch geometry described above. Download the official 31B assistant and build the optional target. [Google's assistant checkpoint](https://huggingface.co/google/gemma-4-31B-it-assistant/tree/627c5ec1458b9086b841a91e0512fd31fd2fbbf1)

```sh
mkdir -p "$D/mtp-trial"
hf download google/gemma-4-31B-it-assistant \
  --revision 627c5ec1458b9086b841a91e0512fd31fd2fbbf1 --local-dir "$D/mtp-trial/hf"
ln -s hf/model.safetensors "$D/mtp-trial/assistant.safetensors"
nvcc -O3 -arch=sm_120 -DLIGHTNING_GEMMA_31B -DLIGHTNING_GEMMA_ASSISTANT \
  -cubin "$Q/kernel.cu" -o "$D/kernel-assistant.cubin"
ln -s ../kernel-assistant.cubin "$D/mtp-trial/assistant.cubin"
python "$L/runner.py" "$D" 2 105 9731 107 --count 120 --assistant "$D/mtp-trial/assistant.safetensors"
python "$L/measure_assistant.py" "$D" "$D/assistant-timing.jsonl" --rounds 2
```

The measurement helper uses the repository's fixed prompts and reference IDs, plus the four long inputs in `$D/context-sweep.json`. The assistant uses the verified KV prefix for both draft steps. The target owns the final token choice and commits its own KV values. [Implementation and results](RESULTS.md#two-learned-proposals-in-the-persistent-kernel)

To reproduce the vLLM two-proposal comparison in its environment, run the following command after downloading the same assistant.

```sh
python "$Q/compare.py" vllm-mtp "$D" "$D/vllm-assistant.jsonl" --model 31b \
  --assistant-dir "$D/mtp-trial/hf" --rounds 1 --include-prompts "$Q/receipts/holdout.json" \
  --include-prompts "$Q/receipts/confirmation.json" --include-prompts "$L/receipts/extended.json"
```

## NVFP4 target with Google’s assistant on RTX 5090

Use the single-file compressed-tensors checkpoint `RedHatAI/gemma-4-31B-it-NVFP4` at revision `5df75ccad9b74546f5be758a2a68acc2e16bbc9b` and the Google BF16 assistant at revision `627c5ec1458b9086b841a91e0512fd31fd2fbbf1`. The 410 attention and MLP matrices use packed E2M1 values, E4M3 block scales and calibrated global scales. The embedding and vocabulary head share identical BF16 weights. The text tensors used by Lightning total 17.97 GiB before assistant weights, KV cache, and work buffers.

The persistent SM120a kernel rounds projection inputs to BF16, quantizes groups of 16 to NVFP4 at runtime, and issues native block-scaled 16×8×64 tensor-core instructions for all verifier slots. One block per verifier position maintains its residual and prepares the normalized input for all matrix tiles. Q/K/V share one packed input, as do gate and up. Attention and the gated MLP each write their result in the packed format consumed by the next projection. The launch keeps Lightning’s FP32 residuals, reductions, KV, and assistant arithmetic. Both engines use the maximum global scale across each fused Q/K/V and gate/up group, matching vLLM 0.34.0’s compressed-tensors handling. Some of these checkpoint scales differ within a fused group. The loader rearranges the packed weight bytes and block scales into warp order without requantizing them. [CUDA projections](nvfp4.cuh) · [Checkpoint loader](nvfp4.py) · [Throughput results](RESULTS.md#nvfp4-with-the-two-token-assistant-on-rtx-5090)

Set `D` to a fresh run directory containing the existing Gemma `guess/` tables. Select GPU 0 by its physical UUID with `CUDA_VISIBLE_DEVICES`. Use the CuPy environment for Lightning and the vLLM environment for vLLM. Compile from the repository root with a CUDA toolkit supporting SM120a.

```sh
Q=cuda/gemma4-e2b
L=cuda/gemma4-31b
hf download RedHatAI/gemma-4-31B-it-NVFP4 --revision 5df75ccad9b74546f5be758a2a68acc2e16bbc9b --local-dir "$D/google"
hf download google/gemma-4-31B-it-assistant --revision 627c5ec1458b9086b841a91e0512fd31fd2fbbf1 --local-dir "$D/assistant"
nvcc -O3 -arch=sm_120a -DLIGHTNING_GEMMA_31B -DLIGHTNING_GEMMA_ASSISTANT \
  -DLIGHTNING_GEMMA_NVFP4 -DLIGHTNING_SKIP_PROMPT_HEAD -cubin "$Q/kernel.cu" -o "$D/nvfp4-tiled.cubin"
python "$L/check_nvfp4.py" "$D/google/model.safetensors"
suite=(--include-prompts "$Q/receipts/holdout.json" --include-prompts "$Q/receipts/confirmation.json" --include-prompts "$L/receipts/extended.json")
python "$Q/compare.py" vllm-mtp "$D" "$D/vllm.jsonl" --model 31b --assistant-dir "$D/assistant" --rounds 1 "${suite[@]}"
python "$Q/compare.py" lithos "$D" "$D/lightning.jsonl" --model 31b --assistant-dir "$D/assistant" \
  --nvfp4 "$D/google/model.safetensors" --rounds 1 "${suite[@]}"
python "$L/check.py" "$D" "$D/lightning.jsonl" --nvfp4 "$D/google/model.safetensors" "${suite[@]}"
```

### Four verifier slots

The optional four-slot kernel verifies the current input and three sequential proposals in one target pass. The first two proposals come from Google's assistant. For the third, choose the prompt-history and follower lookup or a third assistant step. Build both variants alongside the original cubin, using the same checkpoints, follower tables and prompt suite defined above.

```bash
for mode in history assistant; do
  flags=(-DLIGHTNING_FOUR_SLOT)
  if [[ $mode == assistant ]]; then flags+=(-DLIGHTNING_THIRD_ASSISTANT); fi
  nvcc -O3 -arch=sm_120a -DLIGHTNING_GEMMA_31B -DLIGHTNING_GEMMA_ASSISTANT \
    -DLIGHTNING_GEMMA_NVFP4 -DLIGHTNING_SKIP_PROMPT_HEAD "${flags[@]}" \
    -cubin "$Q/kernel.cu" -o "$D/nvfp4-tiled-$mode.cubin"
  python "$Q/compare.py" lithos "$D" "$D/lightning-$mode.jsonl" --model 31b --rounds 1 \
    --assistant-dir "$D/assistant" --nvfp4 "$D/google/model.safetensors" --extra-proposal "$mode" "${suite[@]}"
  python "$L/check.py" "$D" "$D/lightning-$mode.jsonl" --nvfp4 "$D/google/model.safetensors" \
    --extra-proposal "$mode" "${suite[@]}"
done
python "$L/check_nvfp4.py" "$D/google/model.safetensors" --slots 4
```

In the vLLM environment, run the three-proposal baseline against the same files. [Results and per-prompt measurements](RESULTS.md#four-verifier-slots-on-rtx-5090)

```bash
python "$Q/compare.py" vllm-mtp "$D" "$D/vllm-three.jsonl" --model 31b --rounds 1 \
  --assistant-dir "$D/assistant" --extra-proposal assistant "${suite[@]}"
```

### Fifth verifier position

To extend the three-assistant chain, add a fourth proposal from either the history/follower lookup or Google's assistant. The target checks all four proposals in the same pass. The two cubins use the same checkpoints and prompt suite as the four-slot build.

```bash
for fourth in history assistant; do
  flags=(-DLIGHTNING_FOUR_SLOT -DLIGHTNING_THIRD_ASSISTANT -DLIGHTNING_FIFTH_SLOT)
  if [[ $fourth == assistant ]]; then flags+=(-DLIGHTNING_FOURTH_ASSISTANT); fi
  nvcc -O3 -arch=sm_120a -DLIGHTNING_GEMMA_31B -DLIGHTNING_GEMMA_ASSISTANT \
    -DLIGHTNING_GEMMA_NVFP4 -DLIGHTNING_SKIP_PROMPT_HEAD "${flags[@]}" \
    -cubin "$Q/kernel.cu" -o "$D/nvfp4-tiled-assistant-$fourth.cubin"
  python "$Q/compare.py" lithos "$D" "$D/five-$fourth.jsonl" --model 31b --rounds 1 \
    --assistant-dir "$D/assistant" --nvfp4 "$D/google/model.safetensors" \
    --extra-proposal assistant --fourth-proposal "$fourth" "${suite[@]}"
  python "$L/check.py" "$D" "$D/five-$fourth.jsonl" --nvfp4 "$D/google/model.safetensors" \
    --extra-proposal assistant --fourth-proposal "$fourth" "${suite[@]}"
done
python "$L/check_nvfp4.py" "$D/google/model.safetensors" --slots 5
```

Use the vLLM environment for the four-assistant comparison.

```bash
python "$Q/compare.py" vllm-mtp "$D" "$D/vllm-four.jsonl" --model 31b --rounds 1 \
  --assistant-dir "$D/assistant" --extra-proposal assistant --fourth-proposal assistant "${suite[@]}"
```
