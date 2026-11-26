# Qwen3.8-27B on RTX PRO 6000 Blackwell Server Edition

This is the stock vLLM BF16 baseline for the Qwen port. The source checkpoint is `Qwen/Qwen3.8-27B` at revision `e13a4f0e35203116364e3b3f3f0c82f6ef1afd3c`. The server uses the text decoder on a single 96 GB RTX PRO 6000 Blackwell Server Edition. It serves one sequence at a time with a 2,048-token context, greedy requests and prefix caching disabled.

## First measurement

One warm round of 18 prompts on the 400 W Server Edition card gave **26.91 decode tokens/s**, **26.84 full-turn tokens/s** and **48.4 ms mean time through the first token**. Each request generated 120 tokens. This establishes the comparison point for a future Lightning implementation of Qwen. [Timings and Qwen token IDs](receipts/vllm.jsonl.gz)

The service loaded the BF16 text weights in 50.13 GiB according to vLLM. Its index contains 851 main decoder and output tensors with 26,895,998,464 BF16 values. The separate vision and MTP tensors are itemized in the audit. [Checkpoint inventory](receipts/weights.json)

## Decoder layout

The 64-layer text decoder has a hidden width of 5,120 and a feed-forward width of 17,408. Every fourth layer uses full attention, with 24 query heads, four KV heads and a head dimension of 256. The intervening 48 layers use gated delta networks. Each has a width-four causal convolution, 16 key heads and 48 value heads with 128 dimensions per head. The checkpoint also specifies one multi-token prediction layer. The baseline uses ordinary autoregressive decoding.

For a three-slot Lightning implementation, the full-attention layers need KV commits as in Gemma. In a linear-attention layer, each hypothetical continuation also changes the convolution history and recurrent matrix state. A sibling guess must start from the same parent state. A chained guess must see its predecessor's update. Committed state must follow the verified branch.

## Reproduce the baseline

Use vLLM 0.34.0. Set `CUDA_VISIBLE_DEVICES` to the chosen device's UUID. The measured service bound to loopback. Run the benchmark from a second shell once the service is ready.

```sh
Q=/workspace/qwen3.8-27b-lightning
hf download Qwen/Qwen3.8-27B --revision e13a4f0e35203116364e3b3f3f0c82f6ef1afd3c --local-dir "$Q/model"
OMP_NUM_THREADS=4 vllm serve "$Q/model" --served-model-name Qwen3.8-27B \
  --host 127.0.0.1 --port 17492 --dtype bfloat16 --language-model-only \
  --max-model-len 2048 --max-num-seqs 1 --no-enable-prefix-caching --gpu-memory-utilization 0.76
python cuda/qwen3.8-27b/benchmark.py "$Q/baseline.jsonl"
```

The harness uses the wording of the 18 original Gemma prompts. It tokenizes raw completions using Qwen's tokenizer and renders chat prompts with Qwen's own template with thinking disabled. After a warmup, it times separate one-token and 120-token requests over loopback and stores the input and output IDs. Pooled decode throughput divides 119 tokens per request by the summed difference in request durations. Full-turn throughput includes prompt processing.

## Three-slot gated-delta CUDA implementation

The first Lightning kernel for Qwen evaluates the recurrent core for all 48 value heads and three candidate positions. A warp keeps one column of the parent state in registers. It reuses that column for sibling guesses or propagates it through a chain and saves one 128-value correction per head and slot. Once logits select a branch, a separate kernel applies the accepted corrections to the persistent state. A three-slot correction buffer occupies 72 KiB per layer. Three full candidate states would occupy 9 MiB.

On GPU 3, the CUDA check used checkpoint embeddings and first-layer projections for a real token prefix, with PyTorch calculating the branch-specific causal convolution. It compared each candidate output and each possible committed state against Transformers’ eager FP32 gated-delta implementation. Six cases passed. Maximum absolute differences were 4.77e-7 for outputs and 3.82e-6 for the recurrent state. This measures component correctness. End-to-end Lightning throughput is pending integration. [CUDA implementation](recurrent.cu) · [GPU check](check_recurrent.py) · [Measured errors](receipts/recurrent.jsonl.gz)

The expanded BF16 vLLM baseline on the same GPU pooled **26.16 decode tokens/s**, **25.95 full-turn tokens/s** and **75.4 ms mean time through the first token** across 56 distinct short prompts. Each prompt generated 120 tokens in one warm round. [Original timings](receipts/vllm.jsonl.gz) · [38 additional timings](receipts/additional-vllm.jsonl.gz)

```sh
nvcc -O3 -arch=sm_120 --fmad=false -shared -Xcompiler=-fPIC cuda/qwen3.8-27b/recurrent.cu -o "$Q/recurrent.so"
python cuda/qwen3.8-27b/check_recurrent.py "$Q/model" "$Q/recurrent.so" "$Q/baseline.jsonl"
```

## Full decoder branch check

The CUDA implementation also computes the four-sample depthwise convolution for all three hypothetical inputs and commits its history along the verified path. Against the first-layer eager reference, the convolution outputs and all six committed histories agreed exactly on the checked prefix. [Combined convolution and recurrence check](receipts/conv-recurrent.jsonl.gz)

The full-decoder check loads the upstream text checkpoint one layer at a time on GPU 3 and expands BF16 values to FP32. It prefills four benchmark prompts, then runs a chain and a sibling pair on each prefix. All 48 linear-attention layers use the CUDA convolution and recurrent kernels for those three candidate positions. The 16 full-attention layers use explicit causal masks and rotary positions for each branch. PyTorch handles prefill, projections, normalization, the MLP and vocabulary scoring. The reference separately evaluates each linear path with unmodified Transformers decoder layers. All 24 checked slot argmax results matched, including the alternate sibling. The check uses supplied candidate tokens and layer streaming, so it establishes numerical agreement for these forwards. A resident autoregressive Lightning throughput measurement remains open. [Full decoder check](check_decoder.py) · [Per-slot logits errors and token IDs](receipts/decoder-prefix.jsonl.gz)

```sh
for prompt in 0 3 7 15; do
  python cuda/qwen3.8-27b/check_decoder.py "$Q/model" "$Q/recurrent.so" "$Q/baseline.jsonl" --prompt "$prompt"
done
```

## Packed CUDA projections

The text checkpoint binds 851 tensors containing 26,895,998,464 BF16 values. For each of its 498 matrices, the packer encodes eight weights per three words with exact exceptions and independently reconstructs every row against the checkpoint. Smaller vectors and convolution taps retain their original BF16 bytes. The resulting text pack occupies **37.60 GiB**, down from 50.10 GiB of raw BF16 values. [Pack inventory](receipts/pack.json) · [Packer](pack.py)

The packed projection kernel uses the three-slot FP32 dot product shared with Gemma. During full-decoder verification, it handles the candidate rows of every linear projection and the vocabulary head. Prefill uses PyTorch. The comparison uses full source weights and independent linear paths for the eager reference. Loading one layer at a time allows the reference and CUDA checks to coexist with the resident vLLM service on GPU 3.

```sh
L=cuda/qwen3.8-27b
python "$L/pack.py" "$Q/model" "$Q/pack"
nvcc -O3 -arch=sm_120 --fmad=false -shared -Xcompiler=-fPIC \
  "$L/recurrent.cu" "$L/project.cu" -o "$Q/projected.so"
for prompt in 0 3 7 15; do
  python "$L/check_decoder.py" "$Q/model" "$Q/projected.so" "$Q/baseline.jsonl" \
    --pack "$Q/pack" --prompt "$prompt"
done
```

With packed projections enabled, all 24 candidate-slot argmax results again matched the independent eager reference across the four prefixes and two branch shapes. The maximum absolute difference over all scored vocabulary logits was 3.91e-05. [Packed projection implementation](project.cu) · [GPU results](receipts/packed-decoder.jsonl.gz)

## Resident persistent generation

The CUDA grid stays live from the first prompt token through the final greedy output. The 48 gated-delta layers evaluate three candidate states from the same committed state. Four banks hold the current state and its three candidate successors. Verification selects the bank for the next pass by index. The 16 full-attention layers write candidate KV rows at their causal positions and overwrite rejected positions on the next pass. The checkpoint's 498 packed matrices stay resident throughout the request.

On GPU 3 of the RTX PRO 6000 Server Edition host, the first persistent implementation pooled **42.08 decode tokens/s** across 56 short prompts, against **26.16 for stock vLLM**. The slowest Lightning prompt measured 34.16 and the fastest 61.20 tok/s. **36 of 56** exceeded 40. Each request generated 120 tokens. Independent Transformers eager FP32 replay agreed on **6,720/6,720** generated IDs. This version uses Qwen-tokenized follower tables and history matches for its two proposals. [Timings and token IDs](receipts/persistent.jsonl.gz) · [Independent FP32 decisions](receipts/persistent-fp32.jsonl.gz)

```sh
L=cuda/qwen3.8-27b
nvcc -O3 -arch=sm_120 -shared -Xcompiler=-fPIC "$L/turn.cu" -o "$Q/qwen-turn.so"
python "$L/build_followers.py" "$Q/model" "$ULTRACHAT_TRAIN_SHARD" "$Q/qwen-followers"
python "$L/runner.py" "$Q" --ids 248044 760 6511 --count 120
python "$L/runner.py" "$Q" "$Q/persistent.jsonl"
python "$L/verify.py" "$Q/model" "$Q/persistent.jsonl" "$Q/persistent-fp32.jsonl"
```

Use the first UltraChat training shard pinned in the Gemma follower recipe. The benchmark reads the original and additional Qwen prompt IDs from `baseline.jsonl` and `additional.jsonl`. The runner uses PyTorch for allocation, CUDA launch through the runtime and returning the results. All decoder operations execute inside the cooperative kernel. [Corpus instructions](../gemma4-31b/README.md#optional-31b-follower-bank)

On the same card and 56 prompt IDs, the stock vLLM native two-token MTP configuration measured **58.04 pooled decode tok/s** and exceeded 40 on all 56 requests. This is the stronger baseline for native MTP. Its measured minimum was 46.34 tok/s. [vLLM native MTP receipts](receipts/mtp-vllm.jsonl.gz) · [Reproduction harness](compare_mtp.py)

## Native MTP in the persistent kernel

Lightning's two-proposal native MTP kernel pooled **69.93 decode tok/s** across forward and reverse rounds of the 56 prompts on the 400 W RTX PRO 6000. The rounds measured 69.82 and 70.04 tok/s. The slowest individual request delivered 56.75 tok/s. The same-card vLLM native MTP comparison measured 58.04 tok/s in one round, giving Lightning a 20.5% pooled throughput gain. Each Lightning completion matched the saved eager FP32 reference at all 120 positions across both rounds, covering 13,440 output IDs and 6,720 distinct prompt positions. [Lightning timings and output IDs](receipts/native-mtp.jsonl.gz) · [FP32 reference](receipts/persistent-fp32.jsonl.gz) · [vLLM timings](receipts/mtp-vllm.jsonl.gz)

```sh
python "$L/pack_mtp.py" "$Q/model" "$Q/mtp-pack"
nvcc -O3 -arch=sm_120 -DQWEN_NATIVE_MTP -shared -Xcompiler=-fPIC "$L/turn.cu" -o "$Q/qwen-mtp.so"
python "$L/runner.py" "$Q" "$Q/native-mtp.jsonl" --mtp --rounds 2
```
