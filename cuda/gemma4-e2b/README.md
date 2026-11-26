# Gemma 4 E2B on one RTX 5090

[target evidence] Last verified 2026-11-26. This handwritten CUDA realization follows the [Gemma score](../../reference/gemma4-e2b/gemma4_e2b_persistent_kernel.ls), its schema-12 Lion and the [three-slot Metal trial](../../reference/gemma4-e2b/gemma4_e2b_spec.metal). The host accepts pretokenized text, binds weights and cursors, launches one cooperative grid, and returns greedy token IDs. The kernel owns the prompt, layer and decode loops. The context limit in this build is 2,048 positions.

The measured launch uses 128 blocks of 1,024 threads. Each warp owns a range of projection rows. Each packed weight is decoded once and used for all three positions. Groups of four FP32 inputs are loaded together. Packed weight reads use the CUDA streaming cache hint. Gate/up and K/V projection pairs share each input load. The 24 attention jobs cover eight heads at each of three positions. Each block normalizes and rotates its own query, computes the local key and value when needed, and evaluates the attention for its position. The two head widths have specialized loops. All 35 layers reuse the rotary coefficients computed at the start of the pass. For the attention output, feed-forward activation and per-layer gate, the next projection reads the producer's rows directly from the alternating exchange buffers. Residual normalization reads those rows there too. At each stage a block leader publishes its block’s work using a device-scope acquire/release counter. All blocks wait for the generation to complete before consuming the next exchange half. The runner zeroes the counter for each cooperative launch.

The first position is certain. The other two hold candidates from prior tokens, a corpus follower table and the saved third-slot policy. Only a verified candidate's KV entries can join the committed sequence. The numerical comparison uses the November 25 Metal outputs and records MLX agreement separately.

The measured throughput, output comparisons and per-request times are in [the benchmark record](RESULTS.md).

## Rebuild

The measured environment used Linux x86-64, CUDA Toolkit 13.2, driver 595.99.02 and CuPy 14.2.0. Commands below assume the repository root and an external working directory. The first two shards of the pinned model contain the text weights used by this port.

```sh
D=/workspace/gemma4-cuda-data
lane=cuda/gemma4-e2b
mkdir -p "$D/corpus"
hf download mlx-community/gemma-4-e2b-it-bf16 \
  --revision fb0b166bbb9a0eb4b37915bfc515a197c9122f39 \
  model-00001-of-00003.safetensors model-00002-of-00003.safetensors tokenizer.json \
  --local-dir "$D/model"
python3 -m venv "$D/venv"
"$D/venv/bin/pip" install cupy-cuda13x==14.2.0 numpy tokenizers==0.23.3 pyarrow==26.0.1
"$D/venv/bin/python" "$lane/pack.py" "$D"
nvcc -O3 -arch=sm_120 -cubin "$lane/kernel.cu" -o "$D/kernel.cubin"
```

The packer rebuilds the guide's 2,279,473,152-weight payload, with 325,821 exceptions in per-row side lists. The packed file including final padding is 3,419,226,112 bytes. Its SHA-256 is `cd7191344af3308d07febb9895885c6ee2c13a33eb15b4c2070d142916ab08f0`. The first CUDA pack from the [original recipe](../../reference/gemma4-e2b/REBUILD.md) and the standalone packer produced identical files, including all three index and exception files.

Rebuild the corpus with the [November 25 sources](../../reference/gemma4-e2b/REBUILD.md). The commands fetch the five local inputs consumed by `followers.py`. Alongside these it reads the 191 saved Gemma texts and up to 40 MB of tracked repository prose. The measured rebuild used the tracked prose at `cf749b29`. Changing the corpus can change the accepted-guess count and throughput.

```sh
stories=https://huggingface.co/datasets/roneneldan/TinyStories/resolve/f54c09fd23315a6f9c86f9dc80f725de7d8f9c64
wiki=https://huggingface.co/datasets/Salesforce/wikitext/resolve/b08601e04326c79dfdd32d625aee71d232d685c3
curl -fLsS "$stories/TinyStories-valid.txt" -o "$D/corpus/stories.txt"
curl -fLsS -r 0-159999999 "$stories/TinyStoriesV2-GPT4-train.txt" -o "$D/corpus/stories2.txt"
curl -fLsS "$wiki/wikitext-2-raw-v1/train-00000-of-00001.parquet" -o "$D/corpus/wiki2train.parquet"
curl -fLsS "$wiki/wikitext-103-raw-v1/test-00000-of-00001.parquet" -o "$D/corpus/wiki103test.parquet"
curl -fLsS "$wiki/wikitext-103-raw-v1/train-00000-of-00002.parquet" -o "$D/corpus/wiki103train.parquet"
RAYON_NUM_THREADS=12 "$D/venv/bin/python" "$lane/followers.py" "$D" --prose-repo /workspace/lithos-main
"$D/venv/bin/python" "$lane/run.py" "$D" 2 105 9731 107 --count 16
"$D/venv/bin/python" "$lane/check.py" "$D"
```

The measured tables covered 87,684,139 corpus entries including separators. The hashes of `next4.bin`, `ctx.bin`, and `policy.bin` begin with `0f1f11aa0994`, `326b124d31bf`, and `3fefc556f5d6`. A second rebuild through the standalone helper produced identical files. The stage-8 table policy and hash/probe order come from the original guide. Rebuilding the follower tables requires several GB of host RAM.

## Same-card comparisons

The comparison runner uses the same 18 prompts as the original trial, the saved token IDs, greedy decoding and exactly 120 output tokens. Each engine runs one request at a time. A warmup precedes timing. The wall-clock interval starts before submission and ends when the host has all output IDs. A one-token request measures the cost through the first generated token. Subtracting it from a fresh 120-token request estimates the time for the next 119 tokens. Pool timings by summing tokens and elapsed intervals. Full-turn throughput uses all 120 tokens and includes prompt processing. llama.cpp uses its loopback HTTP interface. Lithos and vLLM use their Python entry points.

```sh
"$D/venv/bin/python" "$lane/compare.py" lithos "$D" "$D/results-lithos.jsonl"
hf download google/gemma-4-E2B-it --revision 4adf15748de9e1a0097b6274cee9c15836c41c37 --local-dir "$D/google"
uv venv "$D/vllm-env" --python python3.12
uv pip install --python "$D/vllm-env/bin/python" vllm==0.34.0 cupy-cuda13x==14.2.0
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 "$D/vllm-env/bin/python" "$lane/compare.py" vllm "$D" "$D/results-vllm.jsonl"
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 "$D/vllm-env/bin/python" "$lane/compare.py" vllm-ngram "$D" "$D/results-vllm-ngram.jsonl"
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 "$D/vllm-env/bin/python" "$lane/compare.py" paired "$D" "$D/results-paired.jsonl"
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 "$D/vllm-env/bin/python" "$lane/compare.py" paired "$D" "$D/results-holdout.jsonl" \
  --prompts "$lane/receipts/holdout.json"
```

vLLM uses Google's BF16 checkpoint in text-only mode with CUDA graphs, a 2,048-token context, batch size one and prefix caching disabled. SHA-256, dtype and shape agreed for every one of the 540 corresponding MLX and Google text tensors. Google supplies another 60 tensors for K/V roles that Gemma reuses. The GPU n-gram configuration proposes up to two tokens from matches of one to three prior tokens. The paired mode alternates stock vLLM and Lithos per prompt and reverses the order each round. It reserves 256 MiB for vLLM's KV cache so both engines can stay loaded.

llama.cpp used commit `aee03fbe804c650c300694b9564dc5e7154fbb2b`, CUDA architecture 120, Release build, BF16 GGUF, all layers offloaded, Flash Attention enabled, one slot, lazy tensor reads off and the host prompt cache disabled. The temporary server binds to loopback. Build the pinned checkout and run the comparison while the server is active.

```sh
hf download ggml-org/gemma-4-E2B-it-GGUF --revision 2a8538c2e2d4687953a86c422c7c623cfd022880 \
  gemma-4-E2B-it-BF16.gguf --local-dir "$D/gguf"
git clone https://github.com/ggml-org/llama.cpp "$D/llama.cpp"
git -C "$D/llama.cpp" checkout aee03fbe804c650c300694b9564dc5e7154fbb2b
cmake -S "$D/llama.cpp" -B "$D/llama.cpp/build" -G Ninja -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=120 -DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_TESTS=OFF
cmake --build "$D/llama.cpp/build" --target llama-server -j 24
CUDA_VISIBLE_DEVICES=0 "$D/llama.cpp/build/bin/llama-server" \
  -m "$D/gguf/gemma-4-E2B-it-BF16.gguf" -ngl 999 --lazy-mode off -fa on -np 1 -c 2048 \
  --cache-ram 0 --host 127.0.0.1 --port 17483
# From a second shell with D and lane set as above
python3 "$lane/compare.py" llama.cpp "$D" "$D/results-llama.jsonl"
```


## Verification

The default build runs without timestamp instrumentation. To compare internal decode time with the two-request estimate, use a separate directory for the timing build. The timestamp covers the interval from the first pass that commits generated tokens to the last such pass. The token count excludes every output committed by the first pass.

```sh
mkdir -p "$D/timing"
for f in model pack guess; do ln -sfn "$D/$f" "$D/timing/$f"; done
nvcc -O3 -arch=sm_120 -DLIGHTNING_TIMESTAMPS -cubin "$lane/kernel.cu" -o "$D/timing/kernel.cubin"
"$D/venv/bin/python" "$lane/check.py" "$D/timing" --device-timing
git show 0112a53:cuda/gemma4-e2b/kernel.cu > "$D/reference-kernel.cu"
nvcc -O3 -arch=sm_120 -cubin "$D/reference-kernel.cu" -o "$D/reference.cubin"
"$D/venv/bin/python" "$lane/validate.py" "$D" --reference-cubin "$D/reference.cubin"
compute-sanitizer --tool memcheck --error-exitcode 9 --kernel-name kns=lithos_forward \
  "$D/venv/bin/python" "$lane/run.py" "$D" 2 0 262143 --count 1
```

The FP32 verifier runs the official Google checkpoint with Hugging Face eager attention and FP32 matrix multiplication. For each recorded turn it feeds the prompt and recorded prefixes through the model and compares every next-token argmax.

The boundary sweep compares the new path with the original CUDA checkpoint, checks each output with guessing disabled, and verifies pass accounting. It includes one through 2,048 input positions, both sides of the 512-token attention window, small cooperative grids, token IDs at vocabulary limits, and rejected inputs.

The extended comparison runs the three original sets, six held-out prompts, eight confirmation prompts, and four constructed context lengths. Decode throughput pools the durations within each set. The report script resamples whole prompts, keeping all repetitions paired.

```sh
gzip -dc "$lane/receipts/context-sweep.json.gz" > "$D/context-sweep.json"
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 "$D/vllm-env/bin/python" "$lane/compare.py" paired "$D" "$D/extended.jsonl" \
  --rounds 5 --include-prompts "$lane/receipts/holdout.json" --include-prompts "$lane/receipts/confirmation.json" \
  --include-prompts "$D/context-sweep.json"
"$D/venv/bin/python" "$lane/summarize.py" "$D/extended.jsonl" --sets ref fresh fresh2
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 "$D/vllm-env/bin/python" "$lane/audit_logits.py" "$D" \
  --include-prompts "$lane/receipts/holdout.json" --include-prompts "$lane/receipts/confirmation.json" \
  --include-prompts "$D/context-sweep.json"
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 "$D/vllm-env/bin/python" "$lane/verify_fp32.py" "$D" "$D/extended.jsonl" \
  --include-prompts "$lane/receipts/holdout.json" --include-prompts "$lane/receipts/confirmation.json" \
  --include-prompts "$D/context-sweep.json"
```
