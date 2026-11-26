#!/usr/bin/env bash
set -eu
here=$(cd "$(dirname "$0")" && pwd)
nvcc -O3 -arch=sm_120a -DCOPIES=1 -DLOOK_STAGES=1 '-DLOOK_CACHE="L2"' \
    -DLIGHTNING_FIXED_31B_GEOMETRY -DLIGHTNING_FOUR_SLOT -DLIGHTNING_THIRD_ASSISTANT \
    -DLIGHTNING_GEMMA_ASSISTANT -DLIGHTNING_GEMMA_31B -DLIGHTNING_GEMMA_NVFP4 \
    -DLIGHTNING_SKIP_PROMPT_HEAD -I"$here/../../../gemma4-e2b" \
    -cubin "$here/reglook.cu" -o "${1:?provide an output cubin path}"
