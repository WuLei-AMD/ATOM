#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
#
# Qwen3-30B-A3B Megatron BF16 pretraining on one node (8 GPUs, EP=8) with the
# SonicMoE + FlyDSL experts, OPUS attention and EP all-to-all overlap.
# Run inside the Lumen image with FlyDSL (kernels/moe/sonic.py) on PYTHONPATH.
#
#   DATA_PATH=/data/fineweb.jsonl TOKENIZER_PATH=/models/Qwen3-30B-A3B-Base \
#   MEGATRON_LOAD_PATH=/ckpt/Qwen3-30B-A3B-Base-sonic-ep8 bash run_qwen3_30b_a3b_megatron.sh
#
# MOE_IMPL=sonic|sequential, LUMEN_ATTN_BACKEND=opus|csrc,
# CUDA_GRAPH_IMPL=local|none (attention-only graphs), OVERLAP_MOE_EP_COMM=1|0,
# MANUAL_GC_INTERVAL=100 (0 keeps Python's automatic GC).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LUMEN_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

NGPU=${NGPU:-8}
NUM_LAYERS=${NUM_LAYERS:-48}
EP=${EP:-8}
SEQ_LEN=${SEQ_LEN:-4096}
MBS=${MBS:-2}
GBS=${GBS:-256}
TRAIN_STEPS=${TRAIN_STEPS:-20}
LR=${LR:-1e-5}
MIN_LR=${MIN_LR:-0}
LR_WARMUP_ITERS=${LR_WARMUP_ITERS:-2}
MOE_IMPL=${MOE_IMPL:-sonic}
LUMEN_ATTN_BACKEND=${LUMEN_ATTN_BACKEND:-opus}
CUDA_GRAPH_IMPL=${CUDA_GRAPH_IMPL:-local}
OVERLAP_MOE_EP_COMM=${OVERLAP_MOE_EP_COMM:-1}
MOE_PERMUTE_FUSION=${MOE_PERMUTE_FUSION:-1}
MANUAL_GC_INTERVAL=${MANUAL_GC_INTERVAL:-100}
TOKENIZER_PATH=${TOKENIZER_PATH:?set TOKENIZER_PATH}
DATA_PATH=${DATA_PATH:?set DATA_PATH}
RESULTS_DIR=${RESULTS_DIR:-${SCRIPT_DIR}/results}
RUN_NAME=${RUN_NAME:-qwen3-30b-a3b-megatron-${MOE_IMPL}-L${NUM_LAYERS}-mbs${MBS}-gbs${GBS}}

export SONIC_MOE_GEMM_BACKEND=${SONIC_MOE_GEMM_BACKEND:-flydsl}
export SONIC_MOE_FLYDSL_NATIVE=${SONIC_MOE_FLYDSL_NATIVE:-1}
export LUMEN_ATTN_BWD_ATOMIC_FP32=${LUMEN_ATTN_BWD_ATOMIC_FP32:-0}
export LUMEN_ROUTER_BWD_BF16=${LUMEN_ROUTER_BWD_BF16:-1}
export LUMEN_MOE_ASYNC_SPLITS=${LUMEN_MOE_ASYNC_SPLITS:-1}
export LUMEN_MOE_DEVICE_A2A=${LUMEN_MOE_DEVICE_A2A:-1}
export CUDA_DEVICE_MAX_CONNECTIONS=${CUDA_DEVICE_MAX_CONNECTIONS:-8}

case "${MOE_IMPL}" in
    sonic) MOE_ARGS=(--lumen-sonic-moe) ;;
    sequential) MOE_ARGS=() ;;
    *) echo "ERROR: MOE_IMPL must be sonic or sequential" >&2; exit 2 ;;
esac
[ "${MOE_PERMUTE_FUSION}" = "1" ] && MOE_ARGS+=(--moe-permute-fusion)

OVERLAP_ARGS=(--overlap-grad-reduce --overlap-param-gather)
[ "${OVERLAP_MOE_EP_COMM}" = "1" ] && OVERLAP_ARGS+=(--overlap-moe-expert-parallel-comm)

# Automatic Python GC pauses land mid-step and add up to ~1 s jitter per step.
GC_ARGS=()
[ "${MANUAL_GC_INTERVAL}" != "0" ] && GC_ARGS=(--manual-gc --manual-gc-interval "${MANUAL_GC_INTERVAL}")

CUDA_GRAPH_ARGS=()
if [ "${CUDA_GRAPH_IMPL}" != "none" ]; then
    # Megatron requires the padding flag for local graphs with EP>1; it only
    # affects inference.
    CUDA_GRAPH_ARGS=(
        --cuda-graph-impl "${CUDA_GRAPH_IMPL}"
        --cuda-graph-scope attn
        --cuda-graph-warmup-steps "${CUDA_GRAPH_WARMUP_STEPS:-3}"
        --moe-pad-experts-for-cuda-graph-inference
    )
fi

LOAD_ARGS=()
if [ -n "${MEGATRON_LOAD_PATH:-}" ]; then
    LOAD_ARGS=(
        --load "${MEGATRON_LOAD_PATH}"
        --ckpt-format torch
        --finetune
        --no-load-optim
        --no-load-rng
        --exit-on-missing-checkpoint
    )
fi

mkdir -p "${RESULTS_DIR}"
python "${LUMEN_ROOT}/examples/dsv4/patch_megatron_source.py" "${MEGATRON_ROOT:-/workspace/megatron_lm}" --tag llama

cd "${LUMEN_ROOT}/examples/llama31"
torchrun --nproc_per_node="${NGPU}" --nnodes=1 pretrain_llama31.py \
    --backend megatron \
    --lumen-attn-backend "${LUMEN_ATTN_BACKEND}" \
    --lumen-fused-rope \
    "${MOE_ARGS[@]}" \
    --num-layers "${NUM_LAYERS}" \
    --hidden-size 2048 \
    --ffn-hidden-size 6144 \
    --num-attention-heads 32 \
    --group-query-attention --num-query-groups 4 \
    --kv-channels 128 \
    --make-vocab-size-divisible-by 1187 \
    --seq-length "${SEQ_LEN}" --max-position-embeddings 4096 \
    --use-rotary-position-embeddings --rotary-base 1000000 --no-position-embedding \
    --normalization RMSNorm --norm-epsilon 1e-6 \
    --qk-layernorm \
    --swiglu --untie-embeddings-and-output-weights --disable-bias-linear --no-bias-swiglu-fusion \
    --num-experts 128 \
    --moe-ffn-hidden-size 768 \
    --moe-router-topk 8 \
    --moe-router-dtype fp32 \
    --moe-router-load-balancing-type aux_loss \
    --moe-aux-loss-coeff "${AUX_LOSS_COEFF:-1e-3}" \
    --moe-token-dispatcher-type alltoall \
    --expert-model-parallel-size "${EP}" \
    --expert-tensor-parallel-size 1 \
    --tensor-model-parallel-size 1 --pipeline-model-parallel-size 1 --context-parallel-size 1 \
    --micro-batch-size "${MBS}" --global-batch-size "${GBS}" --train-iters "${TRAIN_STEPS}" \
    --lr "${LR}" --min-lr "${MIN_LR}" --lr-decay-style cosine --lr-warmup-iters "${LR_WARMUP_ITERS}" \
    --weight-decay 0.1 --clip-grad 1.0 --adam-beta1 0.9 --adam-beta2 0.95 --adam-eps 1e-8 \
    --bf16 --no-gradient-accumulation-fusion \
    --use-distributed-optimizer \
    "${OVERLAP_ARGS[@]}" \
    "${GC_ARGS[@]}" \
    "${CUDA_GRAPH_ARGS[@]}" \
    --attention-dropout 0.0 --hidden-dropout 0.0 \
    --no-masked-softmax-fusion --attention-softmax-in-fp32 \
    --tokenizer-type HuggingFaceTokenizer --tokenizer-model "${TOKENIZER_PATH}" \
    --train-data-path "${DATA_PATH}" --valid-data-path "${DATA_PATH}" --test-data-path "${DATA_PATH}" \
    --lumen-repeat-corpus \
    --dataloader-type cyclic --no-data-sharding \
    --split 98,1,1 --seed 1234 --num-workers 2 \
    --eval-interval 1000000 --eval-iters 1 --save-interval 1000000 \
    --log-interval 1 --log-throughput \
    "${LOAD_ARGS[@]}" \
    ${EXTRA_ARGS:-} \
    2>&1 | tee "${RESULTS_DIR}/${RUN_NAME}.log"
