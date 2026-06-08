#!/bin/bash
NPROC_PER_NODE=8 \
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
FPS_MAX_FRAMES=32 \
VIDEO_MAX_TOKEN_NUM=128 \
swift infer \
    --model /disk_10T/projects/mllm/models/pretrained/Qwen3.5-27B \
    --infer_backend vllm \
    --val_dataset /disk_10T/projects/mllm/data/data_0317/accurate/best_answer/caimei/best_judge.jsonl \
    --max_batch_size 4 \
    --max_new_tokens 128 \
    --temperature 0 \
    --result_path /disk_10T/projects/mllm/data/data_0317/accurate/best_answer/caimei/best_score.jsonl \
    --enable_thinking false