#!/bin/bash
temps=(0.5 0.7 0.9)
for i in 0 1 2
do
MASTER_PORT=$((29501 + i)) \
NPROC_PER_NODE=8 \
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
FPS_MAX_FRAMES=64 \
VIDEO_MAX_TOKEN_NUM=256 \
swift infer \
    --model /disk_10T/projects/mllm/models/sft/qwen3_5_27B/checkpoint-2942-merged \
    --infer_backend vllm \
    --val_dataset /disk_10T/projects/mllm/data/data_0317/accurate/best_answer/caimei/questions_27B_high90.jsonl \
    --max_batch_size 4 \
    --max_new_tokens 256 \
    --temperature ${temps[$i]} \
    --result_path /disk_10T/projects/mllm/data/data_0317/accurate/best_answer/caimei/answers_27B_high90_t${temps[$i]}.jsonl \
    --enable_thinking false
done

# nohup bash /disk_10T/projects/mllm/tools_wzm/dataSelection/genBestanswers/infer.sh > infer.log 2>&1 &