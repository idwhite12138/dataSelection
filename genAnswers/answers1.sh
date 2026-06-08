MASTER_PORT=29501 \
NPROC_PER_NODE=8 \
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
FPS_MAX_FRAMES=64 \
VIDEO_MAX_TOKEN_NUM=256 \
swift infer \
    --model /disk_10T/projects/mllm/models/sft/qwen3_5_27B/checkpoint-2942-merged \
    --infer_backend vllm \
    --val_dataset /disk_10T/projects/mllm/data/data_0317/accurate/paper/ori/video_juejin_rules.jsonl \
    --max_batch_size 4 \
    --max_new_tokens 256 \
    --temperature 0 \
    --result_path /disk_10T/projects/mllm/data/data_0317/accurate/paper/qwen3.5-27B/video_juejin_rules_answer.jsonl \
    --enable_thinking false