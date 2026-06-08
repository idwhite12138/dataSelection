# NPROC_PER_NODE=4 \
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
FPS_MAX_FRAMES=8 \
VIDEO_MAX_TOKEN_NUM=64 \
swift infer \
    --model /disk_10T/projects/mllm/models/pretrained/InternVL3_5-38B \
    --infer_backend vllm \
    --vllm_tensor_parallel_size 2 \
    --val_dataset /disk_10T/projects/mllm/data/data_0317/accurate/paper/qwen3.5-27B/judge_video_juejin.jsonl \
    --max_batch_size 2 \
    --max_new_tokens 256 \
    --temperature 0 \
    --result_path /disk_10T/projects/mllm/data/data_0317/accurate/paper/judge/score_internvl3.5-38B_video_juejin.jsonl \
    --enable_thinking false