PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True' \
NPROC_PER_NODE=8 \
IMAGE_MAX_TOKEN_NUM=1024 \
VIDEO_MAX_TOKEN_NUM=128 \
FPS_MAX_FRAMES=12 \
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
swift sft \
    --model /disk_10T/projects/mllm/models/pretrained/Qwen3.5-9B \
    --tuner_type lora \
    --dataset '/disk_10T/projects/mllm/data/data_0317/accurate/paper/select/video_pidai.jsonl' \
    --load_from_cache_file false \
    --add_non_thinking_prefix true \
    --loss_scale ignore_empty_think \
    --split_dataset_ratio 0.01 \
    --torch_dtype bfloat16 \
    --num_train_epochs 2 \
    --per_device_train_batch_size 2 \
    --per_device_eval_batch_size 4 \
    --learning_rate 3e-5 \
    --lora_rank 16 \
    --lora_alpha 32 \
    --target_modules all-linear \
    --gradient_accumulation_steps 1 \
    --group_by_length true \
    --output_dir /disk_10T/projects/mllm/models/sft/Qwen3.5-9B \
    --eval_steps 50 \
    --save_steps 50 \
    --save_total_limit 2 \
    --logging_steps 5 \
    --max_length 2048 \
    --warmup_ratio 0.03 \
    --dataset_num_proc 8 \
    --dataloader_num_workers 8 \
    --deepspeed zero2 \
    --model_author swift \
    --model_name swift-robot