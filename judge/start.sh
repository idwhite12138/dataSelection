#!/bin/bash
set -e

echo "===== Task 1 ====="
sh judge_internvl1.sh

echo "===== Task 2 ====="
sh judge_internvl2.sh

echo "===== Task 3 ====="
sh judge_internvl3.sh

echo "===== Task 4 ====="
sh judge_qwen1.sh

echo "===== Task 5 ====="
sh judge_qwen2.sh

echo "===== Task 6 ====="
sh judge_qwen3.sh

echo "===== ALL FINISHED ====="
# nohup /disk_10T/projects/mllm/tools_wzm/dataSelection/judge/start.sh > judge.log 2>&1 &