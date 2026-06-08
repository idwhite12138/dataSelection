import json

INPUT_PATH = "/disk_10T/projects/mllm/data/data_0317/accurate/best_answer/caimei/compare_answers.jsonl"

keys = set()

with open(INPUT_PATH, "r", encoding="utf-8") as f:
    for line in f:
        data = json.loads(line)

        meta = data.get("meta", {})
        key = meta.get("key")

        if key:
            keys.add(key)

print("总样本数:", sum(1 for _ in open(INPUT_PATH, encoding="utf-8")))
print("key种类数:", len(keys))