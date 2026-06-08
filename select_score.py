import json
import re
from tqdm import tqdm

input_path = "/disk_10T/projects/mllm/data/data_0317/accurate/best_answer/caimei/best_score.jsonl"
output_path = "/disk_10T/projects/mllm/data/data_0317/accurate/best_answer/caimei/best_score_high90.jsonl"

def extract_score(response_text):
    """
    从 response 中解析 score
    支持：
    ```json {...}```
    或直接 {...}
    """

    if response_text is None:
        return None

    # 提取 JSON 块
    match = re.search(r"\{.*?\}", response_text, re.S)
    if not match:
        return None

    try:
        obj = json.loads(match.group())
        return obj.get("score", None)
    except:
        return None


keep = 0
total = 0

with open(input_path, "r", encoding="utf-8") as fin, \
     open(output_path, "w", encoding="utf-8") as fout:

    for line in tqdm(fin):
        total += 1

        data = json.loads(line)

        score = extract_score(data.get("response"))

        if score is not None and score > 90:
            fout.write(json.dumps(data, ensure_ascii=False) + "\n")
            keep += 1

print(f"\n✅ 保留 {keep}/{total} 条 (score > 90)")
print("输出文件:", output_path)