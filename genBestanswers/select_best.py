import json
import re
from collections import defaultdict

INPUT_PROMPT = "/disk_10T/projects/mllm/data/data_0317/accurate/best_answer/caimei/compare_answers.jsonl"     # 有 meta
INPUT_RESULT = "/disk_10T/projects/mllm/data/data_0317/accurate/best_answer/caimei/answers_comparation.jsonl"    # 有 response
OUTPUT_PATH = "/disk_10T/projects/mllm/data/data_0317/accurate/best_answer/caimei/best_answers.jsonl"


# -----------------------------
# 提取 better（鲁棒）
# -----------------------------
def extract_better(text):
    # 去 think
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    text = text.replace("```json", "").replace("```", "").strip()

    # 优先 regex 抓 better（最快最稳）
    m = re.search(r'"better"\s*:\s*"([^"]+)"', text)
    if m:
        return m.group(1).strip().upper()

    # 再尝试 JSON（兜底）
    try:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1:
            data = json.loads(text[start:end+1])
            return data.get("better", "").strip().upper()
    except:
        pass

    return ""


# -----------------------------
# 主逻辑
# -----------------------------
scores = defaultdict(lambda: defaultdict(int))
videos_map = {}
question_map = {}

with open(INPUT_PROMPT, "r", encoding="utf-8") as f_prompt, \
     open(INPUT_RESULT, "r", encoding="utf-8") as f_result:

    for line_prompt, line_result in zip(f_prompt, f_result):
        item_prompt = json.loads(line_prompt)
        item_result = json.loads(line_result)

        meta = item_prompt["meta"]   # ✅ 从 prompt 里拿
        key = meta["key"]

        a_i = meta["answer_i"]
        a_j = meta["answer_j"]

        response = item_result.get("response", "")
        better = extract_better(response)

        # 初始化
        if key not in question_map:
            question_map[key] = key.split("||")[0]
            videos_map[key] = item_prompt.get("videos", [])

        # 投票（用答案文本）
        if better.strip().startswith("A"):
            scores[key][a_i] += 1
        elif better.strip().startswith("B"):
            scores[key][a_j] += 1
        elif "A" in better and "B" in better:
            scores[key][a_i] += 1
            scores[key][a_j] += 1
        else:
            print("⚠️ parse failed:", repr(better))


# -----------------------------
# 选 best answer
# -----------------------------
output = []

for key in scores:
    if not scores[key]:
        continue

    best_answer = max(scores[key], key=lambda x: scores[key][x])

    output.append({
        "question": question_map[key],
        "best_answer": best_answer,
        "videos": videos_map[key],
        "meta": {
            "scores": scores[key]
        }
    })


# -----------------------------
# 写出
# -----------------------------
with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
    for x in output:
        f.write(json.dumps(x, ensure_ascii=False) + "\n")

print(f"Done. Best answers: {len(output)}")