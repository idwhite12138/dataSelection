import json
import re

INPUT_PATH = "/disk_10T/projects/mllm/data/data_0317/accurate/best_answer/caimei/best_score.jsonl"
OUTPUT_PATH = "/disk_10T/projects/mllm/data/data_0317/accurate/best_answer/caimei/swift_sft.jsonl"

SCORE_THRESHOLD = 90  # 只保留高质量数据


# -----------------------------
# 提取 score & reason
# -----------------------------
def extract_score_reason(text):
    try:
        text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
        text = text.replace("```json", "").replace("```", "").strip()

        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1:
            data = json.loads(text[start:end+1])
            return data.get("score"), data.get("reason", "")
    except:
        pass
    return None, ""


# -----------------------------
# 提取 question / answer
# -----------------------------
def extract_qa(content):
    try:
        question = content.split("【问题】")[-1].split("【模型回答】")[0].strip()
        answer = content.split("【模型回答】")[-1].strip()
        return question, answer
    except:
        return None, None


# -----------------------------
# 主逻辑
# -----------------------------
new_data = []

with open(INPUT_PATH, "r", encoding="utf-8") as f:
    for line in f:
        item = json.loads(line)

        # 取 judge 输出
        response = item.get("response", "")
        score, reason = extract_score_reason(response)

        if score is None or score < SCORE_THRESHOLD:
            continue  # ❌ 过滤低质量

        # 取原始 QA
        messages = item.get("messages", [])
        if not messages:
            continue

        content = messages[0]["content"]
        question, answer = extract_qa(content)

        if not question or not answer:
            continue

        # 构造 Swift SFT 数据
        new_item = {
            "messages": [
                {
                    "role": "user",
                    "content": f"<video>\n{question}"
                },
                {
                    "role": "assistant",
                    "content": answer
                }
            ],
            "videos": item.get("videos", [])
        }

        new_data.append(new_item)


# -----------------------------
# 写出
# -----------------------------
with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
    for x in new_data:
        f.write(json.dumps(x, ensure_ascii=False) + "\n")

print(f"Done. SFT data: {len(new_data)}")