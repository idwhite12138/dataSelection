import json
import re

# INPUT_PATH = "/disk_10T/projects/mllm/data/data_0317/accurate/best_answer/caimei/judge_27B_triple_high90.jsonl"
INPUT_PATHS = [
    "/disk_10T/projects/mllm/data/data_0317/accurate/best_answer/caimei/judge_27B_triple_high90.jsonl",
    "/disk_10T/projects/mllm/data/data_0317/accurate/best_answer/caimei/judge_9B_triple_low75.jsonl",
    "/disk_10T/projects/mllm/data/data_0317/accurate/best_answer/caimei/judge_9B_diff_3models.jsonl",
]
OUTPUT_PATH = "/disk_10T/projects/mllm/data/data_0317/accurate/best_answer/caimei/questions_all.jsonl"


# -----------------------------
# 工具函数：从 judge response 提取 reason
# -----------------------------
def extract_reason(response_text):
    """
    更鲁棒的 reason 提取：
    - 去 <think>
    - 去 ```json
    - 自动提取 {...} JSON
    """
    try:
        text = response_text.strip()

        # 去 <think>...</think>
        text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)

        # 去 ```json 包裹
        text = text.replace("```json", "").replace("```", "").strip()

        # 提取 JSON 部分（关键）
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if match:
            json_str = match.group(0)
            data = json.loads(json_str)
            return data.get("reason", "").strip()

    except:
        pass

    return ""


# -----------------------------
# 构造 prompt（核心函数）
# -----------------------------
def build_prompt(question, answer, reasons):
    """
    reasons: dict {model_name: reason}
    """

    judge_text = ""
    for k, v in reasons.items():
        if v:
            judge_text += f"- 一种评估观点：{v}\n"

    prompt = f"""<video>
你是煤矿安全监控专家，请基于视频内容重新判断问题。

【问题】
{question}

【已有回答】
{answer}

【补充信息（来自不同评估的分析）】
{judge_text}

【要求】
1. 请重新基于视频进行独立判断，不要依赖已有回答结论
2. 注意不同评估之间可能存在分歧，请自行判断其合理性
3. 判断必须基于“直接可见证据”，避免过度推断（例如不清晰的“持续转动”）
4. 如果证据不足，请明确说明“不确定”并解释原因
5. 给出一个更严谨、可信的最终答案

请直接给出最终答案。"""

    return prompt


# -----------------------------
# 判断是否需要 refine
# -----------------------------
def need_refine(item):
    # return item.get("avg_score", 100) < 70 or item.get("max_diff", 0) > 30
    return True

# -----------------------------
# 主逻辑
# -----------------------------
new_data = []

for input_path in INPUT_PATHS:
    print(f"Processing: {input_path}")

    with open(input_path, "r", encoding="utf-8") as f:
        for line in f:
            item = json.loads(line)

            if not need_refine(item):
                continue

            sample = item["data"]["qwen9B"]["messages"][0]["content"]

            try:
                question = sample.split("【问题】")[-1].split("【模型回答】")[0].strip()
                answer = sample.split("【模型回答】")[-1].strip()
            except:
                continue

            reasons = {}
            for model_name in ["qwen9B", "internvl", "qwen27B"]:
                if model_name in item["data"]:
                    resp = item["data"][model_name]["response"]
                    reasons[model_name] = extract_reason(resp)

            prompt = build_prompt(question, answer, reasons)

            new_item = {
                "messages": [
                    {"role": "user", "content": prompt}
                ],
                "videos": item["data"]["qwen9B"].get("videos", []),
                "meta": {
                    "original_question": question,
                    "original_answer": answer,
                    "judge_scores": {
                        "qwen9B": item.get("qwen9B"),
                        "internvl": item.get("internvl"),
                        "qwen27B": item.get("qwen27B")
                    },
                    "avg_score": item.get("avg_score"),
                    "max_diff": item.get("max_diff")
                }
            }

            new_data.append(new_item)


# 写出 jsonl
with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
    for x in new_data:
        f.write(json.dumps(x, ensure_ascii=False) + "\n")

print(f"Done. Total refine samples: {len(new_data)}")