import json

INPUT_PATH = "/disk_10T/projects/mllm/data/data_0317/accurate/best_answer/caimei/best_answers.jsonl"
OUTPUT_PATH = "/disk_10T/projects/mllm/data/data_0317/accurate/best_answer/caimei/best_judge.jsonl"


def build_prompt(question, answer):
    return f"""<video>
你是煤矿安全监控视频评审专家，请根据视频内容评估模型回答的正确性与合理性。

请给出 0~100 的评分：

评分标准：
90–100：完全正确，与视频高度一致，推理合理
75–89：基本正确，有轻微遗漏或表达问题
60–74：部分正确，但存在明显缺失
40–59：多数内容不正确
0–39：完全错误或与视频无关

要求：
1. 必须结合视频内容判断
2. 评分必须是整数
3. 只输出JSON，不要输出其它内容

输出格式：
{{"score":0-100,"reason":"简要原因"}}

【问题】
{question}

【模型回答】
{answer}
"""


out = []

with open(INPUT_PATH, "r", encoding="utf-8") as f:
    for line in f:
        item = json.loads(line)

        question = item["question"]
        answer = item["best_answer"]
        videos = item.get("videos", [])

        prompt = build_prompt(question, answer)

        out.append({
            "messages": [
                {"role": "user", "content": prompt}
            ],
            "videos": videos,
            # "meta": item.get("meta", {})
        })


with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
    for x in out:
        f.write(json.dumps(x, ensure_ascii=False) + "\n")

print("Done")