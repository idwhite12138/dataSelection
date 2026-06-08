import json
import re
from collections import defaultdict, Counter

def extract_question(content):
    if "【问题】" not in content:
        return None

    q_part = content.split("【问题】")[-1]

    # 如果有【模型回答】，截断
    if "【模型回答】" in q_part:
        q_part = q_part.split("【模型回答】")[0]

    return q_part.strip()

def extract_answer(content):
    # 提取【模型回答】后的内容
    if "【模型回答】" in content:
        return content.split("【模型回答】")[-1].strip().split("\n")[0]
    return None

def clean_response(text):
    # 删除 <think>...</think>（跨行）
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    return text

def extract_score_reason(response_str):
    if not response_str:
        return None, None

    # 1. 去掉 think
    text = re.sub(r"<think>.*?</think>", "", response_str, flags=re.S)

    # 2. 找所有 JSON 块
    candidates = re.findall(r'\{[^{}]*\}', text, re.S)

    for c in candidates:
        try:
            data = json.loads(c)

            if "score" in data:
                score = data["score"]

                # 3. 强制转 int（防 "95" 这种字符串）
                try:
                    score = int(score)
                except:
                    return None, None

                return score, data.get("reason")

        except:
            continue

    return None, None

def build_map(file_path):
    data_map = {}

    with open(file_path, "r") as f:
        for line in f:
            item = json.loads(line)

            video = item["videos"][0]
            question = extract_question(item["messages"][0]["content"])
            answer = extract_answer(item["messages"][0]["content"])
            score, reason = extract_score_reason(item["response"].split("\n\n")[-1])

            key = (video, question)

            data_map[key] = {
                "score": score,
                "reason": reason,
                "answer": answer
            }

    return data_map


# ====== 读取两个结果 ======
old_map = build_map("/disk_10T/projects/mllm/data/data_0317/accurate/qwen3_5_27B/score_qwen3_5_27B_video_caimei.jsonl")
new_map = build_map("/disk_10T/projects/mllm/tools_wzm/dataSelection/genBestanswers/qwen35_27B/best_score.jsonl")


# ====== 对齐 & 输出 ======
compare_results = []
diff_scores = []

for key in old_map:
    if key not in new_map:
        continue

    old = old_map[key]
    new = new_map[key]

    compare_results.append({
        "video": key[0],
        "question": key[1],
        "old_answer":old["answer"],
        "new_answer": new["answer"],
        "old_score": old["score"],
        "new_score": new["score"],
        "old_reason": old["reason"],
        "new_reason": new["reason"]
    })

    if new["score"] is None or old["score"] is None:
        continue

    diff_scores.append(new["score"] - old["score"])


# ====== 输出对比 ======
with open("compare.jsonl", "w") as f:
    for item in compare_results:
        f.write(json.dumps(item, ensure_ascii=False) + "\n")


# ====== 统计分布 ======

print("\n=== 分数分布（旧）===")
old_dist = Counter([v["score"] for v in old_map.values()])
print(old_dist)

print("\n=== 分数分布（新）===")
new_dist = Counter([v["score"] for v in new_map.values()])
print(new_dist)

print("\n=== 分数变化分布（new - old）===")
diff_dist = Counter(diff_scores)
print(diff_dist)