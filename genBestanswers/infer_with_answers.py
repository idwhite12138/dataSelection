import json
import re
import itertools

INPUT_FILES = [
    "/disk_10T/projects/mllm/data/data_0317/accurate/best_answer/caimei/answers_27B_high90_t0.5.jsonl",
    "/disk_10T/projects/mllm/data/data_0317/accurate/best_answer/caimei/answers_27B_high90_t0.7.jsonl",
    "/disk_10T/projects/mllm/data/data_0317/accurate/best_answer/caimei/answers_27B_high90_t0.9.jsonl"
]

OUTPUT_PATH = "/disk_10T/projects/mllm/data/data_0317/accurate/best_answer/caimei/compare_answers.jsonl"


# -----------------------------
# 清理 response（去 think）
# -----------------------------
def clean_response(text):
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    text = text.replace("```json", "").replace("```", "")
    text = re.sub(r"\n\s*\n", "\n", text)
    return text.strip()


# -----------------------------
# 提取问题
# -----------------------------
def extract_question(text):
    try:
        return text.split("【问题】")[-1].split("【已有回答】")[0].strip()
    except:
        return text.strip()


# -----------------------------
# 提取原始答案
# -----------------------------
def extract_ori_answer(text):
    try:
        return text.split("【已有回答】")[-1].split("【补充信息")[0].strip()
    except:
        return ""


# -----------------------------
# 构造 prompt
# -----------------------------
def build_prompt(question, a, b):
    return f"""<video>
你是煤矿安全监控视频评审专家，请根据视频内容比较两个回答的优劣。

【问题】
{question}

【回答A】
{a}

【回答B】
{b}

【评判标准】
1. 是否与视频内容一致
2. 是否基于“可见证据”，避免过度推断
3. 如果证据不足，是否合理表达“不确定”
4. 推理是否严谨

【要求】
请选择更好的一个回答：

输出格式：
{{"better": "A/B", "reason": "简要原因"}}"""


# -----------------------------
# 读取 & 聚合
# -----------------------------
def load_all_answers(files):
    all_data = {}

    for fpath in files:
        with open(fpath, "r", encoding="utf-8") as f:
            for line in f:
                item = json.loads(line)

                raw_prompt = item["messages"][0]["content"]

                q = extract_question(raw_prompt)
                a = clean_response(item["response"])
                ori_a = clean_response(extract_ori_answer(raw_prompt))
                videos = item.get("videos", [])

                # ✅ key = 问题 + 视频
                video_key = "|".join(videos)
                key = q + "||" + video_key

                if key not in all_data:
                    all_data[key] = {
                        "question": q,
                        "answers": [],
                        "videos": videos
                    }

                    # ✅ 原始答案只加一次
                    if ori_a:
                        all_data[key]["answers"].append(ori_a)

                # ✅ 加生成答案
                all_data[key]["answers"].append(a)

    return all_data


# -----------------------------
# 主流程
# -----------------------------
all_data = load_all_answers(INPUT_FILES)

out = []

for key, data in all_data.items():
    answers = list(dict.fromkeys(data["answers"]))  # ✅ 去重

    # 至少两个答案才比较
    if len(answers) < 2:
        continue

    pairs = list(itertools.combinations(range(len(answers)), 2))

    for i, j in pairs:
        prompt = build_prompt(data["question"], answers[i], answers[j])

        out.append({
            "messages": [
                {"role": "user", "content": prompt}
            ],
            "videos": data["videos"],
            "meta": {
                "key": key,
                "i": i,
                "j": j,
                "answer_i": answers[i],
                "answer_j": answers[j]
            }
        })


# -----------------------------
# 写出
# -----------------------------
with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
    for x in out:
        f.write(json.dumps(x, ensure_ascii=False) + "\n")

print(f"Done. Pairwise samples: {len(out)}")