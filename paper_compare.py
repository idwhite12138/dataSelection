import json
from tqdm import tqdm

# =========================
# 配置区
# =========================

# 两个模型的评测结果文件
score_file_1 = "/disk_10T/projects/mllm/data/data_0317/accurate/paper/judge/score_internvl3.5-38B_video_caimei.jsonl"
score_file_2 = "/disk_10T/projects/mllm/data/data_0317/accurate/paper/judge/score_qwen3.5-27B_video_caimei.jsonl"

# 输出SFT数据
output_file = "/disk_10T/projects/mllm/data/data_0317/accurate/paper/select/video_caimei.jsonl"

# 分数阈值
MIN_AVG_SCORE = 85          # 平均分最低要求
MIN_SINGLE_SCORE = 80       # 单模型最低分要求
MAX_SCORE_GAP = 10          # 两模型分差最大允许值

# 是否要求两个模型都高分
REQUIRE_BOTH_HIGH = True


# =========================
# 工具函数
# =========================

import re
import json

def parse_score(item):
    """
    兼容：
    1. Qwen3 think格式
    2. InternVL纯JSON格式
    """

    try:
        text = item["response"].strip()

        # 去掉 think
        text = re.sub(
            r"<think>.*?</think>",
            "",
            text,
            flags=re.DOTALL
        ).strip()

        # 提取 JSON
        start = text.find("{")
        end = text.rfind("}")

        if start == -1 or end == -1:
            return None

        json_text = text[start:end + 1]

        resp = json.loads(json_text)

        return {
            "visual_score": int(resp.get("visual_score", 0)),
            "rule_score": int(resp.get("rule_score", 0)),
            "reasoning_score": int(resp.get("reasoning_score", 0)),
            "response_score": int(resp.get("response_score", 0)),
            "final_score": int(resp.get("final_score", 0)),
            "reason": resp.get("reason", "")
        }

    except Exception as e:
        print("parse error:", e)
        return None


def extract_original_qa(messages):
    """
    从 judge prompt 中提取：
    1. 原始问题
    2. 原始模型回答

    最终转成SFT格式
    """

    user_prompt = messages[0]["content"]

    split_token = "--------------------------------------------------\n【模型回答】\n--------------------------------------------------"

    if split_token not in user_prompt:
        return None, None

    prompt_part, answer_part = user_prompt.split(split_token)

    answer_part = answer_part.strip()

    # 如果原始没有 think，就补一个空 think（或保留结构）
    answer_part = (
        "<think>\n\n</think>\n\n"
        + answer_part
    )

    # 提取真正的问题部分
    q_token = "--------------------------------------------------\n【问题】\n--------------------------------------------------"

    if q_token in prompt_part:
        question = prompt_part.split(q_token)[-1].strip()
    else:
        question = prompt_part

    return question, answer_part


def build_sft_item(question, answer, video_path):
    """
    转换成SFT格式
    """

    return {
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
        "videos": [video_path]
    }


# =========================
# 读取文件
# =========================

data1 = []
with open(score_file_1, "r", encoding="utf-8") as f:
    for line in f:
        data1.append(json.loads(line))

data2 = []
with open(score_file_2, "r", encoding="utf-8") as f:
    for line in f:
        data2.append(json.loads(line))

assert len(data1) == len(data2), "两个文件长度不一致"


# =========================
# 开始筛选
# =========================

selected = []

for item1, item2 in tqdm(zip(data1, data2), total=len(data1)):

    score1 = parse_score(item1)
    score2 = parse_score(item2)

    if score1 is None or score2 is None:
        continue

    final1 = score1["final_score"]
    final2 = score2["final_score"]

    avg_score = (final1 + final2) / 2
    score_gap = abs(final1 - final2)

    # =========================
    # 筛选逻辑
    # =========================

    # 平均分过滤
    if avg_score < MIN_AVG_SCORE:
        continue

    # 单模型最低分
    if REQUIRE_BOTH_HIGH:
        if final1 < MIN_SINGLE_SCORE or final2 < MIN_SINGLE_SCORE:
            continue

    # 两模型分歧过大
    if score_gap > MAX_SCORE_GAP:
        continue

    # =========================
    # 构造SFT数据
    # =========================

    try:
        question, answer = extract_original_qa(item1["messages"])

        if question is None:
            continue

        video_path = item1["videos"][0]

        sft_item = build_sft_item(
            question=question,
            answer=answer,
            video_path=video_path
        )

        selected.append(sft_item)

    except Exception as e:
        print("skip:", e)
        continue


# =========================
# 保存
# =========================

with open(output_file, "w", encoding="utf-8") as f:
    for item in selected:
        f.write(json.dumps(item, ensure_ascii=False) + "\n")

print("=" * 50)
print(f"原始数据量: {len(data1)}")
print(f"筛选后数据量: {len(selected)}")
print(f"保存路径: {output_file}")
print("=" * 50)