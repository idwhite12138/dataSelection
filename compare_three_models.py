import json
import re
from tqdm import tqdm

# ===============================
# 输入（新增 third judge）
# ===============================
qwen_file = "/disk_10T/projects/mllm/data/data_0317/accurate/qwen3_5_9B/score_qwen3_5_9B_video_caimei.jsonl"
internvl_file = "/disk_10T/projects/mllm/data/data_0317/accurate/qwen3_5_9B/score_internvl3_8B_video_caimei.jsonl"
third_file = "/disk_10T/projects/mllm/data/data_0317/accurate/qwen3_5_9B/score_qwen3_5_27B_video_caimei.jsonl"   

# ===============================
# 输出
# ===============================
diff_file = "/disk_10T/projects/mllm/data/data_0317/accurate/best_answer/caimei/judge_9B_diff_3models.jsonl"
agree_file = "/disk_10T/projects/mllm/data/data_0317/accurate/best_answer/caimei/judge_9B_agree_3models.jsonl"

triple_high_file = "/disk_10T/projects/mllm/data/data_0317/accurate/best_answer/caimei/judge_9B_triple_high90.jsonl"
triple_low_file = "/disk_10T/projects/mllm/data/data_0317/accurate/best_answer/caimei/judge_9B_triple_low75.jsonl"

# ===============================
# 阈值
# ===============================
DIFF_THRESHOLD = 10
HIGH_TH = 90
LOW_TH = 75


# ------------------------------------------------
# 提取 score
# ------------------------------------------------
def extract_score(resp):

    if resp is None:
        return None

    match = re.search(r"\{.*?\}", resp, re.S)
    if not match:
        return None

    try:
        obj = json.loads(match.group())
        return obj.get("score")
    except:
        return None


# ------------------------------------------------
# 唯一 key
# ------------------------------------------------
def build_key(data):

    video = data["videos"][0]

    question = ""
    for m in data["messages"]:
        if m["role"] == "user":
            question = m["content"]
            break

    return video + "||" + question


# ------------------------------------------------
# 加载
# ------------------------------------------------
def load_scores(path):

    table = {}

    with open(path, encoding="utf-8") as f:
        for line in tqdm(f, desc=f"Loading {path}"):

            data = json.loads(line)
            key = build_key(data)
            score = extract_score(data.get("response"))

            if score is not None:
                table[key] = (score, data)

    print(f"Loaded {len(table)} samples")
    return table


# ===============================
# 主流程
# ===============================
qwen_scores = load_scores(qwen_file)
internvl_scores = load_scores(internvl_file)
third_scores = load_scores(third_file)

common_keys = (
    set(qwen_scores)
    & set(internvl_scores)
    & set(third_scores)
)

print("\n✅ Common samples:", len(common_keys))

diff_cnt = agree_cnt = 0
triple_agree_cnt = triple_high_cnt = triple_low_cnt = 0


with open(diff_file, "w", encoding="utf-8") as fdiff, \
     open(agree_file, "w", encoding="utf-8") as fagree, \
     open(triple_high_file, "w", encoding="utf-8") as fhigh, \
     open(triple_low_file, "w", encoding="utf-8") as flow:

    for k in tqdm(common_keys):

        q_score, data1 = qwen_scores[k]
        i_score, data2 = internvl_scores[k]
        t_score, data3 = third_scores[k]

        scores = [q_score, i_score, t_score]

        max_diff = max(scores) - min(scores)
        avg_score = sum(scores) / 3

        out = {
            "qwen9B": q_score,
            "internvl": i_score,
            "qwen27B": t_score,
            "avg_score": avg_score,
            "max_diff": max_diff,
            "data": {"qwen9B": data1, "internvl": data2, "qwen27B": data3}
        }

        # ----------------------
        # 差异 / 一致
        # ----------------------
        if max_diff >= DIFF_THRESHOLD:
            fdiff.write(json.dumps(out, ensure_ascii=False) + "\n")
            diff_cnt += 1
        else:
            fagree.write(json.dumps(out, ensure_ascii=False) + "\n")
            agree_cnt += 1

        # ----------------------
        # 三方高分
        # ----------------------
        if max_diff <= DIFF_THRESHOLD and avg_score >= HIGH_TH:
            fhigh.write(json.dumps(out, ensure_ascii=False) + "\n")
            triple_high_cnt += 1

        # ----------------------
        # 三方低分
        # ----------------------
        if max_diff <= DIFF_THRESHOLD and avg_score <= LOW_TH:
            flow.write(json.dumps(out, ensure_ascii=False) + "\n")
            triple_low_cnt += 1


# ===============================
# 统计
# ===============================
print("\n===== Statistics =====")
print("差异样本:", diff_cnt)
print("一致样本:", agree_cnt)
print("三方高分(>=90):", triple_high_cnt)
print("三方低分(<=75):", triple_low_cnt)