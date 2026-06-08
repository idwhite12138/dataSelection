import json
import re

input_path = "/disk_10T/projects/mllm/data/data_0317/accurate/qwen3_5_27B/answer_video_pidai.jsonl"
output_path = "/disk_10T/projects/mllm/data/data_0317/accurate/qwen3_5_27B/choice_sft_video_pidai.jsonl"


# =========================================
# 提取答案
# =========================================

def extract_answer(response):

    # 匹配 A/B/C/D
    match = re.search(r"\b([A-D])\b", response)

    if match:
        return match.group(1)

    return None


# =========================================
# 提取分析内容
# =========================================

def extract_analysis(response):

    # 删除 think
    response = re.sub(
        r"<think>.*?</think>",
        "",
        response,
        flags=re.DOTALL
    ).strip()

    # 删除开头答案字母
    response = re.sub(
        r"^[A-D][，,:： ]*",
        "",
        response
    )

    return response.strip()


# =========================================
# 构造标准答案
# =========================================

def build_assistant_content(
        analysis,
        answer
):

    return (
        f"分析：{analysis}\n\n"
        f"答案：{answer}"
    )


# =========================================
# 处理数据
# =========================================

results = []

with open(input_path, "r", encoding="utf-8") as f:

    for line in f:

        item = json.loads(line)

        response = item.get("response", "")

        messages = item.get("messages", [])

        videos = item.get("videos", [])

        if len(messages) < 1:
            continue

        user_msg = messages[0]["content"]

        # 提取答案
        answer = extract_answer(response)

        # 提取分析
        analysis = extract_analysis(response)

        # 如果没有答案
        if answer is None:

            # 可选：跳过开放问题
            continue

        # 构建 assistant
        assistant_content = build_assistant_content(
            analysis,
            answer
        )

        sample = {
            "messages": [
                {
                    "role": "user",
                    "content": user_msg
                },
                {
                    "role": "assistant",
                    "content": assistant_content
                }
            ],
            "videos": videos
        }

        results.append(sample)


# =========================================
# 保存
# =========================================

with open(output_path, "w", encoding="utf-8") as f:

    for item in results:

        f.write(
            json.dumps(
                item,
                ensure_ascii=False
            ) + "\n"
        )

print(f"转换完成，共 {len(results)} 条")
