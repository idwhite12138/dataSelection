import json
from tqdm import tqdm


input_path = "/disk_10T/projects/mllm/data/data_0317/accurate/ori/qwen3_score_pidai_video.jsonl"     # 你的原始文件
output_path = "/disk_10T/projects/mllm/data/data_0317/accurate/ori/video_pidai_noanswer.jsonl"    # 输出


def extract_question(messages):
    """
    提取 user 问题
    """
    for m in messages:
        if m["role"] == "user":
            return m["content"]
    return None

def fix_video_position(text: str):
    """
    保证 <video> 在 content 最开头
    """

    if "<video>" not in text:
        return text

    # 删除所有 <video>
    text = text.replace("<video>", "").strip()

    # 放到最前面
    return "<video>" + text

with open(input_path, "r", encoding="utf-8") as fin, \
     open(output_path, "w", encoding="utf-8") as fout:

    for line in tqdm(fin):
        data = json.loads(line)

        question = extract_question(data["messages"])
        video = data["videos"][0]

        if question is None:
            continue

        infer_sample = {
            "messages": [
                {
                    "role": "user",
                    "content": fix_video_position(question)
                }
            ],
            "videos": [video]
        }

        fout.write(json.dumps(infer_sample, ensure_ascii=False) + "\n")

print("✅ infer 数据生成完成:", output_path)