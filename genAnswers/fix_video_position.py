import json
from tqdm import tqdm

input_path = "/disk_10T/projects/mllm/data/data_0317/accurate/ori/video_caimei_noanswer.jsonl"
output_path = "/disk_10T/projects/mllm/data/data_0317/accurate/ori/video_caimei_noanswer_fixed.jsonl"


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

        for msg in data["messages"]:
            if msg["role"] == "user":
                msg["content"] = fix_video_position(msg["content"])

        fout.write(json.dumps(data, ensure_ascii=False) + "\n")

print("✅ <video> 位置修复完成:", output_path)