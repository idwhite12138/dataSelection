import json

input_path = "/disk_10T/projects/mllm/data/data_0129/test/json/video_juejin.json"
output_path = "/disk_10T/projects/mllm/data/data_0129/test/jsonl/video_juejin_noanswer.jsonl"

with open(input_path, "r", encoding="utf-8") as f:
    data = json.load(f)

results = []

for item in data:

    video_path = item["source"]
    source_id = item["name"]
    scene = item.get("scene", "")
    duration = item.get("duration", 0)
    violation = item.get("sel_condition", {}).get("violation", 0)

    qas = item.get("qas", [])

    for qa_version in qas:

        issues = qa_version.get("issue", [])

        for q in issues:

            q_type = q.get("type", "未知类型")
            question = q.get("question", "")
            correct = q.get("correct", "")

            # 收集选项
            options = []
            for key in ["A", "B", "C", "D", "E"]:
                if key in q:
                    options.append(f"{key}. {q[key]}")

            option_text = "\n".join(options)

            user_content = (
                "<video>请回答以下选择题：\n"
                f"问题：{question}\n"
                f"{option_text}"
            )

            sample = {
                "messages": [
                    {
                        "role": "user",
                        "content": user_content
                    },
                    # {
                    #     "role": "assistant",
                    #     "content": correct
                    # }
                ],
                "videos": [video_path],
                "question_type": q_type
            }

            results.append(sample)

with open(output_path, "w", encoding="utf-8") as f:
    for item in results:
        f.write(json.dumps(item, ensure_ascii=False) + "\n")

print(f"转换完成，共生成 {len(results)} 条数据")
