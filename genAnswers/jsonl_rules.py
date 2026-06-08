import json
from tqdm import tqdm


# =====================================
# Path
# =====================================

input_path = "/disk_10T/projects/mllm/data/data_0317/accurate/paper/ori/video_pidai_noanswer.jsonl"

output_path = "/disk_10T/projects/mllm/data/data_0317/accurate/paper/ori/video_pidai_rules.jsonl"

rule_path = "/disk_10T/projects/mllm/tools_wzm/dataSelection/testModel/knowledge/rule.json"


# =====================================
# Load Rule DB
# =====================================

with open(rule_path, "r", encoding="utf-8") as f:
    RULE_DB = json.load(f)


# =====================================
# Parse Scene
# =====================================

def parse_scene(video_path):

    video_path = video_path.lower()

    if "caimei" in video_path:
        return "采煤"

    elif "juejin" in video_path:
        return "掘进"

    elif "pidai" in video_path:
        return "主运巷道"

    return "未知场景"


# =====================================
# Get Scene Rules
# =====================================

def get_scene_rules(scene_name):

    for scene in RULE_DB:

        if scene["scene"] == scene_name:
            return scene["rules"]

    return []


# =====================================
# Build Rule Prompt
# =====================================

def build_rule_prompt(
        rules,
        max_rules=4
):

    if len(rules) == 0:
        return "无可用工业安全规则"

    prompt = "\n【工业安全规则】\n"

    rules = rules[:max_rules]

    for idx, rule in enumerate(rules):

        prompt += f"""
规则{idx + 1}：
{rule["rule_name"]}

触发条件：
"""

        for cond in rule["trigger_conditions"]:
            prompt += f"- {cond}\n"

        prompt += f"""
风险等级：
{rule["risk_level"]}

规则逻辑：
{rule["decision_logic"]}

"""

    return prompt.strip()


# =====================================
# Extract Question
# =====================================

def extract_question(messages):

    for m in messages:

        if m["role"] == "user":
            return m["content"]

    return None


# =====================================
# Fix <video>
# =====================================

def fix_video_position(text: str):

    if "<video>" not in text:
        return "<video>\n" + text

    # 删除所有 <video>
    text = text.replace("<video>", "").strip()

    # 放到最前面
    return "<video>\n" + text


# =====================================
# Build Final Prompt
# =====================================

def build_final_prompt(
        question,
        scene_name,
        rule_prompt
):

    question = question.replace(
        "<video>",
        ""
    ).strip()

    final_prompt = f"""
你是煤矿工业视频安全分析专家。

你需要结合视频与安全规则进行推理分析并简洁回答问题。

必须严格依据规则推理，
禁止仅凭经验猜测。

【当前场景】
{scene_name}

{rule_prompt}

请简洁分析关键依据，
最后直接输出正确选项。

输出格式：
分析：xxx
答案：A/B/C/D

【问题】
{question}


"""

    return fix_video_position(
        final_prompt.strip()
    )


# =====================================
# Main
# =====================================

with open(input_path, "r", encoding="utf-8") as fin, \
     open(output_path, "w", encoding="utf-8") as fout:

    for line in tqdm(fin):

        data = json.loads(line)

        question = extract_question(
            data["messages"]
        )

        video = data["videos"][0]

        if question is None:
            continue

        # =====================================
        # Scene
        # =====================================

        scene_name = parse_scene(video)

        # =====================================
        # Rules
        # =====================================

        scene_rules = get_scene_rules(
            scene_name
        )

        rule_prompt = build_rule_prompt(
            scene_rules,
            max_rules=4
        )

        # =====================================
        # Final Prompt
        # =====================================

        final_prompt = build_final_prompt(
            question=question,
            scene_name=scene_name,
            rule_prompt=rule_prompt
        )

        # =====================================
        # Infer Sample
        # =====================================

        infer_sample = {

            "messages": [
                {
                    "role": "user",
                    "content": final_prompt
                }
            ],

            "videos": [video]
        }

        fout.write(
            json.dumps(
                infer_sample,
                ensure_ascii=False
            ) + "\n"
        )

print("✅ infer 数据生成完成:", output_path)