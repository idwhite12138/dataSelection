import json
import argparse
from tqdm import tqdm


# ======================
# Load Rule DB
# ======================

RULE_PATH = "/disk_10T/projects/mllm/tools_wzm/dataSelection/judge/rule.json"

with open(RULE_PATH, "r", encoding="utf-8") as f:
    RULE_DB = json.load(f)


# ======================
# Judge Prompt
# ======================

JUDGE_PROMPT = """
你是煤矿工业视频安全评审专家。

请结合：
1. 视频内容
2. 工业安全规则
3. 问题要求

综合评估模型回答的质量。

--------------------------------------------------
【当前场景】
--------------------------------------------------

{scene}

--------------------------------------------------
【评分维度】
--------------------------------------------------

1. visual_score（视频理解评分）

评估模型是否正确识别：

- 场景
- 设备类型
- 设备状态
- 人员行为
- 空间关系
- 时间信息

评分标准：

90-100：
视频理解完全正确

75-89：
基本正确，存在轻微遗漏

60-74：
部分正确

40-59：
多数内容错误

0-39：
完全错误


--------------------------------------------------

2. rule_score（规则一致性评分）

评估模型是否符合煤矿安全规则：

- 是否正确理解危险行为
- 是否正确应用安全规则
- 是否存在违反规则的错误推理

评分标准：

90-100：
规则理解完全正确

75-89：
规则基本正确

60-74：
存在部分规则错误

40-59：
规则逻辑明显错误

0-39：
规则严重错误


--------------------------------------------------

3. reasoning_score（推理逻辑评分）

评估模型分析过程：

- 是否逻辑合理
- 是否存在前后矛盾
- 分析是否支持最终结论
- 是否存在无依据推断

评分标准：

90-100：
推理完整且逻辑严谨

75-89：
推理基本合理

60-74：
部分推理存在问题

40-59：
逻辑明显混乱

0-39：
推理严重错误


--------------------------------------------------

4. response_score（回答有效性评分）

评估模型回答是否真正回答了问题：

- 是否与问题相关
- 是否回答完整
- 是否存在明显废话
- 是否存在拒答或无意义输出
- 是否给出明确结论

评分标准：

90-100：
回答完整且高度相关

75-89：
基本回答问题

60-74：
部分回答问题

40-59：
回答不完整或偏题

0-39：
未有效回答问题


--------------------------------------------------
【最终总分】
--------------------------------------------------

请综合以上维度给出最终分数：

- visual_score 权重：0.35
- rule_score 权重：0.35
- reasoning_score 权重：0.20
- response_score 权重：0.10

final_score 必须严格依据加权公式计算，并四舍五入为整数。

--------------------------------------------------
【要求】
--------------------------------------------------

1. 必须结合视频内容评分
2. 必须结合工业规则评分
3. 所有分数必须是整数
4. 只输出 JSON
5. 不允许输出额外解释

--------------------------------------------------
【输出格式】
--------------------------------------------------

{{
  "visual_score": 0-100,
  "rule_score": 0-100,
  "reasoning_score": 0-100,
  "response_score": 0-100,
  "final_score": 0-100,
  "reason": "简要说明"
}}

--------------------------------------------------
【工业安全规则】
--------------------------------------------------

{rules}

--------------------------------------------------
【问题】
--------------------------------------------------

{question}

--------------------------------------------------
【模型回答】
--------------------------------------------------

{answer}
"""


# ======================
# Utils
# ======================

def extract_question(messages):

    for m in messages:

        if m["role"] == "user":
            return m["content"]

    return None


def extract_answer(messages, response):

    # 优先使用 response 字段
    if response:
        return remove_think(response)

    for m in messages:

        if m["role"] == "assistant":
            return remove_think(m["content"])

    return ""


def remove_think(text):

    if text is None:
        return ""

    if "</think>" in text:
        return text.split("</think>")[-1].strip()

    return text.strip()


def fix_video_position(text: str):

    if "<video>" not in text:
        return "<video>\n" + text

    text = text.replace("<video>", "").strip()

    return "<video>\n" + text


# ======================
# Scene Parse
# ======================

def parse_scene(video_path):

    video_path = video_path.lower()

    if "caimei" in video_path:
        return "采煤"

    elif "juejin" in video_path:
        return "掘进"

    elif "pidai" in video_path:
        return "主运巷道"

    return "未知场景"


# ======================
# Get Scene Rules
# ======================

def get_scene_rules(scene_name):

    for scene in RULE_DB:

        if scene["scene"] == scene_name:
            return scene["rules"]

    return []


# ======================
# Build Rule Prompt
# ======================

def build_rule_prompt(
        rules,
        max_rules=4
):

    if len(rules) == 0:
        return "无可用工业安全规则"

    prompt = ""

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


# ======================
# Core
# ======================

def build_infer_data(input_path, output_path):

    with open(input_path, "r", encoding="utf-8") as fin, \
         open(output_path, "w", encoding="utf-8") as fout:

        for line in tqdm(fin):

            data = json.loads(line)

            question = extract_question(
                data["messages"]
            )

            answer = extract_answer(
                data["messages"],
                data.get("response", None)
            )

            if question is None:
                continue

            # ======================
            # Parse Scene
            # ======================

            video_path = data["videos"][0]

            scene_name = parse_scene(video_path)

            # ======================
            # Build Rules
            # ======================

            scene_rules = get_scene_rules(
                scene_name
            )

            rules_prompt = build_rule_prompt(
                scene_rules,
                max_rules=4
            )

            # ======================
            # Build Judge Prompt
            # ======================

            judge_text = JUDGE_PROMPT.format(
                scene=scene_name,
                rules=rules_prompt,
                question=question.replace("<video>", "").strip(),
                answer=answer
            )

            judge_text = fix_video_position(
                judge_text
            )

            # ======================
            # Infer Sample
            # ======================

            infer_sample = {

                "messages": [
                    {
                        "role": "user",
                        "content": judge_text
                    }
                ],

                "videos": data["videos"]
            }

            fout.write(
                json.dumps(
                    infer_sample,
                    ensure_ascii=False
                ) + "\n"
            )

    print("✅ Judge infer 数据生成完成:", output_path)


# ======================
# CLI
# ======================

def run(args):

    build_infer_data(
        input_path=args.input,
        output_path=args.output
    )


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input",
        default="/disk_10T/projects/mllm/data/data_0317/accurate/paper/qwen3.5-27B/video_pidai_rules_answer.jsonl"
    )

    parser.add_argument(
        "--output",
        default="/disk_10T/projects/mllm/data/data_0317/accurate/paper/qwen3.5-27B/judge_video_pidai.jsonl"
    )

    args = parser.parse_args()

    run(args)