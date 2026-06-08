import json


# =========================
# 1. 加载规则库
# =========================

with open("rules.json", "r", encoding="utf-8") as f:
    RULE_DB = json.load(f)


# =========================
# 2. 系统Prompt
# =========================

SYSTEM_PROMPT = """
你是煤矿工业视频安全分析专家。

你需要：
1. 识别场景
2. 判断设备运行状态
3. 分析人员行为
4. 根据安全规则进行推理
5. 输出最终风险结论

必须严格依据规则推理，
禁止仅凭经验猜测。
"""


# =========================
# 3. 根据场景获取规则
# =========================

def get_scene_rules(scene_name):
    """
    根据场景名称获取规则
    """

    for scene in RULE_DB:

        if scene["scene"] == scene_name:
            return scene["rules"]

    return []


# =========================
# 4. 规则转Prompt
# =========================

def build_rule_prompt(rules, max_rules=None):
    """
    将规则转成自然语言Prompt
    """

    prompt = "\n【安全规则】\n"

    if max_rules is not None:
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

    return prompt


# =========================
# 5. 构建完整Prompt
# =========================

def build_full_prompt(
    scene_name,
    question,
    max_rules=4
):
    """
    构建最终Prompt
    """

    # 获取规则
    rules = get_scene_rules(scene_name)

    # 构建规则Prompt
    rule_prompt = build_rule_prompt(
        rules,
        max_rules=max_rules
    )

    # 推理步骤
    reasoning_prompt = """
请严格按照以下步骤推理：

Step1：识别当前场景
Step2：判断设备运行状态
Step3：识别人员行为
Step4：匹配安全规则
Step5：输出风险结论
"""

    # 拼接最终Prompt
    final_prompt = f"""
{SYSTEM_PROMPT}

【当前场景】
{scene_name}

{rule_prompt}

{reasoning_prompt}

【问题】
{question}
"""

    return final_prompt


# =========================
# 6. 示例
# =========================

if __name__ == "__main__":

    scene = "采煤"

    question = """
视频中是否存在危险行为？
请说明原因。
"""

    prompt = build_full_prompt(
        scene_name=scene,
        question=question,
        max_rules=3
    )

    print(prompt)