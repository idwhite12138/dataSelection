
import json


# =====================================
# 1. 路径配置
# =====================================

input_path = "/disk_10T/projects/mllm/data/data_0129/test/json/video_caimei.json"

output_path = "/disk_10T/projects/mllm/data/data_0129/test/jsonl/video_caimei_rule_prompt.jsonl"

rule_path = "/disk_10T/projects/mllm/tools_wzm/dataSelection/testModel/knowledge/rule.json"


# =====================================
# 2. 加载规则库
# =====================================

with open(rule_path, "r", encoding="utf-8") as f:
    RULE_DB = json.load(f)


# =====================================
# 3. 系统 Prompt
# =====================================

SYSTEM_PROMPT = """
你是煤矿工业视频安全分析专家。

你需要结合视频与安全规则进行推理分析并简洁回答问题。

必须严格依据规则推理，
禁止仅凭经验猜测。
"""


# =====================================
# 4. 根据场景获取规则
# =====================================

def get_scene_rules(scene_name):

    for scene in RULE_DB:

        if scene["scene"] == scene_name:
            return scene["rules"]

    return []


# =====================================
# 5. 规则转 Prompt
# =====================================

def build_rule_prompt(rules, max_rules=4):

    prompt = "\n【安全规则】\n"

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


# =====================================
# 6. 不同任务类型的推理提示
# =====================================

def build_task_prompt(question_type):

    task_prompt_map = {

        "设备状态识别":
        """
重点关注设备是否处于运行、停止或异常状态。
需要结合设备运动特征进行判断。
""",

        "行为类型识别":
        """
重点关注人员动作行为。
需要区分行走、触碰、攀爬、冲洗等行为。
""",

        "不安全行为识别":
        """
需要结合煤矿安全规则，
重点分析人员行为是否存在违规风险。
""",

        "空间位置识别":
        """
重点分析人员与设备之间的空间关系，
包括旁边、上方、内部等位置关系。
""",

        "行为发生时间检测":
        """
重点分析行为发生的时间区间，
结合视频时序信息进行判断。
"""
    }

    return task_prompt_map.get(
        question_type,
        "请结合视频内容进行综合分析。"
    )


# =====================================
# 7. 构建完整 Prompt
# =====================================

def build_full_prompt(
        scene_name,
        question_type,
        question,
        option_text,
        max_rules=4
):

    # 场景规则
    rules = get_scene_rules(scene_name)

    # 规则 Prompt
    rule_prompt = build_rule_prompt(
        rules,
        max_rules=max_rules
    )

    # 任务 Prompt
    task_prompt = build_task_prompt(question_type)

    # 推理步骤
    reasoning_prompt = """
请简洁分析关键依据，
最后直接输出正确选项。

输出格式：
分析：xxx
答案：A/B/C/D
"""

    # 最终 Prompt
    final_prompt = f"""
{SYSTEM_PROMPT}

【当前场景】
{scene_name}

【任务类型】
{question_type}

【任务提示】
{task_prompt}

{rule_prompt}

{reasoning_prompt}

【问题】
{question}

{option_text}
"""

    return final_prompt.strip()


# =====================================
# 8. 加载数据
# =====================================

with open(input_path, "r", encoding="utf-8") as f:
    data = json.load(f)


results = []


# =====================================
# 9. 构建 jsonl
# =====================================

for item in data:

    video_path = item["source"]

    source_id = item["name"]

    scene = item.get("scene", "")

    duration = item.get("duration", 0)

    violation = item.get(
        "sel_condition",
        {}
    ).get(
        "violation",
        0
    )

    qas = item.get("qas", [])

    for qa_version in qas:

        issues = qa_version.get("issue", [])

        for q in issues:

            question_type = q.get(
                "type",
                "未知类型"
            )

            question = q.get(
                "question",
                ""
            )

            correct = q.get(
                "correct",
                ""
            )

            # =================================
            # 收集选项
            # =================================

            options = []

            for key in ["A", "B", "C", "D", "E"]:

                if key in q:
                    options.append(
                        f"{key}. {q[key]}"
                    )

            option_text = "\n".join(options)

            # =================================
            # 构建完整 Prompt
            # =================================

            full_prompt = build_full_prompt(
                scene_name=scene,
                question_type=question_type,
                question=question,
                option_text=option_text,
                max_rules=4
            )

            # =================================
            # 构建 sample
            # =================================

            sample = {

                "messages": [
                    {
                        "role": "user",
                        "content": f"<video>\n{full_prompt}"
                    }

                    # 如果要 SFT 训练：
                    # ,
                    # {
                    #     "role": "assistant",
                    #     "content": correct
                    # }
                ],

                "videos": [
                    video_path
                ],

                "question_type": question_type,

                # "scene": scene,

                # "violation": violation,

                # "source_id": source_id,

                # "duration": duration
            }

            results.append(sample)


# =====================================
# 10. 保存 jsonl
# =====================================

with open(output_path, "w", encoding="utf-8") as f:

    for item in results:

        f.write(
            json.dumps(
                item,
                ensure_ascii=False
            ) + "\n"
        )

print(f"转换完成，共生成 {len(results)} 条数据")
