# -*- coding: utf-8 -*-
"""
ApplyMate-Agent：面向学生申请场景的多 Agent 材料优化助手

功能：
1. 需求解析 Agent：解析申请通知 / 岗位要求 / 项目要求
2. 经历梳理 Agent：整理用户个人经历
3. 材料生成 Agent：生成申请材料初稿
4. 审核评分 Agent：从匹配度、逻辑性、表达质量、真实性风险等方面评分
5. 版本优化 Agent：生成正式版、精简版、口语化版
6. 支持导出 Word 文档

运行方式：
pip install -r requirements.txt
streamlit run app.py
"""

import os
import re
import io
import json
import time
import datetime
from dataclasses import dataclass, asdict
from typing import Dict, Any, List

import requests
import streamlit as st
from dotenv import load_dotenv
from docx import Document


load_dotenv()


@dataclass
class ApplicationInput:
    application_type: str
    target_name: str
    requirement_text: str
    experience_text: str
    tone: str
    word_limit: int


@dataclass
class AgentResult:
    agent_name: str
    title: str
    content: Dict[str, Any]
    elapsed_seconds: float


def estimate_tokens(text: str) -> int:
    """粗略估算 token 消耗，仅用于界面展示。"""
    if not text:
        return 0
    chinese_chars = len(re.findall(r"[\u4e00-\u9fff]", text))
    other_chars = len(text) - chinese_chars
    return int(chinese_chars / 1.5 + other_chars / 4)


def clean_json_text(text: str) -> str:
    """从 LLM 输出中提取 JSON。"""
    text = text.strip()
    if text.startswith("```json"):
        text = text.replace("```json", "").replace("```", "").strip()
    elif text.startswith("```"):
        text = text.replace("```", "").strip()
    match = re.search(r"\{[\s\S]*\}", text)
    if match:
        return match.group(0)
    return text


def safe_json_loads(text: str, fallback: Dict[str, Any]) -> Dict[str, Any]:
    """安全解析 JSON；失败时使用 fallback。"""
    try:
        return json.loads(clean_json_text(text))
    except Exception:
        return fallback


def normalize_lines(text: str) -> List[str]:
    """将用户经历文本拆成较干净的行。"""
    lines = []
    for line in text.splitlines():
        line = line.strip(" -•\t\r\n")
        if line:
            lines.append(line)
    return lines


def keyword_extract(text: str, top_k: int = 12) -> List[str]:
    """简单关键词提取，用于无 API Key 时兜底。"""
    candidates = re.findall(r"[\u4e00-\u9fffA-Za-z0-9]{2,}", text)
    stopwords = {
        "申请", "材料", "要求", "需要", "进行", "具有", "相关", "能力",
        "项目", "学生", "本人", "可以", "以及", "通过", "根据", "同时",
        "工作", "学习", "负责", "参与", "完成", "提升", "通知", "岗位"
    }
    freq = {}
    for w in candidates:
        if w in stopwords:
            continue
        freq[w] = freq.get(w, 0) + 1
    return [w for w, _ in sorted(freq.items(), key=lambda x: x[1], reverse=True)[:top_k]]


class LLMClient:
    """
    OpenAI-compatible Chat Completions 客户端。
    没有 API Key 时，会自动进入规则模板模式，保证程序仍可运行。
    """

    def __init__(self, base_url: str, api_key: str, model: str, temperature: float = 0.4, timeout: int = 60):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key.strip()
        self.model = model.strip()
        self.temperature = temperature
        self.timeout = timeout

    @property
    def available(self) -> bool:
        return bool(self.api_key and self.model and self.base_url)

    def chat(self, system_prompt: str, user_prompt: str) -> str:
        if not self.available:
            return ""

        url = f"{self.base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        payload = {
            "model": self.model,
            "temperature": self.temperature,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ]
        }

        try:
            response = requests.post(url, headers=headers, json=payload, timeout=self.timeout)
            response.raise_for_status()
            data = response.json()
            return data["choices"][0]["message"]["content"]
        except Exception as e:
            st.warning(f"LLM 调用失败，已自动切换到规则模板模式。错误信息：{e}")
            return ""


class BaseAgent:
    def __init__(self, name: str, client: LLMClient):
        self.name = name
        self.client = client

    def run(self, app_input: ApplicationInput, context: Dict[str, Any]) -> AgentResult:
        raise NotImplementedError

    def _build_result(self, title: str, content: Dict[str, Any], start_time: float) -> AgentResult:
        return AgentResult(
            agent_name=self.name,
            title=title,
            content=content,
            elapsed_seconds=round(time.time() - start_time, 2)
        )


class RequirementParserAgent(BaseAgent):
    def __init__(self, client: LLMClient):
        super().__init__("需求解析 Agent", client)

    def run(self, app_input: ApplicationInput, context: Dict[str, Any]) -> AgentResult:
        start = time.time()
        system_prompt = """
你是一个申请材料需求解析专家。
你的任务是从申请通知、岗位要求、项目申报要求中提取关键信息。
请严格输出 JSON，不要输出多余解释。
"""
        user_prompt = f"""
请解析以下申请需求，并输出 JSON：

申请类型：{app_input.application_type}
申请目标：{app_input.target_name}

申请要求原文：
{app_input.requirement_text}

请输出以下字段：
{{
  "core_goal": "该申请最核心的目标",
  "target_user_profile": "该申请偏好的申请人画像",
  "keywords": ["关键词1", "关键词2"],
  "selection_criteria": ["评审标准1", "评审标准2"],
  "required_materials": ["所需材料1", "所需材料2"],
  "hidden_expectations": ["隐含期待1", "隐含期待2"],
  "risk_points": ["容易扣分或不合适的地方1", "容易扣分或不合适的地方2"]
}}
"""
        fallback = self._fallback(app_input)
        llm_text = self.client.chat(system_prompt, user_prompt)
        content = safe_json_loads(llm_text, fallback) if llm_text else fallback
        return self._build_result("申请需求解析结果", content, start)

    def _fallback(self, app_input: ApplicationInput) -> Dict[str, Any]:
        keywords = keyword_extract(app_input.requirement_text)
        return {
            "core_goal": f"围绕“{app_input.target_name}”筛选具备匹配经历、表达清晰、材料完整的申请人。",
            "target_user_profile": "具备相关经历、目标明确、表达真实、有一定成果或潜力的申请人。",
            "keywords": keywords,
            "selection_criteria": [
                "申请目标匹配度", "个人经历与要求的对应程度", "成果表达是否具体",
                "材料逻辑是否清晰", "语言是否正式、真实、可信"
            ],
            "required_materials": ["个人简介", "申请理由", "相关经历说明", "成果或能力证明", "未来计划"],
            "hidden_expectations": ["能够说明为什么适合该申请", "能够用具体经历支撑个人优势", "避免空泛表述和夸大承诺"],
            "risk_points": ["只罗列经历，没有说明与申请目标的关系", "语言过于模板化", "成果描述缺少数据或证据", "申请动机不够具体"]
        }


class ExperienceStructuringAgent(BaseAgent):
    def __init__(self, client: LLMClient):
        super().__init__("个人经历梳理 Agent", client)

    def run(self, app_input: ApplicationInput, context: Dict[str, Any]) -> AgentResult:
        start = time.time()
        requirement = context.get("requirements", {})
        system_prompt = """
你是一个学生申请材料经历梳理专家。
你需要将用户提供的原始经历整理成可以支撑申请目标的结构化证据。
请严格输出 JSON，不要输出多余解释。
"""
        user_prompt = f"""
申请目标：
{app_input.target_name}

需求关键词：
{json.dumps(requirement.get("keywords", []), ensure_ascii=False)}

申请人原始经历：
{app_input.experience_text}

请输出 JSON：
{{
  "education_background": ["教育背景或学习经历"],
  "project_experience": ["项目经历"],
  "awards_and_honors": ["获奖荣誉"],
  "skills": ["技能能力"],
  "personal_traits": ["个人特质"],
  "evidence_map": [
    {{
      "requirement": "申请要求或关键词",
      "matched_experience": "对应经历",
      "usable_expression": "可以写进材料中的表达"
    }}
  ],
  "weaknesses_or_missing_info": ["缺失信息1", "缺失信息2"]
}}
"""
        fallback = self._fallback(app_input, requirement)
        llm_text = self.client.chat(system_prompt, user_prompt)
        content = safe_json_loads(llm_text, fallback) if llm_text else fallback
        return self._build_result("个人经历结构化结果", content, start)

    def _fallback(self, app_input: ApplicationInput, requirement: Dict[str, Any]) -> Dict[str, Any]:
        lines = normalize_lines(app_input.experience_text)
        keywords = requirement.get("keywords", [])
        project_lines, award_lines, skill_lines, education_lines, trait_lines = [], [], [], [], []

        for line in lines:
            if any(k in line for k in ["奖", "荣誉", "证书", "比赛", "竞赛"]):
                award_lines.append(line)
            elif any(k in line for k in ["项目", "课题", "实践", "实习", "负责", "参与"]):
                project_lines.append(line)
            elif any(k in line for k in ["Python", "Excel", "GIS", "英语", "编程", "写作", "建模"]):
                skill_lines.append(line)
            elif any(k in line for k in ["本科", "硕士", "研究生", "专业", "课程", "绩点"]):
                education_lines.append(line)
            else:
                trait_lines.append(line)

        evidence_map = []
        for kw in keywords[:6]:
            matched = ""
            for line in lines:
                if kw in line:
                    matched = line
                    break
            if not matched and lines:
                matched = lines[0]
            evidence_map.append({
                "requirement": kw,
                "matched_experience": matched,
                "usable_expression": f"围绕“{kw}”要求，可结合经历“{matched}”说明申请人与目标之间的匹配关系。"
            })

        return {
            "education_background": education_lines or ["暂未识别到明确教育背景，可补充学校、专业、成绩、课程等信息。"],
            "project_experience": project_lines or ["暂未识别到明确项目经历，可补充课程项目、科研项目、实习实践等。"],
            "awards_and_honors": award_lines or ["暂未识别到明确获奖信息，可补充奖学金、竞赛、证书等。"],
            "skills": skill_lines or ["暂未识别到明确技能信息，可补充软件、语言、写作、组织、数据分析等能力。"],
            "personal_traits": trait_lines or ["可强调责任心、学习能力、执行力和沟通能力。"],
            "evidence_map": evidence_map,
            "weaknesses_or_missing_info": ["建议补充具体时间", "建议补充可量化成果", "建议补充申请动机", "建议补充未来计划"]
        }


class MaterialGeneratorAgent(BaseAgent):
    def __init__(self, client: LLMClient):
        super().__init__("材料生成 Agent", client)

    def run(self, app_input: ApplicationInput, context: Dict[str, Any]) -> AgentResult:
        start = time.time()
        requirement = context.get("requirements", {})
        experience = context.get("experience", {})
        system_prompt = """
你是一个申请材料写作专家。
你需要根据申请要求和个人经历，生成真实、具体、逻辑清晰的申请材料。
不要编造不存在的经历。
请严格输出 JSON，不要输出多余解释。
"""
        user_prompt = f"""
申请类型：{app_input.application_type}
申请目标：{app_input.target_name}
语气风格：{app_input.tone}
字数限制：{app_input.word_limit} 字左右

申请需求解析：
{json.dumps(requirement, ensure_ascii=False, indent=2)}

个人经历梳理：
{json.dumps(experience, ensure_ascii=False, indent=2)}

请输出 JSON：
{{
  "main_material": "完整申请材料正文",
  "self_introduction": "简短个人介绍",
  "application_reason": "申请理由",
  "core_strengths": ["优势1", "优势2", "优势3"],
  "logic_chain": [
    "申请目标需要什么",
    "我有哪些经历可以证明",
    "这些经历说明我具备什么能力",
    "我未来如何继续发挥"
  ],
  "missing_info_reminder": ["建议用户补充的信息"]
}}
"""
        fallback = self._fallback(app_input, requirement, experience)
        llm_text = self.client.chat(system_prompt, user_prompt)
        content = safe_json_loads(llm_text, fallback) if llm_text else fallback
        return self._build_result("申请材料初稿", content, start)

    def _fallback(self, app_input: ApplicationInput, requirement: Dict[str, Any], experience: Dict[str, Any]) -> Dict[str, Any]:
        keywords = "、".join(requirement.get("keywords", [])[:5]) or "综合能力、发展潜力、目标匹配度"
        project_experience = "；".join(experience.get("project_experience", [])[:2])
        awards = "；".join(experience.get("awards_and_honors", [])[:2])
        skills = "；".join(experience.get("skills", [])[:3])

        main_material = f"""
尊敬的评审老师：

您好！我申请的是“{app_input.target_name}”。在认真了解本次{app_input.application_type}的相关要求后，我认为该申请重点关注申请人与目标之间的匹配度、个人经历的真实性以及未来发展潜力。结合自身经历，我希望通过本次申请进一步提升自己的综合能力，并在后续学习与实践中持续发挥作用。

首先，我具备较强的学习能力和执行能力。在过往学习与实践中，我能够围绕既定目标进行资料整理、任务分解和阶段性推进，并在过程中不断调整方法、总结经验。这与本次申请中强调的“{keywords}”等要求具有较高匹配度。

其次，我具有一定的实践基础。{project_experience if project_experience else "我曾参与课程学习、项目实践或相关任务，在过程中积累了资料整理、方案设计、问题分析和结果表达等经验。"}这些经历使我认识到，完成一项申请或项目不仅需要热情，更需要稳定的执行力、清晰的逻辑表达和对结果负责的态度。

此外，我也注重能力的持续提升。{skills if skills else "我正在不断提升写作表达、信息检索、数据处理和沟通协作等能力。"}这些能力能够帮助我更好地理解申请任务、完成相关材料，并在后续学习或实践中承担更多责任。{awards if awards else ""}

如果能够获得本次机会，我将以更加认真负责的态度投入后续工作：一方面继续补足自身短板，提升专业能力和表达能力；另一方面也会将已有经验转化为实际行动，在学习、实践和团队协作中发挥更积极的作用。

综上，我认为自己在申请动机、已有经历和发展潜力方面与“{app_input.target_name}”具有较好的契合度。感谢老师审阅我的申请材料。
""".strip()

        return {
            "main_material": main_material,
            "self_introduction": f"我是一名目标明确、执行力较强、重视持续提升的申请者，希望申请“{app_input.target_name}”。",
            "application_reason": "本次申请与我的学习规划、能力提升需求和未来发展方向具有较强关联，因此希望获得进一步参与和提升的机会。",
            "core_strengths": ["目标较明确，能够围绕申请要求组织材料", "具备一定实践经历，可支撑申请理由", "有持续学习和改进意识"],
            "logic_chain": [
                f"{app_input.target_name}需要申请人具备匹配经历和发展潜力",
                "个人已有学习、实践或项目经历可以提供支撑",
                "这些经历体现出执行力、学习能力和表达能力",
                "未来可以继续通过具体行动提升申请目标相关能力"
            ],
            "missing_info_reminder": ["建议补充具体项目名称", "建议补充获奖或成果数据", "建议补充未来计划的具体措施"]
        }


class ReviewScoringAgent(BaseAgent):
    def __init__(self, client: LLMClient):
        super().__init__("审核评分 Agent", client)

    def run(self, app_input: ApplicationInput, context: Dict[str, Any]) -> AgentResult:
        start = time.time()
        requirement = context.get("requirements", {})
        material = context.get("material", {})
        system_prompt = """
你是一个申请材料审核专家。
你需要像评审一样对申请材料进行评分，并指出问题。
请严格输出 JSON，不要输出多余解释。
"""
        user_prompt = f"""
申请目标：
{app_input.target_name}

申请需求：
{json.dumps(requirement, ensure_ascii=False, indent=2)}

申请材料：
{material.get("main_material", "")}

请从以下维度评分，每项 0-100：
1. 目标匹配度
2. 经历支撑度
3. 逻辑完整性
4. 语言表达质量
5. 真实性风险控制

请输出 JSON：
{{
  "scores": {{
    "target_match": 0,
    "experience_support": 0,
    "logic_quality": 0,
    "language_quality": 0,
    "authenticity_control": 0,
    "total_score": 0
  }},
  "major_problems": ["主要问题1", "主要问题2"],
  "optimization_suggestions": ["优化建议1", "优化建议2"],
  "risk_warning": ["真实性或表达风险1", "真实性或表达风险2"],
  "review_summary": "总体评价"
}}
"""
        fallback = self._fallback(app_input, requirement, material)
        llm_text = self.client.chat(system_prompt, user_prompt)
        content = safe_json_loads(llm_text, fallback) if llm_text else fallback
        return self._build_result("申请材料审核评分", content, start)

    def _fallback(self, app_input: ApplicationInput, requirement: Dict[str, Any], material: Dict[str, Any]) -> Dict[str, Any]:
        text = material.get("main_material", "")
        keywords = requirement.get("keywords", [])
        hit_count = sum(1 for kw in keywords if kw in text)
        target_match = min(90, 60 + hit_count * 4)
        experience_support = 75 if any(k in text for k in ["项目", "实践", "经历", "负责", "参与"]) else 62
        logic_quality = 78 if all(k in text for k in ["首先", "其次", "此外", "综上"]) else 68
        language_quality = 80 if len(text) > 300 else 65
        authenticity_control = 82 if not any(k in text for k in ["顶尖", "唯一", "完全", "必然"]) else 65
        total = round(target_match * 0.25 + experience_support * 0.25 + logic_quality * 0.2 + language_quality * 0.15 + authenticity_control * 0.15, 1)

        return {
            "scores": {
                "target_match": target_match,
                "experience_support": experience_support,
                "logic_quality": logic_quality,
                "language_quality": language_quality,
                "authenticity_control": authenticity_control,
                "total_score": total
            },
            "major_problems": ["部分经历仍偏概括，缺少具体时间、任务和结果", "申请理由可以进一步贴合目标要求", "未来计划还可以写得更具体"],
            "optimization_suggestions": ["将经历改写为“任务—行动—结果”的结构", "增加能够量化的成果，例如排名、次数、规模、周期等", "减少空泛表态，增加与申请目标直接相关的表达"],
            "risk_warning": ["不要编造奖项、成绩或项目经历", "避免使用过度夸张的绝对化表达"],
            "review_summary": f"当前材料已经具备基本完整性，能够围绕“{app_input.target_name}”展开，但仍需进一步增强经历细节和目标匹配度。"
        }


class VersionOptimizerAgent(BaseAgent):
    def __init__(self, client: LLMClient):
        super().__init__("版本优化 Agent", client)

    def run(self, app_input: ApplicationInput, context: Dict[str, Any]) -> AgentResult:
        start = time.time()
        material = context.get("material", {})
        review = context.get("review", {})
        system_prompt = """
你是一个申请材料终稿优化专家。
你需要根据审核意见，对申请材料进行改写。
要求真实、清晰、正式，不要编造信息。
请严格输出 JSON，不要输出多余解释。
"""
        user_prompt = f"""
申请类型：{app_input.application_type}
申请目标：{app_input.target_name}
语气风格：{app_input.tone}
字数限制：{app_input.word_limit}

原始材料：
{material.get("main_material", "")}

审核意见：
{json.dumps(review, ensure_ascii=False, indent=2)}

请输出 JSON：
{{
  "formal_version": "正式版申请材料",
  "concise_version": "精简版申请材料",
  "spoken_version": "口语化面试版表达",
  "revision_log": ["修改点1", "修改点2"],
  "final_tips": ["提交前建议1", "提交前建议2"]
}}
"""
        fallback = self._fallback(app_input, material, review)
        llm_text = self.client.chat(system_prompt, user_prompt)
        content = safe_json_loads(llm_text, fallback) if llm_text else fallback
        return self._build_result("申请材料优化版本", content, start)

    def _fallback(self, app_input: ApplicationInput, material: Dict[str, Any], review: Dict[str, Any]) -> Dict[str, Any]:
        original = material.get("main_material", "")
        formal = original.replace("我申请的是", "我希望申请的是")
        formal = formal.replace("我认为自己", "综合自身经历与申请要求，我认为自己")
        concise = f"""
我希望申请“{app_input.target_name}”。通过对申请要求的理解，我认识到本次申请不仅关注个人经历，也重视目标匹配度、执行能力和发展潜力。结合过往学习与实践，我具备一定的任务推进、材料整理、问题分析和表达能力，能够较好地适应本次申请的相关要求。

如果能够获得本次机会，我将继续提升自身能力，认真完成后续任务，并将已有经历转化为实际行动。感谢评审老师审阅我的申请。
""".strip()
        spoken = f"""
如果让我简单说明为什么申请“{app_input.target_name}”，我觉得主要有三点。第一，我对这个申请目标比较认可，也认真看过相关要求；第二，我过去有一些学习、实践或项目经历，可以支撑我继续参与；第三，我希望通过这次机会进一步提升自己，把已有能力真正用到实际任务中。
""".strip()
        return {
            "formal_version": formal,
            "concise_version": concise,
            "spoken_version": spoken,
            "revision_log": ["增强了申请目标与个人经历之间的衔接", "弱化了过度模板化表达", "增加了更正式、稳妥的申请语气"],
            "final_tips": ["提交前补充真实的具体经历和成果数据", "检查申请单位名称、项目名称和时间是否准确", "避免出现与事实不符的夸张表述"]
        }


class ApplyMateWorkflow:
    def __init__(self, client: LLMClient):
        self.agents = [
            RequirementParserAgent(client),
            ExperienceStructuringAgent(client),
            MaterialGeneratorAgent(client),
            ReviewScoringAgent(client),
            VersionOptimizerAgent(client)
        ]

    def run(self, app_input: ApplicationInput) -> Dict[str, Any]:
        context: Dict[str, Any] = {}
        results: List[AgentResult] = []
        progress_bar = st.progress(0)
        status = st.empty()

        for idx, agent in enumerate(self.agents):
            status.info(f"正在运行：{agent.name} ...")
            result = agent.run(app_input, context)
            results.append(result)
            if isinstance(agent, RequirementParserAgent):
                context["requirements"] = result.content
            elif isinstance(agent, ExperienceStructuringAgent):
                context["experience"] = result.content
            elif isinstance(agent, MaterialGeneratorAgent):
                context["material"] = result.content
            elif isinstance(agent, ReviewScoringAgent):
                context["review"] = result.content
            elif isinstance(agent, VersionOptimizerAgent):
                context["optimized"] = result.content
            progress_bar.progress((idx + 1) / len(self.agents))

        status.success("多 Agent 工作流运行完成")
        input_tokens = estimate_tokens(app_input.requirement_text + "\n" + app_input.experience_text)
        output_tokens = estimate_tokens(json.dumps(context, ensure_ascii=False))

        return {
            "input": asdict(app_input),
            "context": context,
            "agent_results": [asdict(r) for r in results],
            "metrics": {
                "estimated_input_tokens": input_tokens,
                "estimated_output_tokens": output_tokens,
                "estimated_total_tokens": input_tokens + output_tokens,
                "agent_count": len(self.agents),
                "generated_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            }
        }


def export_docx(result: Dict[str, Any]) -> bytes:
    doc = Document()
    app_input = result["input"]
    context = result["context"]
    metrics = result["metrics"]

    doc.add_heading("ApplyMate-Agent 申请材料优化报告", level=1)
    doc.add_heading("一、基本信息", level=2)
    doc.add_paragraph(f"申请类型：{app_input.get('application_type', '')}")
    doc.add_paragraph(f"申请目标：{app_input.get('target_name', '')}")
    doc.add_paragraph(f"生成时间：{metrics.get('generated_at', '')}")
    doc.add_paragraph(f"Agent 数量：{metrics.get('agent_count', '')}")
    doc.add_paragraph(f"估算 Token 消耗：{metrics.get('estimated_total_tokens', '')}")

    doc.add_heading("二、申请需求解析", level=2)
    for k, v in context.get("requirements", {}).items():
        doc.add_paragraph(f"{k}：{json.dumps(v, ensure_ascii=False)}")

    doc.add_heading("三、个人经历结构化", level=2)
    for k, v in context.get("experience", {}).items():
        doc.add_paragraph(f"{k}：{json.dumps(v, ensure_ascii=False)}")

    doc.add_heading("四、申请材料初稿", level=2)
    doc.add_paragraph(context.get("material", {}).get("main_material", ""))

    doc.add_heading("五、审核评分", level=2)
    review = context.get("review", {})
    for k, v in review.get("scores", {}).items():
        doc.add_paragraph(f"{k}：{v}")

    doc.add_paragraph("主要问题：")
    for item in review.get("major_problems", []):
        doc.add_paragraph(item, style="List Bullet")

    doc.add_paragraph("优化建议：")
    for item in review.get("optimization_suggestions", []):
        doc.add_paragraph(item, style="List Bullet")

    optimized = context.get("optimized", {})
    doc.add_heading("六、正式优化版", level=2)
    doc.add_paragraph(optimized.get("formal_version", ""))
    doc.add_heading("七、精简版", level=2)
    doc.add_paragraph(optimized.get("concise_version", ""))
    doc.add_heading("八、口语化面试版", level=2)
    doc.add_paragraph(optimized.get("spoken_version", ""))
    doc.add_heading("九、修改记录", level=2)
    for item in optimized.get("revision_log", []):
        doc.add_paragraph(item, style="List Bullet")

    buffer = io.BytesIO()
    doc.save(buffer)
    buffer.seek(0)
    return buffer.getvalue()


def main():
    st.set_page_config(page_title="ApplyMate-Agent", page_icon="📝", layout="wide")
    st.title("📝 ApplyMate-Agent：多 Agent 申请材料优化助手")
    st.caption("用于奖学金申请、项目申报、实习申请、竞赛报名、夏令营申请等场景。")

    with st.sidebar:
        st.header("模型设置")
        base_url = st.text_input("LLM Base URL", value=os.getenv("LLM_BASE_URL", "https://api.openai.com/v1"))
        api_key = st.text_input("LLM API Key", value=os.getenv("LLM_API_KEY", ""), type="password")
        model = st.text_input("模型名称", value=os.getenv("LLM_MODEL", "gpt-4o-mini"))
        temperature = st.slider("生成随机性 temperature", min_value=0.0, max_value=1.0, value=0.4, step=0.1)
        st.divider()
        st.info("没有填写 API Key 也可以运行，系统会自动使用规则模板模式。")

    col1, col2 = st.columns([1, 1])
    with col1:
        application_type = st.selectbox("申请类型", ["奖学金申请", "项目申报", "实习申请", "竞赛报名", "夏令营申请", "社团/组织申请", "其他申请"])
        target_name = st.text_input("申请目标名称", placeholder="例如：优秀研究生奖学金 / 某公司数据分析实习 / 创新创业项目")
        tone = st.selectbox("材料语气", ["正式稳重", "积极真诚", "简洁直接", "学术规范", "面试口语化"])
        word_limit = st.number_input("目标字数", min_value=200, max_value=3000, value=800, step=100)

    with col2:
        requirement_text = st.text_area("申请要求 / 通知 / 岗位描述", height=220, placeholder="把申请通知、岗位要求、评分标准等复制到这里。")
        experience_text = st.text_area("个人经历 / 简历素材", height=220, placeholder="把你的教育背景、项目经历、获奖、技能、实践经历等写在这里。")

    run_button = st.button("🚀 启动 ApplyMate 多 Agent 工作流", type="primary")

    if run_button:
        if not target_name.strip():
            st.error("请填写申请目标名称。")
            return
        if not requirement_text.strip():
            st.error("请填写申请要求。")
            return
        if not experience_text.strip():
            st.error("请填写个人经历。")
            return

        app_input = ApplicationInput(
            application_type=application_type,
            target_name=target_name,
            requirement_text=requirement_text,
            experience_text=experience_text,
            tone=tone,
            word_limit=int(word_limit)
        )
        client = LLMClient(base_url=base_url, api_key=api_key, model=model, temperature=temperature)
        workflow = ApplyMateWorkflow(client)
        with st.spinner("多 Agent 正在协作生成申请材料..."):
            result = workflow.run(app_input)
        st.session_state["last_result"] = result

    if "last_result" in st.session_state:
        result = st.session_state["last_result"]
        context = result["context"]
        metrics = result["metrics"]
        st.divider()
        st.subheader("📊 运行概览")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Agent 数量", metrics["agent_count"])
        m2.metric("输入 Token 估算", metrics["estimated_input_tokens"])
        m3.metric("输出 Token 估算", metrics["estimated_output_tokens"])
        m4.metric("总 Token 估算", metrics["estimated_total_tokens"])

        tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(["需求解析", "经历梳理", "材料初稿", "审核评分", "优化版本", "导出"])

        with tab1:
            st.subheader("申请需求解析")
            st.json(context.get("requirements", {}), expanded=True)

        with tab2:
            st.subheader("个人经历结构化")
            st.json(context.get("experience", {}), expanded=True)

        with tab3:
            st.subheader("申请材料初稿")
            material = context.get("material", {})
            st.markdown(material.get("main_material", ""))
            st.markdown("#### 核心优势")
            for item in material.get("core_strengths", []):
                st.write(f"- {item}")
            st.markdown("#### 逻辑链")
            for item in material.get("logic_chain", []):
                st.write(f"- {item}")

        with tab4:
            st.subheader("审核评分")
            review = context.get("review", {})
            scores = review.get("scores", {})
            score_cols = st.columns(6)
            score_cols[0].metric("目标匹配", scores.get("target_match", 0))
            score_cols[1].metric("经历支撑", scores.get("experience_support", 0))
            score_cols[2].metric("逻辑质量", scores.get("logic_quality", 0))
            score_cols[3].metric("语言质量", scores.get("language_quality", 0))
            score_cols[4].metric("真实性控制", scores.get("authenticity_control", 0))
            score_cols[5].metric("总分", scores.get("total_score", 0))
            st.markdown("#### 主要问题")
            for item in review.get("major_problems", []):
                st.warning(item)
            st.markdown("#### 优化建议")
            for item in review.get("optimization_suggestions", []):
                st.info(item)
            st.markdown("#### 风险提醒")
            for item in review.get("risk_warning", []):
                st.error(item)
            st.markdown("#### 总体评价")
            st.write(review.get("review_summary", ""))

        with tab5:
            optimized = context.get("optimized", {})
            st.subheader("正式版")
            st.markdown(optimized.get("formal_version", ""))
            st.subheader("精简版")
            st.markdown(optimized.get("concise_version", ""))
            st.subheader("口语化面试版")
            st.markdown(optimized.get("spoken_version", ""))
            st.subheader("修改记录")
            for item in optimized.get("revision_log", []):
                st.write(f"- {item}")
            st.subheader("提交前建议")
            for item in optimized.get("final_tips", []):
                st.write(f"- {item}")

        with tab6:
            st.subheader("导出结果")
            json_bytes = json.dumps(result, ensure_ascii=False, indent=2).encode("utf-8")
            st.download_button(label="下载 JSON 结果", data=json_bytes, file_name="ApplyMate_Agent_Result.json", mime="application/json")
            docx_bytes = export_docx(result)
            st.download_button(label="下载 Word 报告", data=docx_bytes, file_name="ApplyMate_Agent_Report.docx", mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document")


if __name__ == "__main__":
    main()
