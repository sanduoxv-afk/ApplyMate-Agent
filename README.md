# ApplyMate-Agent

面向学生申请场景的多 Agent 材料优化助手，适用于奖学金申请、项目申报、实习申请、竞赛报名、夏令营申请等场景。

## 功能

- 需求解析 Agent：解析申请通知、岗位要求、项目要求
- 经历梳理 Agent：整理个人经历并建立“要求—经历—表达”映射
- 材料生成 Agent：生成申请材料初稿
- 审核评分 Agent：从目标匹配、经历支撑、逻辑质量、语言质量、真实性控制五个维度评分
- 版本优化 Agent：生成正式版、精简版、口语化面试版
- 支持导出 JSON 和 Word 报告

## 安装

```bash
pip install -r requirements.txt
```

## 配置模型

复制 `.env.example` 为 `.env`，并填写自己的 OpenAI-compatible API 配置。

```env
LLM_BASE_URL=https://api.openai.com/v1
LLM_API_KEY=你的API_KEY
LLM_MODEL=gpt-4o-mini
```

如果不填写 API Key，程序也可以运行，会自动使用规则模板模式。

## 运行

```bash
streamlit run app.py
```

## 输入内容

- 申请类型
- 申请目标名称
- 申请要求 / 通知 / 岗位描述
- 个人经历 / 简历素材

## 输出内容

- 申请需求解析
- 个人经历结构化
- 申请材料初稿
- 审核评分
- 正式版、精简版、口语化面试版
- Word 报告
- JSON 结果
