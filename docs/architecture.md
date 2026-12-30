# 系统架构（v1）

```text
data/raw/reviews_all_GenAI.csv (CC BY 4.0, 不入库)
        │  ingest.load_raw + split_by_date(history_cutoff=2025-11-21)
        ├──────────────► history (6107 条)
        │                   └─► catalog.build_catalog: TF-IDF + KMeans(24) + LLM 命名
        │                       └─► data/issue_catalog.json（冻结 canonical issue 库）
        │                                    │
        └──────────────► eval pool (3893 条)  │
                            └─► sample-eval   │
                                └─► eval/sample_feedback.csv (150 条，分层抽样)
                                        │     │
                                        ▼     ▼
                          ┌──────────────────────────────────────────┐
                          │ Engines（同一接口，同一评估集）            │
                          │  B0: TF-IDF cosine + 规则分类             │
                          │  B1: BM25 + TF-IDF RRF + 规则分类         │
                          │  B2: LLM 分类 → tool.search_issues(top5)  │
                          │      → LLM 匹配判定 → 代码策略门           │
                          └───────────────────┬──────────────────────┘
                                              ▼
                          policy.apply_gate（阈值/分差/风险词 → 自动 vs 人工）
                                              ▼
                          data/decisions_*.csv + SQLite (decisions/reviews/audit_log)
                                              ▼
                          Streamlit 工作台（证据卡 / 人工覆写 / 导出 / 评估看板）
                                              ▼
                          evaluator → reports/eval.md + eval_results.json
```

## 关键实现说明

- **工具调用以代码编排实现**：`LLMAgentEngine.search_issues()` 是显式检索工具，返回 Top-5 canonical issue 的标题、描述与代表原话；模型不直接调用写操作，也不依赖模型原生 function-calling，保证可复现与低失败率。所有步骤记录在 `Decision.tool_trace`。
- **失败降级**：LLM 返回空内容、JSON 解析失败或网络 5xx 时重试一次（提高 `max_tokens`，因为推理模型会消耗输出预算）；仍失败则退回规则分类并在 `human_reason` 标记 `llm_*_error`，绝不静默给出自动处置。
- **缓存与成本**：`LLMClient` 以 `sha256(model+messages)` 为键缓存响应至 `data/llm_cache.jsonl`，并把 token 用量写入 `data/llm_usage.jsonl`；重复评估不重复计费。
- **OpenAI 兼容 LLM 接口**：不绑定特定平台或个人密钥；通过 `TRIAGE_LLM_BASE_URL`、`TRIAGE_LLM_MODEL`、`TRIAGE_LLM_API_KEY`（或 `OPENAI_API_KEY`）配置任意用户自行申请的免费 API（详见 README 的“申请你自己的免费 API”）。未配置时 `eval` 仅跑离线 B0/B1，`ui` 展示离线决策与问题库。
- **策略与阈值外置**：`config/policy.json` 集中定义标签、组件关键词、优先级规则、风险词与阈值，便于在 dev 集上调整而不改代码。

## 与 v0 的关系

v0（`legacy/`）是“原始反馈 TF-IDF Top-3 + Streamlit 全人工分诊 + Java 导出校验”的实验原型；v1 将 v0 的检索思想保留为 **B0 基线**，把人工工作台升级为“证据优先 + 策略门 + 人工复核”，并补齐冻结问题库、统一评估集和大模型 Agent 对比。
