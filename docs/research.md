# 同类项目调研：GitHub Issue 自动分流与 VoC 分析

> 调研目的：回答“哪些机制可直接复用、哪些必须针对 AI 应用评论业务自研”。以下机制均核对过对应仓库 README / 源码。

## 一、GitHub Issue 自动分流的四条技术路线

| 路线 | 代表项目 | 实际机制 | 可复用 / 不能照搬 |
|---|---|---|---|
| 规则与配置 | [github/issue-labeler](https://github.com/github/issue-labeler) | 在 `.github/labeler.yml` 用正则匹配 issue 正文，命中加标签、未命中移除 | 复用：低成本确定性标签兜底。局限：词面正则无法处理同义改写 |
| 规则与配置 | [rust-lang/triagebot](https://github.com/rust-lang/triagebot) | Webhook 服务 + Postgres；仓库用 `triagebot.toml` 配置功能；`@rustbot label ...` 等评论命令驱动标签/指派/通知 | 复用：配置化策略、命令式人工介入与审计。局限：面向有权限与评论协作的开发者社区 |
| 规则与配置 | Prow 插件（[kubernetes-sigs/prow](https://github.com/kubernetes-sigs/prow)，`pkg/plugins`） | `blunderbuss` 按 OWNERS 文件自动指派 reviewer；`lifecycle` 管理 stale/rotten/关闭；`label`、`help`、`sigmention`、`owners-label`、`require-matching-label` 负责打标签与路由 | 复用：OWNERS 式“组件→负责人”映射、标签即状态机、超时关闭规则。局限：强依赖仓库协作规范 |
| 传统机器学习 | [mozilla/ai-dev](https://github.com/mozilla/ai-dev)（bugbug） | 一组监督分类器：`assignee`、`component`、`bugtype`、`severity`、`defect` / `defect_enhancement_task`、`spambug`、`stepstoreproduce`、`regression`、`qaneeded` 等，配套训练数据与评估 | 复用：先建稳定标签体系再训练分类器的工程范式、每类独立评估。局限：需要大量历史人工标注与持续维护；冷启动难 |
| 大模型 Agent | [crmne/copilot-triage](https://github.com/crmne/copilot-triage) | Agent 使用只读工具调查 issue/discussion/PR：打标签、答问或判重、按文档规则关闭，并把“真正需要人处理的事”汇总到看板；“沉默也是合法决定” | 复用：证据不足→明确交人、只读工具 + 确定性执行、以人为中心的看板。局限：依赖文档与仓库上下文 |
| 大模型 Agent | [vercel-labs/express-issue-triage-agent-template](https://github.com/vercel-labs/express-issue-triage-agent-template) | Webhook → AI SDK `generateObject` 结构化分类 → 打标签并回复；失败时打 `needs-triage` 而非静默失败；spam 只打标不回复 | 复用：结构化输出 + 失败显式降级为人工的最小生产架构 |
| 大模型 Agent | [withastro/triagebot-action](https://github.com/withastro/triagebot-action) | 标签驱动有限状态机 + AI 流水线：复现→诊断→验证→尝试修复→请报告者确认→建 PR | 复用：标签状态机、自动动作后必须经人确认。局限：面向代码仓库可复现环境，不适用于应用商店评论 |

**结论**：成熟生态不是“规则 vs 大模型”二选一，而是**规则负责确定性与生命周期、ML 负责高频稳定分类、LLM 负责语义判断与工具编排、人工负责新问题与高风险决策**。本项目 v1 采用其中的“规则召回 → LLM 语义判断 → 代码策略门 → 人工确认”组合。

## 二、用户评论 / VoC 方向

| 项目 | 机制 | 对本项目的启发 |
|---|---|---|
| [obsei/obsei](https://github.com/obsei/obsei) | 自托管 VoC 平台：多源接入、PII 脱敏、零样本分类 + LLM、跨语言 embedding 聚类、MCP；agent 只提议 issue 由人审批 | 证据优先、隐私最小化、人审批 issue；v1 不做 PII 脱敏与多语言，列为后续 |
| [joeseesun/qiaomu-app-review-insights](https://github.com/joeseesun/qiaomu-app-review-insights) | App Store 评论 → LLM 提炼痛点/机会/版本风险，附代表性原话，生成可分享洞察页 | 结论必须附原话证据；展示层面参考 |
| [painpoint-atlas](https://github.com/kelvinlee97/painpoint-atlas) | 1–3★ 差评逐条证据抽取 → 跨 App 问题聚类 → SQLite + Markdown 报告 + Dashboard；公开评分口径与边界 | 结果口径透明、明确“不把启发式分数说成概率” |
| [BERTopic](https://github.com/MaartenGr/BERTopic)、[sentence-transformers](https://github.com/huggingface/sentence-transformers) | c-TF-IDF 主题建模、语义向量与 rerank | 原数据集论文即使用 BERTopic + VADER；v1 受离线环境限制先用 BM25+TF-IDF+LLM 判定，语义向量与主题模型列为下一阶段 |

## 三、复用与自研边界

- **直接复用**：BM25 / TF-IDF（sklearn + 自实现 BM25）、SQLite、Streamlit、OpenAI 兼容协议客户端、规则优先级映射。
- **借鉴设计而非照搬代码**：标签状态机与 `needs-triage` 降级（vercel / withastro）、OWNERS 式组件→负责人映射（Prow）、证据优先与人审批（obsei / qiaomu）、逐类独立评估（bugbug）。
- **必须自研**：英文 AI 应用反馈的 5 类标签定义与标注规范、冻结历史问题库口径、覆盖-错误率权衡的确定性策略门、统一评估集与基线/Agent 对比实验、面向客服/PM 的分诊工作台。
