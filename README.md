# AI 应用反馈分诊台（AI Feedback Triage）

> 把英文 AI 应用用户评论批量变成**有证据、可派发的问题队列**：自动分类、匹配已有问题、生成新问题草稿，低置信与高风险交给人工复核。
> 本仓库由课程设计的 v0 原型（TF-IDF + 全人工分诊）演进而来；v0 代码保留在 [`legacy/`](legacy/)，作为对比基线 B0。

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue.svg)](pyproject.toml)

## 业务问题

| 谁用 | 输入 | 输出 | 交给谁 | 为什么省人工 | 何时仍需人工 |
|---|---|---|---|---|---|
| AI 应用的产品 / 客服 / 社区运营 | 新评论 CSV + 冻结的历史 canonical issue 库 + 策略配置 | 类型、组件/负责人、优先级、匹配的已有 issue 或 NEW、置信度、证据原话、处置建议、理由与成本 | 自动入队（按负责人分组），新问题只出草稿 | 同一问题一次复核、常规问题按证据与阈值自动处置 | 低置信、分差小、新问题、风险词（隐私/安全/误扣费/年龄验证）、文本过短、模型失败 |

## 评估结果（150 条统一标注集）

| 方法 | Macro-F1 [95%CI] | Hit@1 | Hit@3 [95%CI] | 处置准确率 | 自动覆盖率 | 自动处置精确率 | tokens/100条 |
|---|---|---|---|---|---|---|---|
| **B0** TF-IDF cosine + 规则分类 | 0.320 [0.267,0.372] | 0.415 | 0.585 [0.415,0.732] | 0.340 | 0.400 | 0.850 | 0 |
| **B1** BM25 + TF-IDF RRF + 规则分类 | 0.320 [0.267,0.372] | 0.415 | 0.585 [0.415,0.732] | 0.340 | 0.400 | 0.850 | 0 |
| **B2** LLM 分类 + 检索工具 + 策略门 | 需自行配置免费 API 后运行 `eval` 补齐 | — | — | — | — | — | — |

B0/B1 是纯离线基线：短评与噪声使规则分类 Macro-F1 仅 0.320，但按证据与阈值自动处置的 40% 样本精确率达 0.850，适合作为低成本基线；语义分类、同义改写匹配与新兴问题识别由 B2 验证。完整指标、各类 P/R/F1、失败案例与 bootstrap 置信区间见 [`reports/eval.md`](reports/eval.md)，标注口径见 [`eval/annotation_guide.md`](eval/annotation_guide.md)。

## 快速开始

```bash
uv sync --locked
uv run python -m unittest discover -s tests -v
# 打开分诊工作台（使用仓库自带的样例反馈与问题库）
uv run python -m feedback_triage ui
```

### 完整复现评测

1. 下载数据集 [DOI 10.17632/dnkdxxdpzk.1](https://doi.org/10.17632/dnkdxxdpzk.1)（CC BY 4.0），将 `reviews_all_GenAI.csv` 放到 `data/raw/`。
2. **申请你自己的免费 API（仅 B2 需要；B0/B1 与工作台完全离线）**  
   本项目不包含任何个人密钥或私有代理地址。请自行到提供免费模型/免费额度的 **OpenAI 兼容平台**申请 API Key（例如 OpenRouter 的 Free Models、Groq、SiliconFlow、DeepSeek 等），在模型列表中选择标注 `Free` 的模型（具体名称以平台实时列表为准），然后在本地设置环境变量：
   ```powershell
   # Windows PowerShell（仅保存在当前终端，不要提交到仓库）
   $env:TRIAGE_LLM_BASE_URL = "https://openrouter.ai/api/v1"   # 改为所选平台的 OpenAI 兼容地址
   $env:TRIAGE_LLM_MODEL    = "<所选免费模型 ID>"
   $env:TRIAGE_LLM_API_KEY  = "<你申请的免费 API Key>"
   ```
   也支持 `OPENAI_API_KEY` 作为密钥变量名；所有参数均可通过环境变量覆盖，不写死任何平台或模型。
3. 重建问题库、抽样与评测：
   ```bash
   uv run python -m feedback_triage build-catalog   # 历史窗口聚类 + LLM 命名，带磁盘缓存
   uv run python -m feedback_triage sample-eval     # 时间切分后分层抽样 150 条
   uv run python -m feedback_triage eval --workers 5  # B0/B1/B2 同一评估集 + bootstrap CI
   uv run python -m feedback_triage ui
   ```

## 目录结构

```text
feedback-triage/
├─ config/policy.json        # 标签定义、组件→负责人、风险词、优先级与阈值（外置可配）
├─ feedback_triage/
│  ├─ ingest.py  preprocess.py  retrieval.py  catalog.py
│  ├─ llm_client.py          # OpenAI 兼容客户端 + 磁盘缓存 + token 用量记录
│  ├─ engines.py             # B0 / B1 / B2 三种可比引擎
│  ├─ policy.py              # 确定性策略门（自动 vs 人工）
│  ├─ store.py  evaluator.py  ui.py  cli.py
├─ data/issue_catalog.json   # 冻结的 24 个 canonical issue（历史窗口构建）
├─ eval/sample_feedback.csv  # 150 条分层抽样反馈
├─ eval/labels.csv           # 统一评估标签
├─ reports/eval.md           # 自动生成的对比报告
├─ docs/                     # product / research / architecture / interview
├─ tests/                    # 单元测试（无需 API）
└─ legacy/                   # v0 原始脚本与 Java 校验
```

## 设计与调研

- [产品定义与业务口径](docs/product.md)（含四类概念的严格分离）
- [同类项目调研](docs/research.md)（GitHub Issue 自动分流四条路线 + VoC 平台）
- [系统架构](docs/architecture.md)

## 局限

- 当前 `reports/eval.md` 只包含离线 B0/B1 结果；B2 代码已就绪，需用户配置自备免费 API 后运行 `eval` 对比。
- 评估集 150 条、单一应用单一时间段、英文短评；`question` 类无样本；样本含非英语噪声，v1 统一归为 `other`。
- 问题库由历史窗口聚类 + 人工策展标题/描述生成（离线完成，不依赖外部 LLM），组件/负责人为关键词规则映射。
- 标签由助手按规范逐条判读生成，非双人独立人工金标，建议答辩前抽检复核（见 `eval/annotation_guide.md`）。
- 问题库由历史数据自动聚类生成，组件/负责人是关键词规则映射；生产环境需人工策展、合并同义 issue、维护状态与归档。
- 未接入 PII 脱敏、多语言、向量模型与真实工单系统；LLM 输出成本与延迟受免费 API 速率影响。

## 数据与许可

代码：MIT。数据：Üstün Özen, Fatih Demir (2026), *User Perception of Generative AI in Mobile Applications: Google Play Store Reviews Dataset*, Mendeley Data V1, DOI `10.17632/dnkdxxdpzk.1`，CC BY 4.0（详见 `CITATION.cff`）。
