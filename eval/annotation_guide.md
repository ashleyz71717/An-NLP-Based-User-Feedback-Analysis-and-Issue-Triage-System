# 评估集标注规范（v1）

## 样本来源与抽样

- 来源：Mendeley Data `10.17632/dnkdxxdpzk.1`（CC BY 4.0），`com.openai.chatgpt`，英文美国区评论。
- 时间切分：`at_utc < 2025-11-21` 用于构建并冻结历史问题库；`>= 2025-11-21` 作为评估窗口。
- 去重：按 `review_id` 和归一化正文去重；评估样本不与历史库共享相同正文。
- 抽样：按评分档分层（1–2★ 70 条、3★ 30 条、4–5★ 50 条），`seed=42` 固定；正文长度过滤 ≥20 字符。

## 标注字段

`feedback_id,feedback_type,primary_issue_id,expected_action,note`

1. `feedback_type` ∈ `bug | feature_request | question | praise | other`
   - `bug`：具体故障、崩溃、报错、功能不工作、无法上传/登录、性能或数据问题。
   - `feature_request`：明确要求新增能力、集成、选项或改进（未声称已坏）。
   - `question`：询问用法或信息，未报告故障。
   - `praise`：正向赞赏，无可行动问题。
   - `other`：垃圾、跑题、纯表情、无具体细节的笼统抱怨（如单独一句 "terrible"；若附带 "keeps crashing" 则标 `bug`）。
2. `primary_issue_id`：从冻结的 `data/issue_catalog.json` 选一个最匹配的 `ISS-xxx`；若没有描述同一底层问题的候选，标 `NEW`。**只按语义与证据判断，不按词面相似度抄答案。**
3. `expected_action`：由以上两项机械映射——
   - 已有 issue → `link_existing`
   - `NEW` 且类型为 `bug` 或 `feature_request` → `new_issue_draft`
   - `praise` / `question` / `other` → `no_action`
4. `note`：边界案例说明（可选）。

## 本轮标注的来源与局限（务必如实说明）

- 本轮 150 条标签由项目助手**按上述规范逐条判读生成**，目的是在截止时间前建立可复现的统一评估集；**不等同于经双人独立人工标注的正式金标**。
- 建议面试/答辩前由作者至少抽查 20–30 条（尤其是 `NEW` 与边界案例），修正分歧后在文档中更新一致性说明。
- 评估脚本只读取 `eval/labels.csv`，不读取任何模型输出；B0/B1/B2 均在同一份冻结标签上评测。
- 指标带 bootstrap 95% 置信区间；`n=150` 只足以做原型级对比，不能外推为生产环境效果。
- 本评估集中 `question` 类为 0 条、非英语/混合语言噪声按英文-only 口径标为 `other`，因此宏平均 F1 主要反映 `bug / feature_request / praise / other` 四类表现。

## 复核与修改

Streamlit 工作台的“人工复核 / 覆写”会写入 SQLite 的 `reviews` 与 `audit_log`，可直接记录分歧；如需把复核结果合并回评估集，请导出明细后人工更新 `eval/labels.csv` 并重跑 `eval`。
