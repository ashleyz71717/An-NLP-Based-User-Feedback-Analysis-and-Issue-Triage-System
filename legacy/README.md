# v0 实验原型（保留供对比）

本目录保存课程设计 v0 的原始脚本，是 v1 的 **B0 基线**来源：

- `prepare_pilot.py`：从原始 70,000 条 GenAI 评论中筛选 ChatGPT 评论，按日期切分并抽样 15 条历史 + 5 条新反馈。
- `preprocess_feedback.py`：NLTK 分句/分词，仅保留字母词与 `n't`。
- `import_feedback.py`：TF-IDF + 余弦相似度 Top-3、Truncated SVD(4 维)、Hit@3（仅 1 对标注）、导出 `feedback_matches*.csv` 与 `triage_eval.tsv`。
- `app.py`：Streamlit 全人工分诊界面与 SQLite 存储。
- `feedback_collocations.py`：Bigram-PMI 搭配分析。
- `java/`：导出一致性校验与摘要展示。

**为什么移到 legacy**：v0 的评估只有 1 对标注且目标 ID 写死在抽样代码里；预处理丢弃数字与标点；“相似度”与“问题价值”“置信度”等概念混用；Java 校验不在主链路。v1 保留其检索思路作为 B0，在统一评估集上与 BM25/RRF、LLM Agent 做公平对比。
