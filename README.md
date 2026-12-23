# 英文用户反馈智能分析与问题分诊系统

## 项目简介

面向海外 AI 产品的用户反馈处理场景，以 ChatGPT 英文用户反馈为例，构建集文本分析、相似反馈检索、人工分诊和数据校验于一体的系统原型。

## 核心功能

- **数据处理：** 数据筛选、时间切分、去重及有效性校验。
- **自然语言处理：** 分句、分词、文本标准化及 Bigram-PMI 词语搭配分析。
- **相似度检索：** 基于 TF-IDF 和余弦相似度实现历史反馈 Top-3 检索。
- **降维与评估：** 基于 Truncated SVD 实现矩阵降维，通过 Hit@3 对比检索效果。
- **人工分诊：** 支持关联已有问题、登记新问题及待复核。
- **数据管理：** SQLite 持久化存储、反馈明细与问题汇总导出、Java 数据一致性校验。

## 技术栈

Python 3.11 · NLTK · scikit-learn · Streamlit · SQLite · Java · uv

## 项目结构

```text
ai-feedback-triage/
├── README.md                    # 项目介绍和运行说明
├── pyproject.toml               # Python 项目与依赖配置
├── uv.lock                      # 依赖版本锁定
├── .gitignore                   # 排除无需上传的文件
├── app.py                       # 人工复核界面、存储与导出
├── prepare_pilot.py             # 数据筛选与样本构建
├── preprocess_feedback.py       # 文本预处理
├── import_feedback.py           # 相似反馈检索、SVD 与评估
├── feedback_collocations.py     # 词语搭配分析
├── data/
│   └── feedback_eval_labels.csv # 评估用相关性标注
└── java/
    ├── ReviewExportCheck.java   # 导出数据一致性校验
    └── TriageSummary.java       # 读取并展示分诊摘要
```

## 运行方式

准备 Python 3.11 或更高版本与 uv。仓库不含评论正文及样本数据，请在确认许可后自行获取原始数据集，保存为项目根目录的 `reviews_all_GenAI.csv`。依赖配置已加入 Streamlit；由于现有锁文件尚未更新，请联网执行 `uv lock` 后安装依赖：

```bash
uv lock
uv sync
uv run python -m nltk.downloader punkt_tab
uv run python prepare_pilot.py
```

执行相似反馈检索：

```bash
uv run python import_feedback.py
```

执行评估实验（先生成评估样本）：

```bash
uv run python prepare_pilot.py --eval
uv run python import_feedback.py --eval
```

启动分诊工作台：

```bash
uv run python -m streamlit run app.py
```

展示评估模式生成的分诊摘要（从项目根目录运行，需要 Java 11 或更高版本的 JDK）：

```bash
java java/TriageSummary.java
```

也可在命令末尾指定其他 TSV 路径。

## 数据与实验

- 原始数据集：70,000 条生成式 AI 产品评论，其中包含 10,000 条 ChatGPT 评论。
- 单组实验样本：15 条历史反馈、5 条模拟新到反馈。
- 评估方法：TF-IDF 与 SVD 检索结果对比、Hit@3。
- 数据来源：https://doi.org/10.17632/dnkdxxdpzk.1

当前项目为功能验证原型，尚需扩大评估样本与人工标注规模，以进一步验证检索效果。
