# 英文用户反馈智能分析与问题分诊系统

面向 AI 产品英文用户反馈的实验原型：检索相似历史评论，辅助人工复核与问题整理。

## 功能

- 数据筛选、校验与文本预处理
- TF-IDF 与余弦相似度检索；SVD 降维对比
- 词语搭配分析、人工复核与 SQLite 存储
- 导出反馈明细及问题汇总；Java 校验导出数据

当前尚未实现自动分类或自动分发。实验使用 15 条历史评论和 5 条模拟新反馈；现有评估仅有一条已标注查询，不能据此推断实际效果。

## 数据

原始数据及包含评论文本的样本暂未上传。数据来源： https://doi.org/10.17632/dnkdxxdpzk.1 。请确认许可后自行获取原始数据，保存为项目根目录的 `reviews_all_GenAI.csv`。

## 运行

需要 Python 3.11 或更高版本、uv。当前依赖配置尚未包含 Streamlit，在本地执行以下命令将其加入依赖：

```bash
uv add streamlit
uv run python -m nltk.downloader punkt_tab
uv run python prepare_pilot.py
uv run python import_feedback.py
uv run python -m streamlit run app.py
```

评估模式：先运行 `uv run python prepare_pilot.py --eval`，再运行 `uv run python import_feedback.py --eval`。标注文件仅适用于对应实验样本。

## 文件

- `prepare_pilot.py`：准备实验样本
- `preprocess_feedback.py`：文本预处理
- `import_feedback.py`：检索、降维和实验评估
- `feedback_collocations.py`：词语搭配分析
- `app.py`：人工复核界面及结果导出
- `ReviewExportCheck.java`：校验导出文件
