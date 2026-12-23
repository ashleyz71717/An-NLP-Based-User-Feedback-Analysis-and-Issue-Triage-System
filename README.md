# 英文用户反馈智能分析与问题分诊系统

以 ChatGPT 英文评论为例，通过相似反馈检索辅助产品运营人员查找历史评论、人工复核并整理跟进记录。

## 系统架构

```mermaid
flowchart TD
    A["原始评论数据 CSV"] --> B["样本准备：筛选、按日期切分、去重"]
    B --> C["历史评论与模拟新反馈 CSV"]
    C --> D["字段校验与文本预处理"]
    D --> E["TF-IDF 向量化与余弦相似度"]
    E --> F["输出最多 3 条相似历史评论"]
    F --> G["Streamlit 人工复核"]
    G --> H["SQLite 保存复核决定"]
    G --> I["导出反馈明细与问题汇总"]
    I --> J["Java 校验导出数据"]
    D --> K["SVD 降维对比与实验评估"]
    C --> L["词语搭配分析"]
```

**输入：** 评论 CSV，按日期划分为历史评论和模拟新反馈。  
**输出：** 相似历史评论候选、人工复核记录、反馈明细及问题汇总。

系统目前提供人工辅助分诊，**尚未实现自动分类、团队分发或自动关闭问题**。历史评论按日期选取，并不代表已被产品团队采纳。

## 代码结构

```text
.
├── app.py                     # 复核界面、SQLite 存储与结果导出
├── prepare_pilot.py           # 筛选数据并构建样本
├── preprocess_feedback.py     # 分句、分词与文本清洗
├── import_feedback.py         # 数据校验、相似检索与评估
├── feedback_collocations.py   # 相邻词对与 PMI 分析
├── ReviewExportCheck.java     # 校验明细与汇总数据
├── feedback_eval_labels.csv   # 评估样本的相关性标注
├── pyproject.toml             # Python 项目与依赖配置
├── uv.lock                    # 已锁定的依赖
└── .gitignore                 # 排除环境、数据与运行产物
```

## 数据与运行

原始评论及样本暂未上传；数据来源：[Mendeley Data 数据集](https://doi.org/10.17632/dnkdxxdpzk.1)。确认许可后自行获取原始数据，将其保存为项目根目录的 `reviews_all_GenAI.csv`。

需要 Python 3.11 或更高版本和 uv。现有依赖配置尚未包含 Streamlit，可在本地执行：

```bash
uv add streamlit
uv run python -m nltk.downloader punkt_tab
uv run python prepare_pilot.py
uv run python import_feedback.py
uv run python -m streamlit run app.py
```

评估模式依次运行 `uv run python prepare_pilot.py --eval` 和 `uv run python import_feedback.py --eval`。普通模式先运行 `import_feedback.py`，生成 `feedback_matches.csv` 后再启动界面。

## 实验范围

当前试验包含 15 条历史评论和 5 条模拟新反馈；现有评估文件只标注了一条查询的相关历史评论，结果不足以证明系统在实际业务中的准确率或分流效果。
