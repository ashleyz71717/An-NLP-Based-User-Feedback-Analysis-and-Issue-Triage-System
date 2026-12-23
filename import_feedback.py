import sys
import csv
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.decomposition import TruncatedSVD

from preprocess_feedback import preprocess_review #导入我自己的函数

run_evaluation = "--eval" in sys.argv
input_name = "chatgpt_feedback_eval.csv" if run_evaluation else "chatgpt_feedback_pilot.csv"
csv_path = Path(__file__).with_name(input_name)
required_fields = ("feedback_id", "date", "text", "source_url", "batch")


valid_reviews = []
seen_reviews = {}
empty_text_count = 0
duplicate_count = 0
conflict_count = 0
invalid_count = 0

with csv_path.open(encoding="utf-8-sig", newline="") as file_in:
    reader = csv.DictReader(file_in)

    missing_fields = set(required_fields) - set(reader.fieldnames or [])
    if missing_fields:
        raise SystemExit(f"CSV 缺少必填列：{', '.join(sorted(missing_fields))}")

    for row in reader:
        text = (row["text"] or "").strip()
        if not text:
            empty_text_count += 1
            print(f"第 {reader.line_num} 行读到一条空正文")
            continue

        record = {field: (row[field] or "").strip() for field in required_fields}
        if not all(record.values()) or record["batch"] not in ("history", "incoming"):
            invalid_count += 1
            print(f"第 {reader.line_num} 行读到一条字段缺失或批次无效的记录")
            continue

        feedback_id = record["feedback_id"]

        if feedback_id in seen_reviews:
            if seen_reviews[feedback_id] == record:
                duplicate_count += 1
            else:
                conflict_count += 1
                print(f"第 {reader.line_num} 行读到一个冲突编号 {feedback_id}")
            continue

        seen_reviews[feedback_id] = record
        valid_reviews.append(row)

print("有效反馈数量", len(valid_reviews))
print("空正文数量", empty_text_count)
print("重复记录数量", duplicate_count)
print("编号冲突数量", conflict_count)
print("其他无效记录数量", invalid_count)

for row in valid_reviews:
    row["tokens_by_sentence"] = preprocess_review(row["text"])

history_texts = []
incoming_texts = []

for row in valid_reviews:
    words = []

    for sentence_tokens in row["tokens_by_sentence"]:
        words.extend(sentence_tokens)

    review_text = " ".join(words)

    if row["batch"] == "history":
        history_texts.append(review_text)
    elif row["batch"] == "incoming":
        incoming_texts.append(review_text)

print("历史评论数量", len(history_texts))
print("新反馈数量", len(incoming_texts))

vectorizer = TfidfVectorizer(
    tokenizer=str.split,
    token_pattern=None,
    lowercase=False,
)

history_matrix = vectorizer.fit_transform(history_texts)
incoming_matrix = vectorizer.transform(incoming_texts)

print("历史矩阵形状", history_matrix.shape)
print("新反馈矩阵形状", incoming_matrix.shape)

history_reviews = [row for row in valid_reviews if row["batch"] == "history"]
incoming_reviews = [row for row in valid_reviews if row["batch"] == "incoming"]

similarity_scores = cosine_similarity(incoming_matrix, history_matrix)
print("相似度矩阵形状", similarity_scores.shape)

match_rows = []

for incoming_index, incoming_review in enumerate(incoming_reviews):
    print("\n新反馈编号", incoming_review["feedback_id"])
    print("新反馈原文", incoming_review["text"])

    scores = similarity_scores[incoming_index]
    ranked_indices = sorted(
        range(len(scores)),
        key=lambda history_index: scores[history_index],
        reverse=True,
    )
    top_indices = [index for index in ranked_indices if scores[index] > 0][:3]

    if not top_indices:
        print("待复核：没有找到得分高于 0 的历史反馈")
        match_rows.append({
            "incoming_id": incoming_review["feedback_id"],
            "incoming_text": incoming_review["text"],
            "history_id": "",
            "history_text":"",
            "rank": "",
            "score": "",
            "status": "待复核",
            "source_url": "",
        })
        continue

    for rank, history_index in enumerate(top_indices, start=1):
        history_review = history_reviews[history_index]
        match_rows.append({
            "incoming_id": incoming_review["feedback_id"],
            "incoming_text": incoming_review["text"],
            "history_id": history_review["feedback_id"],
            "history_text": history_review["text"],
            "rank": rank,
            "score": f"{scores[history_index]:.6f}",
            "status": "候选",
            "source_url": history_review["source_url"],
        })

        print(f"第 {rank} 名，相似度 {scores[history_index]:.3f}")
        print("历史反馈编号", history_review["feedback_id"])
        print("历史反馈原文", history_review["text"])


output_name = "feedback_matches_eval.csv" if run_evaluation else "feedback_matches.csv"
output_path = csv_path.with_name(output_name)
fieldnames = [
    "incoming_id", "incoming_text","history_id", "history_text","rank", "score", "status", "source_url"
]

with output_path.open("w", encoding="utf-8-sig", newline="") as file_out:
    writer = csv.DictWriter(file_out, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(match_rows)

print("导出结果行数", len(match_rows))
print("结果文件", output_path)

if run_evaluation:
    triage_path = Path(__file__).resolve().with_name("triage_eval.tsv")
    exported_count = 0

    with triage_path.open("w", encoding="utf-8") as triage_file:
        for match in match_rows:
            if match["status"] == "待复核":
                summary = "没有找到得分高于 0 的历史反馈"
            elif match["rank"] == 1:
                summary = (
                    f"历史反馈编号 {match['history_id']}，"
                    f"余弦相似度 {match['score']}"
                )
            else:
                continue

            triage_file.write(
                f"{match['incoming_id']}\t{match['status']}\t{summary}\n"
            )
            exported_count += 1

    print("Java 分诊摘要行数", exported_count)
    print("Java 分诊摘要文件", triage_path)

svd = TruncatedSVD(n_components=4, random_state=42)

history_reduced = svd.fit_transform(history_matrix)
incoming_reduced = svd.transform(incoming_matrix)
svd_scores = cosine_similarity(incoming_reduced, history_reduced)

print("\nSVD 历史矩阵形状", history_reduced.shape)
print("SVD 新反馈矩阵形状", incoming_reduced.shape)

relevant_ids_by_query = {}
hits_at_3 = {"TF-IDF": 0, "SVD": 0}

if run_evaluation:
    labels_path = Path(__file__).resolve().parent / "data" / "feedback_eval_labels.csv"
    with labels_path.open(encoding="utf-8-sig", newline="") as labels_file:
        for label in csv.DictReader(labels_file):
            relevant_ids_by_query.setdefault(label["incoming_id"], set()).add(
                label["relevant_history_id"]
            )

labeled_query_count = sum(
    review["feedback_id"] in relevant_ids_by_query
    for review in incoming_reviews
)

for query_index, review in enumerate(incoming_reviews):
    print("\n新反馈", review["text"])

    for method, score_matrix in [
        ("TF-IDF", similarity_scores),
        ("SVD", svd_scores),
    ]:
        scores = score_matrix[query_index]
        ranked = sorted(
            range(len(scores)),
            key=lambda index: scores[index],
            reverse=True,
        )
        top_indices = [index for index in ranked if scores[index] > 0][:3]
        relevant_ids = relevant_ids_by_query.get(review["feedback_id"], set())
        if any(
            history_reviews[index]["feedback_id"] in relevant_ids
            for index in top_indices
        ):
            hits_at_3[method] += 1

        print(method, "前三名")
        if not top_indices:
            print("待复核")
            continue

        for rank, index in enumerate(top_indices, start=1):
            print(rank, round(scores[index], 3), history_reviews[index]["text"])

if run_evaluation:
    if labeled_query_count == 0:
        print("\nNo labeled queries found in this evaluation batch.")
    else:
        print(f"\nLabeled queries: {labeled_query_count}")
        for method, hit_count in hits_at_3.items():
            hit_rate = hit_count / labeled_query_count
            print(f"{method} Hit@3: {hit_count}/{labeled_query_count} ({hit_rate:.1%})")