import sys
import csv
from pathlib import Path

# 读取只包含chatgpt的反馈
csv_path = Path(__file__).with_name("reviews_all_GenAI.csv")
chatgpt_reviews = []

with csv_path.open(encoding="utf-8-sig", newline="") as file_in:
    reader = csv.DictReader(file_in)
    for row in reader:
        if row["package_name"] == "com.openai.chatgpt":
           chatgpt_reviews.append(row)

print(len(chatgpt_reviews))

# 将2025-11-22之前与当天的反馈分类
history_candidates = []
incoming_candidates = []

for row in chatgpt_reviews:
    review_date = row["at_utc"][:10]

    if review_date < "2025-11-22":
        history_candidates.append(row)
    elif review_date == "2025-11-22":
        incoming_candidates.append(row)

print("历史候选数量", len(history_candidates))
print("模拟新到候选数量", len(incoming_candidates))

keywords = ("upload", "attach", "pdf", "limit", "voice")

for batch, candidates in [
    ("history", history_candidates),
    ("incoming", incoming_candidates),
]:
    print("\n批次", batch)
    shown = 0

    for row in candidates:
        text = row["content"]

        if any(keyword in text.lower() for keyword in keywords):
            print(row["review_id"], text)
            shown += 1

            if shown == 10:
                break

build_evaluation = "--eval" in sys.argv

if build_evaluation:
    expected_history_id = "f23754c5-4879-47fe-a54f-f6ce1c0053f8"
    test_incoming_id = "228f555c-49c1-4297-b6bd-cf80108af1df"

    history_candidates.sort(
        key=lambda row: row["review_id"] != expected_history_id
    )
    incoming_candidates.sort(
        key=lambda row: row["review_id"] != test_incoming_id
    )

history_sample = []
incoming_sample = []

seen_ids = set()
seen_texts = set()

groups = [
    (history_candidates, history_sample, 15),
    (incoming_candidates, incoming_sample, 5)
]

for candidates, sample, limit in groups:

    for row in candidates:
        text = row["content"].strip()

        if not text:
            continue

        review_id = row["review_id"]
        normalized_text = " ".join(text.casefold().split())

        if review_id in seen_ids or normalized_text in seen_texts:
            continue

        sample.append(row)
        seen_ids.add(review_id)
        seen_texts.add(normalized_text)

        if len(sample) == limit:
            break

print("历史反馈样本数量", len(history_sample))
print("新反馈样本数量", len(incoming_sample))


output_name = (
    "chatgpt_feedback_eval.csv"
    if build_evaluation
    else "chatgpt_feedback_pilot.csv"
)

# 将两组反馈样本写进同一个csv
output_path = csv_path.with_name(output_name)
fieldnames = ["feedback_id", "date", "text", "source_url", "rating", "batch"]
source_url = "https://doi.org/10.17632/dnkdxxdpzk.1"

with output_path.open("w", encoding="utf-8-sig", newline="") as file_out:
    writer = csv.DictWriter(file_out, fieldnames=fieldnames)
    writer.writeheader()

    for batch, sample in [("history", history_sample), ("incoming", incoming_sample)]:
        for row in sample:
            writer.writerow({
                "feedback_id": row["review_id"],
                "date": row["at_utc"],
                "text": row["content"],
                "source_url": source_url,
                "rating": row["score"],
                "batch": batch,
            })

print("样本文件已导出", output_path)

# 重新打开导出的文件，核对实际写入的数量
with output_path.open(encoding="utf-8-sig", newline="") as file_in:
    exported_rows = list(csv.DictReader(file_in))

print("导出总数", len(exported_rows))
print("导出历史反馈数量", sum(row["batch"] == "history" for row in exported_rows))
print("导出新反馈数量", sum(row["batch"] == "incoming" for row in exported_rows))
