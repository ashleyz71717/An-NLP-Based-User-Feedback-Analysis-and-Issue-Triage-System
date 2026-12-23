import csv
from collections import Counter
from math import log2
from pathlib import Path

from preprocess_feedback import preprocess_review


def count_bigrams(sentences):
    """逐句统计相邻词对。"""
    counts = Counter()
    for words in sentences:
        counts.update(zip(words, words[1:]))
    return counts


def main():
    csv_path = Path(__file__).with_name("chatgpt_feedback_pilot.csv")
    pair_counts = Counter()
    examples = {}

    with csv_path.open(encoding="utf-8-sig", newline="") as csv_file:
        for row in csv.DictReader(csv_file):
            sentence_tokens = preprocess_review(row["text"])
            review_counts = count_bigrams(sentence_tokens)
            pair_counts.update(review_counts)

            for pair in review_counts:
                examples.setdefault(pair, row["text"])

    total_pairs = sum(pair_counts.values())
    print(f"相邻词对总数：{total_pairs}")

    left_counts = Counter()
    right_counts = Counter()
    for (left, right), count in pair_counts.items():
        left_counts[left] += count
        right_counts[right] += count

    # 至少出现两次的词对才进入排名，减少偶然搭配的影响。
    results = []
    for (left, right), count in pair_counts.items():
        if count >= 2:
            expected = left_counts[left] * right_counts[right] / total_pairs
            pmi = log2(count / expected)
            results.append((pmi, count, left, right))

    results.sort(reverse=True)

    if not results:
        print("当前样本中没有出现至少两次的相邻词对。")

    for pmi, count, left, right in results[:10]:
        print(f"{left} {right} | 频次 {count} | PMI {pmi:.2f}")
        print(f"  反馈示例：{examples[(left, right)]}")


if __name__ == "__main__":
    main()