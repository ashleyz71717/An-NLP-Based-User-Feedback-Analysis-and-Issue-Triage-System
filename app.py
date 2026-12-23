import csv
from pathlib import Path

import sqlite3
from contextlib import closing

import streamlit as st

from collections import Counter
from io import StringIO

st.title("ChatGPT 用户反馈分诊")

matches_path = Path(__file__).with_name("feedback_matches.csv")
if not matches_path.is_file():
    st.error("找不到 feedback_matches.csv。请先运行 import_feedback.py。")
    st.stop()

matches_by_id = {}

with matches_path.open(encoding="utf-8-sig", newline="") as file_in:
    for row in csv.DictReader(file_in):
        incoming_id = row["incoming_id"]

        if incoming_id not in matches_by_id:
            matches_by_id[incoming_id] = []

        matches_by_id[incoming_id].append(row)

if not matches_by_id:
    st.info("结果表里还没有反馈。")
    st.stop()

selected_id = st.selectbox(
    "选择一条新反馈",
    options=list(matches_by_id),
    format_func=lambda review_id: (
        f"{matches_by_id[review_id][0]['incoming_text'][:60]} [{review_id[:8]}]"
    ),
)

selected_rows = matches_by_id[selected_id]

st.subheader("新反馈原文")
st.text(selected_rows[0]["incoming_text"])

st.subheader("历史候选")
for row in selected_rows:
    if row["status"] == "待复核":
        st.warning("待复核｜没有找到得分高于 0 的历史反馈")
        continue

    st.write(f"第 {row['rank']} 名 · 相似度 {float(row['score']):.3f}")
    st.text(row["history_text"])
    st.caption(f"历史反馈编号 {row['history_id']}")

db_path = Path(__file__).with_name("feedback_reviews.db")

with closing(sqlite3.connect(db_path)) as connection, connection:
    connection.execute("""
        CREATE TABLE IF NOT EXISTS reviews (
            incoming_id TEXT PRIMARY KEY,
            decision TEXT NOT NULL,
            history_id TEXT,
            note TEXT NOT NULL
        )
    """)
    saved_review = connection.execute(
        "SELECT decision, history_id, note FROM reviews WHERE incoming_id = ?",
        (selected_id,),
    ).fetchone()

st.subheader("人工复核")

decisions = ["待复核", "关联已有问题", "登记新问题"]
saved_decision, saved_history_id, saved_note = (
    saved_review if saved_review else ("待复核", None, "")
)

decision = st.selectbox(
    "处理决定",
    decisions,
    index=decisions.index(saved_decision),
    key=f"decision_{selected_id}",
)

chosen_history_id = None

if decision == "关联已有问题":
    candidates = {
        row["history_id"]: row
        for row in selected_rows
        if row["history_id"]
    }

    if candidates:
        history_ids = [None, *candidates]
        saved_index = (
            history_ids.index(saved_history_id)
            if saved_history_id in candidates
            else 0
        )

        chosen_history_id = st.selectbox(
            "选择要关联的历史反馈",
            history_ids,
            index=saved_index,
            format_func=lambda history_id: (
                "请选择"
                if history_id is None
                else f"第 {candidates[history_id]['rank']} 名 · "
                     f"{candidates[history_id]['history_text'][:60]}"
            ),
            key=f"history_{selected_id}",
        )
    else:
        st.info("这条反馈目前没有历史候选，可以登记新问题或保留待复核。")

note = st.text_area("备注", value=saved_note, key=f"note_{selected_id}")

if st.button("保存复核决定"):
    if decision == "关联已有问题" and chosen_history_id is None:
        st.error("请先选中一条历史反馈。")
    else:
        with closing(sqlite3.connect(db_path)) as connection, connection:
            connection.execute("""
                INSERT INTO reviews (incoming_id, decision, history_id, note)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(incoming_id) DO UPDATE SET
                    decision = excluded.decision,
                    history_id = excluded.history_id,
                    note = excluded.note
            """, (selected_id, decision, chosen_history_id, note.strip()))

        st.success("复核决定已保存。")

with closing(sqlite3.connect(db_path)) as connection:
    saved_reviews = {
        incoming_id: (decision, history_id, note)
        for incoming_id, decision, history_id, note in connection.execute(
            "SELECT incoming_id, decision, history_id, note FROM reviews"
        )
    }

detail_rows = []

for incoming_id, rows in matches_by_id.items():
    decision, history_id, note = saved_reviews.get(
        incoming_id, ("未复核", None, "")
    )

    if history_id:
        issue_id = f"history-{history_id}"
    elif decision == "登记新问题":
        issue_id = f"new-{incoming_id}"
    else:
        issue_id = ""

    detail_rows.append({
        "incoming_id": incoming_id,
        "incoming_text": rows[0]["incoming_text"],
        "issue_id": issue_id,
        "decision": decision,
        "history_id": history_id or "",
        "note": note,
    })

issue_counts = Counter(
    (row["issue_id"], row["decision"]) for row in detail_rows
)

summary_rows = [
    {"issue_id": issue_id, "decision": decision, "feedback_count": count}
    for (issue_id, decision), count in issue_counts.items()
]


def make_csv(rows):
    output = StringIO()
    writer = csv.DictWriter(output, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    return output.getvalue().encode("utf-8-sig")


st.subheader("导出跟进清单")
st.download_button(
    "下载反馈明细",
    data=make_csv(detail_rows),
    file_name="feedback_review_details.csv",
    mime="text/csv",
)
st.download_button(
    "下载问题汇总",
    data=make_csv(summary_rows),
    file_name="feedback_issue_summary.csv",
    mime="text/csv",
)