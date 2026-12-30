"""Streamlit triage workbench with evidence, human overrides and eval dashboard."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pandas as pd
import streamlit as st

from .config import ROOT
from .store import Store


def _read_csv(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def main() -> None:
    st.set_page_config(page_title="AI 应用反馈分诊台", layout="wide")
    st.title("AI 应用反馈分诊台 · v1")
    st.caption("英文 AI 应用用户评论 → 带证据的分类、历史问题匹配与分流建议；低置信/高风险交人工")

    tab_inbox, tab_catalog, tab_eval, tab_about = st.tabs(["分诊工作台", "历史问题库", "评估看板", "产品与口径"])

    feedbacks = {r["feedback_id"]: r for r in _read_csv(ROOT / "eval" / "sample_feedback.csv")}
    catalog = json.loads((ROOT / "data" / "issue_catalog.json").read_text(encoding="utf-8"))["issues"] \
        if (ROOT / "data" / "issue_catalog.json").is_file() else []
    decisions = _read_csv(ROOT / "data" / "decisions_B2_llm_agent.csv") or _read_csv(ROOT / "data" / "decisions_B0_tfidf_rule.csv")
    store = Store()

    with tab_inbox:
        if not feedbacks or not decisions:
            st.info("缺少样例反馈或决策文件，请先运行 `uv run python -m feedback_triage eval`。")
        else:
            by_id = {d["feedback_id"]: d for d in decisions}
            reviews = store.get_reviews()
            ids = [i for i in feedbacks if i in by_id]
            col1, col2 = st.columns([1, 2.4])
            with col1:
                selected = st.selectbox(
                    "选择一条新反馈",
                    ids,
                    format_func=lambda i: f"[{by_id[i]['action']}] {feedbacks[i]['text'][:55]} ({i[:8]})",
                )
            fb = feedbacks[selected]
            d = by_id[selected]
            rev = reviews.get(selected, {})
            with col2:
                st.subheader("反馈原文")
                st.write(fb["text"])
                st.caption(f"评分 {fb['rating']}/5 · 日期 {fb['date']} · 版本 {fb.get('version','')}")
                st.subheader("模型分诊建议（附证据）")
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("类型", d["feedback_type"], f"置信 {d['type_conf']}")
                c2.metric("组件 / 负责人", d["component"], d["owner"])
                c3.metric("优先级", d["priority"])
                c4.metric("建议处置", rev.get("action") or d["action"], "人工已改" if rev else ("自动" if d["auto"] == "True" else "待人工"))
                st.write(f"**匹配问题**：{d['matched_issue_id']} · 匹配置信 {d['match_conf']} · 与第二名分差 {d['margin']}")
                if d.get("evidence_quote"):
                    st.info(f"证据原话：{d['evidence_quote']}")
                st.caption(f"理由：{d['rationale']} ｜ 工具链：{d['tool_trace']}" )
                if d.get("human_reason"):
                    st.warning(f"人工复核原因：{d['human_reason']}")

                st.subheader("人工复核 / 覆写")
                issue_ids = ["NEW", ""] + [i["issue_id"] for i in catalog]
                action = st.selectbox("最终处置", ["link_existing", "new_issue_draft", "no_action", "human_review"],
                                      index=["link_existing", "new_issue_draft", "no_action", "human_review"].index(
                                          rev.get("action") or d["action"]))
                matched = st.selectbox("关联问题", issue_ids,
                                       index=issue_ids.index(rev.get("matched_issue_id") or d["matched_issue_id"])
                                       if (rev.get("matched_issue_id") or d["matched_issue_id"]) in issue_ids else 0)
                note = st.text_area("复核备注", value=rev.get("note", ""))
                if st.button("保存复核决定"):
                    store.override(selected, action, matched or None, note)
                    st.success("已保存并写入审计日志")

            detail_rows = []
            for i in ids:
                dd = by_id[i]
                rr = reviews.get(i, {})
                detail_rows.append({
                    "feedback_id": i, "text": feedbacks[i]["text"], "rating": feedbacks[i]["rating"],
                    "predicted_type": dd["feedback_type"], "final_action": rr.get("action") or dd["action"],
                    "matched_issue_id": rr.get("matched_issue_id") or dd["matched_issue_id"],
                    "owner": dd["owner"], "priority": dd["priority"], "auto": dd["auto"],
                    "human_reason": dd["human_reason"], "note": rr.get("note", ""),
                })
            st.download_button("下载分诊明细 CSV", data=store.export_csv(detail_rows),
                               file_name="triage_details.csv", mime="text/csv")

    with tab_catalog:
        if catalog:
            df = pd.DataFrame([{
                "issue_id": i["issue_id"], "title": i["title"], "component": i["component"],
                "owner": i["owner"], "status": i.get("status", "open"),
                "historical_count": i["size"], "first_seen": i["first_seen"],
                "last_seen": i["last_seen"], "aliases": ", ".join(i.get("aliases", [])[:5]),
            } for i in catalog])
            st.dataframe(df, use_container_width=True)
        else:
            st.info("未找到 data/issue_catalog.json")

    with tab_eval:
        report = ROOT / "reports" / "eval_results.json"
        if not report.is_file():
            st.info("尚未生成评估报告，请先运行 `uv run python -m feedback_triage eval`。")
        else:
            data = json.loads(report.read_text(encoding="utf-8"))
            rows = []
            for name, r in data["results"].items():
                rows.append({
                    "方法": name, "Macro-F1": r["macro_f1"], "Hit@1": r["hit_at_1"],
                    "Hit@3": r["hit_at_3"], "MRR": r["mrr"], "新问题召回": r["new_issue_recall"],
                    "处置准确率": r["expected_action_accuracy"], "自动覆盖率": r["auto_coverage"],
                    "自动精确率": r["auto_precision"], "人工复核率": r["human_review_rate"],
                    "tokens/100条": r["tokens_per_100"],
                })
            st.dataframe(pd.DataFrame(rows), use_container_width=True)
            st.markdown((ROOT / "reports" / "eval.md").read_text(encoding="utf-8"))

    with tab_about:
        st.markdown((ROOT / "docs" / "product.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
