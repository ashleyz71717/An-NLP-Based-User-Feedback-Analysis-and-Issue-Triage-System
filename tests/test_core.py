import tempfile
import unittest
from pathlib import Path

from feedback_triage.engines import BaselineEngine, rule_classify
from feedback_triage.evaluator import _f1_macro, load_labels
from feedback_triage.models import Feedback, Issue
from feedback_triage.policy import apply_gate, classify_component, risk_flags
from feedback_triage.preprocess import content_key, light_stem, tokenize
from feedback_triage.retrieval import Retriever
from feedback_triage.store import Store


def sample_issues():
    return [
        Issue("ISS-001", "Cannot upload PDF files", "Users cannot attach PDF documents.",
              "upload_files", "Files & Attachments Team", ["PDF upload failed"],
              ["I can't upload a PDF to chat", "PDF attachment fails"]),
        Issue("ISS-002", "App crashes on startup", "The app closes immediately after launch.",
              "stability_performance", "App Reliability Team", ["crash on open"],
              ["App keeps crashing when I open it"]),
    ]


class CoreTests(unittest.TestCase):
    def test_preprocess_keeps_numbers_and_negation(self):
        toks = tokenize("GPT-4o 500 error, not working and can't upload PDFs")
        self.assertIn("500", toks)
        self.assertIn("not", toks)
        self.assertIn("cant", toks)
        self.assertIn("pdf", toks)
        self.assertEqual(light_stem("uploading"), "upload")
        self.assertEqual(content_key("  Can't  Upload  "), "cant upload")

    def test_rule_classifier(self):
        self.assertEqual(rule_classify("App keeps crashing after the update")[0], "bug")
        self.assertEqual(rule_classify("Please add dark mode support")[0], "feature_request")
        self.assertEqual(rule_classify("How do I change my plan?")[0], "question")
        self.assertEqual(rule_classify("Love this app, amazing help!")[0], "praise")
        self.assertEqual(rule_classify("❤️")[0], "other")

    def test_component_risk_and_gate(self):
        comp, owner = classify_component("I cannot upload a PDF file")
        self.assertEqual(comp, "upload_files")
        self.assertEqual(owner, "Files & Attachments Team")
        self.assertEqual(risk_flags("My private data was deleted"), ["private", "deleted"])
        action, auto, reason = apply_gate("bug", 0.9, "ISS-001", 0.9, 0.3,
                                          "Cannot upload PDF files", [], "upload_files")
        self.assertEqual((action, auto, reason), ("link_existing", True, ""))
        action, auto, reason = apply_gate("bug", 0.9, None, 0.0, 0.0,
                                          "Cannot upload PDF files", [], "upload_files")
        self.assertEqual((action, auto), ("new_issue_draft", False))
        action, auto, reason = apply_gate("bug", 0.9, "ISS-001", 0.9, 0.3,
                                          "Privacy leak when uploading", ["privacy"], "upload_files")
        self.assertEqual((action, reason), ("human_review", "risk_flag"))

    def test_retrieval_and_baseline(self):
        issues = sample_issues()
        r = Retriever(issues)
        hits = r.query("can't upload a PDF", top_k=2)
        self.assertIn("ISS-001", [h["issue_id"] for h in hits])
        engine = BaselineEngine(issues)
        d = engine.decide(Feedback("f1", "2025-11-22", "I can't upload a PDF to chat", 1))
        self.assertEqual(d.matched_issue_id, "ISS-001")
        self.assertEqual(d.feedback_type, "bug")
        self.assertIn("tfidf_cosine", d.tool_trace)

    def test_store_override_and_export(self):
        import json
        with tempfile.TemporaryDirectory() as td:
            store = Store(Path(td) / "t.db")
            store.override("f1", "link_existing", "ISS-001", "checked")
            self.assertEqual(store.get_reviews()["f1"]["note"], "checked")
            self.assertIn("link_existing", store.export_csv([{"feedback_id": "f1", "action": "link_existing"}]).decode("utf-8-sig"))

    def test_evaluator_metric(self):
        labels = ["bug", "feature_request", "question", "praise", "other"]
        self.assertAlmostEqual(_f1_macro(labels, labels), 1.0)
        self.assertLess(_f1_macro(labels, ["bug"] * len(labels)), 1.0)


if __name__ == "__main__":
    unittest.main()
