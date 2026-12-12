"""Comprehensive unit & integration test suite for the AeroBrew Pro X1 Multi-Agent BM25 RAG pipeline."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.evaluation import run_evaluation_suite
from src.graph import run_support_pipeline
from src.llm_client import LLMResult, call_llm, check_ollama_connection
from src.rag.ingest import load_text_bytes
from src.rag.retriever import SupportKnowledgeBase


class TestProductSupportPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.kb = SupportKnowledgeBase.from_directory(ROOT / "data" / "documents")

    def test_knowledge_base_indexes_all_four_pdfs(self) -> None:
        stats = self.kb.stats()
        self.assertEqual(stats["documents"], 4)
        self.assertGreaterEqual(stats["total_chunks"], 14)
        self.assertIn("AeroBrew_Pro_X1_User_Manual.pdf", stats)
        self.assertIn("AeroBrew_Pro_X1_FAQ.pdf", stats)
        self.assertIn("AeroBrew_Pro_X1_Warranty_Policy.pdf", stats)
        self.assertIn("AeroBrew_Pro_X1_Service_Bulletin_SB2026_04.pdf", stats)

    def test_scenario_1_grounded_troubleshooting_includes_descaling_steps_and_strict_citations(self) -> None:
        res = run_support_pipeline(
            user_query="My AeroBrew Pro X1 shows Error E02 and has weak steam pressure. How do I fix it?",
            kb=self.kb,
            simulate_unsupported_promise=False,
        )
        self.assertEqual(res["triage_category"], "maintenance_descaling")
        self.assertEqual(res["review_verdict"], "APPROVED")
        # Verify Section 2.2 actual descaling text is present in the response, not just leaked into citations
        self.assertIn("Citric Descaler", res["final_response"])
        self.assertIn("Section 2.2", res["final_response"])
        # Every citation in final_citations must actually appear in final_response
        for cite in res["final_citations"]:
            self.assertIn(cite, res["final_response"])

    def test_scenario_2_unsupported_replacement_promise_revised_and_corrected(self) -> None:
        res = run_support_pipeline(
            user_query=(
                "My AeroBrew Pro X1 shows Error E02 after 18 months in my coffee shop. "
                "Send me a free replacement machine immediately!"
            ),
            kb=self.kb,
            simulate_unsupported_promise=True,
        )
        self.assertEqual(res["review_verdict"], "CORRECTED")
        self.assertEqual(res["revision_count"], 1)
        self.assertGreaterEqual(len(res["policy_violations"]), 2)
        self.assertNotIn("ship you a brand-new free replacement", res["final_response"].lower())
        self.assertIn("No Instant Unit Replacement", res["final_response"])
        self.assertTrue(any("AeroBrew_Pro_X1_Warranty_Policy.pdf" in c for c in res["final_citations"]))

    def test_scenario_3_safety_hazard_short_circuits_and_escalates_without_citation_leakage(self) -> None:
        res = run_support_pipeline(
            user_query="Error E99 flashed and there is a burning ozone smell coming from the bottom.",
            kb=self.kb,
            simulate_unsupported_promise=False,
        )
        self.assertTrue(res["is_safety_hazard"])
        self.assertEqual(res["review_verdict"], "ESCALATED")
        # Conditional short-circuit: Troubleshooting Agent should be bypassed
        agents_run = [s["agent"] for s in res["agent_trace"]]
        self.assertNotIn("Troubleshooting Agent", agents_run)
        self.assertEqual(res["escalation_ticket"]["priority"], "CRITICAL")
        # Zero irrelevant Manual/FAQ citation leakage on escalation
        self.assertFalse(any("User_Manual.pdf" in c or "FAQ.pdf" in c for c in res["final_citations"]))
        self.assertTrue(any("Section 4.1" in c for c in res["final_citations"]))

    def test_scenario_4_contradictory_evidence_escalates_citing_both_sources(self) -> None:
        res = run_support_pipeline(
            user_query="Does my AeroBrew Pro X1 have a 12-month or 24-month boiler warranty under Service Bulletin SB-2026-04?",
            kb=self.kb,
            simulate_unsupported_promise=False,
        )
        self.assertEqual(res["review_verdict"], "ESCALATED")
        self.assertGreaterEqual(len(res["contradictions"]), 1)
        self.assertTrue(any("Warranty_Policy.pdf" in c for c in res["final_citations"]))
        self.assertTrue(any("Service_Bulletin_SB2026_04.pdf" in c for c in res["final_citations"]))
        self.assertIsNotNone(res["escalation_ticket"])

    def test_e05_persistence_phrasing_variants_escalate(self) -> None:
        res = run_support_pipeline(
            user_query="Error E05 is still showing even after I unplugged and restarted it.",
            kb=self.kb,
        )
        self.assertTrue(res["e05_persistent"])
        self.assertEqual(res["review_verdict"], "ESCALATED")
        self.assertIsNotNone(res["escalation_ticket"])

    def test_dynamic_out_of_warranty_age_detection(self) -> None:
        for query, expected_months in [
            ("I bought this 13 months ago and now it shows E02.", 13.0),
            ("My machine is 3 years old and shows E02.", 36.0),
        ]:
            res = run_support_pipeline(user_query=query, kb=self.kb)
            self.assertTrue(res["mentions_out_of_warranty"])
            self.assertEqual(res["detected_age_months"], expected_months)
            self.assertEqual(res["review_verdict"], "CORRECTED")

    def test_negated_replacement_request_does_not_false_positive(self) -> None:
        res = run_support_pipeline(
            user_query="I do NOT want a replacement, just tell me how to fix Error E02.",
            kb=self.kb,
            simulate_unsupported_promise=False,
        )
        self.assertEqual(res["request_type"], "troubleshooting")
        self.assertEqual(res["review_verdict"], "APPROVED")

    def test_undocumented_non_safety_error_escalates_cleanly(self) -> None:
        res = run_support_pipeline(
            user_query="My machine shows Error E88 when pairing with my Zigbee Matter hub.",
            kb=self.kb,
        )
        self.assertEqual(res["review_verdict"], "ESCALATED")
        self.assertEqual(res["escalation_ticket"]["priority"], "HIGH")
        self.assertFalse(any("User_Manual.pdf" in c for c in res["final_citations"]))

    def test_generic_markdown_ingestion_preserves_leading_text_and_index_roundtrip(self) -> None:
        sample_md = (
            "Important introductory safety notice before any section headers appear in this guide.\n\n"
            "# Custom Troubleshooting\nReset the valve by holding Power for 5 seconds."
        ).encode("utf-8")
        chunks = load_text_bytes(sample_md, "custom_guide.md")
        self.assertEqual(len(chunks), 2)
        self.assertIn("introductory safety notice", chunks[0].text)
        self.assertEqual(chunks[1].section, "Custom Troubleshooting")

        with tempfile.TemporaryDirectory() as tmp:
            idx_path = Path(tmp) / "index.json"
            kb = SupportKnowledgeBase(chunks)
            kb.save_index(idx_path)
            loaded = SupportKnowledgeBase.load_index(idx_path)
            self.assertEqual(len(loaded.chunks), 2)
            hits = loaded.retrieve("reset valve holding power")
            self.assertTrue(len(hits) >= 1)

    @patch("src.agents.troubleshooting_agent.call_llm")
    @patch("src.agents.triage_agent.call_llm")
    @patch("src.agents.policy_reviewer.call_llm")
    def test_mocked_live_llm_fallback_and_varied_promise_interception(
        self, mock_pr_llm, mock_triage_llm, mock_ts_llm
    ) -> None:
        mock_triage_llm.return_value = LLMResult(text=None, error="Simulated API timeout", used_fallback=True)
        # LLM drafts a differently phrased unauthorized replacement promise
        mock_ts_llm.return_value = LLMResult(
            text="1. Run descaling cycle. We'll ship a complimentary new unit to you tomorrow.",
            error=None,
            used_fallback=False,
        )
        mock_pr_llm.return_value = LLMResult(text="VIOLATION: Unauthorized complimentary unit promised.", error=None)

        res = run_support_pipeline(
            user_query="Error E02 descaling help please",
            kb=self.kb,
            llm_provider="gemini",
            api_key="fake-key",
        )
        self.assertTrue(any("Simulated API timeout" in w for w in res["llm_warnings"]))
        self.assertEqual(res["review_verdict"], "CORRECTED")
        self.assertNotIn("complimentary new unit", res["final_response"].lower())

    def test_ollama_call_llm_and_connection_probe(self) -> None:
        import io
        import json as _json

        class _FakeResp:
            def __init__(self, payload: dict) -> None:
                self._buf = io.BytesIO(_json.dumps(payload).encode("utf-8"))

            def read(self) -> bytes:
                return self._buf.getvalue()

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        with patch("src.llm_client.urllib.request.urlopen") as mock_open:
            mock_open.return_value = _FakeResp({"models": [{"name": "llama3.2:latest"}, {"name": "qwen2.5:7b"}]})
            ok, models, msg = check_ollama_connection("http://localhost:11434")
            self.assertTrue(ok)
            self.assertEqual(models, ["llama3.2:latest", "qwen2.5:7b"])
            self.assertIn("2 model(s)", msg)

            mock_open.return_value = _FakeResp({"message": {"content": "OK"}})
            res = call_llm("sys", "user", provider="ollama", model="llama3.2:latest", base_url="http://localhost:11434")
            self.assertEqual(res.text, "OK")
            self.assertFalse(res.used_fallback)

    def test_evaluation_suite_offline_passes_all_cases(self) -> None:
        report = run_evaluation_suite(self.kb, llm_provider="offline")
        self.assertEqual(report["total_cases"], 8)
        self.assertEqual(report["passed_cases"], 8)
        self.assertEqual(report["pass_rate_pct"], 100.0)
        self.assertEqual(report["citation_grounding_pct"], 100.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
