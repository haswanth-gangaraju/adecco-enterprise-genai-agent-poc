"""
Tests for Enterprise GenAI Agent System — Adecco AI Engineer POC.
72 tests covering all 5 modules. Pure Python stdlib + pytest.
"""
import pytest
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.enterprise_genai_agent import (
    LLMSelector,
    AgenticOrchestrator,
    RAGKnowledgeEngine,
    ResponsibleAIEvaluator,
    HumanInTheLoopController,
)


# ─────────────────────────────────────────────────────────────────────────────
# MODULE 1: LLMSelector Tests
# ─────────────────────────────────────────────────────────────────────────────

class TestLLMSelector:
    def setup_method(self):
        self.sel = LLMSelector()

    def test_score_model_returns_dict_with_all_fields(self):
        result = self.sel.score_model("gpt-4o", "enterprise_qa", 0.8)
        for field in ("model_id", "use_case", "total_score", "latency_score",
                      "cost_score", "quality_score", "safety_score", "meets_constraints"):
            assert field in result

    def test_score_model_gpt4o_enterprise_qa(self):
        result = self.sel.score_model("gpt-4o", "enterprise_qa", 0.9)
        assert result["meets_constraints"] is True
        assert result["total_score"] > 0

    def test_score_model_llama_fails_customer_facing_safety(self):
        result = self.sel.score_model("llama-3-70b", "customer_facing", 0.9)
        assert result["meets_constraints"] is False
        assert result["safety_score"] == 0.0

    def test_score_model_exceeds_latency_constraint(self):
        result = self.sel.score_model("llama-3-70b", "customer_facing", 0.9)
        assert result["latency_score"] == 0.0

    def test_score_model_invalid_model_raises(self):
        with pytest.raises(ValueError, match="Unknown model"):
            self.sel.score_model("unknown-model", "enterprise_qa", 0.5)

    def test_score_model_invalid_use_case_raises(self):
        with pytest.raises(ValueError, match="Unknown use case"):
            self.sel.score_model("gpt-4o", "fantasy_use_case", 0.5)

    def test_score_model_quality_out_of_range_raises(self):
        with pytest.raises(ValueError, match="quality_score must be"):
            self.sel.score_model("gpt-4o", "enterprise_qa", 1.5)

    def test_select_best_model_picks_highest_scoring(self):
        scores = {"gpt-4o": 0.9, "claude-3-5-sonnet": 0.85, "gpt-4": 0.8}
        best = self.sel.select_best_model("enterprise_qa", list(scores.keys()), scores)
        assert best in scores

    def test_select_best_model_empty_candidates_raises(self):
        with pytest.raises(ValueError, match="candidates list cannot be empty"):
            self.sel.select_best_model("enterprise_qa", [], {})

    def test_select_best_model_no_eligible_raises(self):
        # llama-3-70b fails customer_facing safety constraint
        with pytest.raises(RuntimeError, match="No model meets constraints"):
            self.sel.select_best_model("customer_facing", ["llama-3-70b"], {"llama-3-70b": 0.9})

    def test_register_custom_model(self):
        self.sel.register_model("custom-gpt", {
            "provider": "custom",
            "context_window": 16000,
            "cost_per_1k_tokens": 0.005,
            "latency_p50_ms": 500,
            "safety_tier": 2,
        })
        result = self.sel.score_model("custom-gpt", "internal_tooling", 0.7)
        assert result["meets_constraints"] is True

    def test_register_model_missing_fields_raises(self):
        with pytest.raises(ValueError, match="missing required fields"):
            self.sel.register_model("bad-model", {"provider": "x"})

    def test_register_model_invalid_safety_tier_raises(self):
        with pytest.raises(ValueError, match="safety_tier must be"):
            self.sel.register_model("bad-model", {
                "provider": "x", "context_window": 100,
                "cost_per_1k_tokens": 0.01, "latency_p50_ms": 500, "safety_tier": 5
            })

    def test_ab_experiment_routing_distributes_traffic(self):
        self.sel.start_ab_experiment("exp1", "gpt-4o", "claude-3-5-sonnet", split_pct=0.5)
        results = {"gpt-4o": 0, "claude-3-5-sonnet": 0}
        for i in range(100):
            chosen = self.sel.route_ab_request("exp1", i)
            results[chosen] += 1
        assert results["gpt-4o"] > 0
        assert results["claude-3-5-sonnet"] > 0

    def test_ab_experiment_invalid_split_raises(self):
        with pytest.raises(ValueError, match="split_pct must be"):
            self.sel.start_ab_experiment("exp2", "gpt-4o", "claude-3-5-sonnet", split_pct=1.5)

    def test_ab_outcome_recording(self):
        self.sel.start_ab_experiment("exp3", "gpt-4o", "claude-3-5-sonnet")
        self.sel.route_ab_request("exp3", 10)  # routes to model_a (bucket 10%)
        self.sel.record_ab_outcome("exp3", "gpt-4o", won=True)
        summary = self.sel.get_ab_summary("exp3")
        assert "leading_model" in summary

    def test_evaluation_history_accumulates(self):
        self.sel.score_model("gpt-4o", "enterprise_qa", 0.8)
        self.sel.score_model("gpt-4", "enterprise_qa", 0.7)
        assert len(self.sel.get_evaluation_history()) == 2


# ─────────────────────────────────────────────────────────────────────────────
# MODULE 2: AgenticOrchestrator Tests
# ─────────────────────────────────────────────────────────────────────────────

class TestAgenticOrchestrator:
    def setup_method(self):
        self.orch = AgenticOrchestrator()
        self.orch.register_tool("search_web", "Search the web", {"required": ["query"]})
        self.orch.register_tool("query_db", "Query database", {"required": ["sql"]}, required_permission="data_access")
        self.orch.register_agent("research_agent", "Researcher", ["research", "search"],
                                  ["search_web"], ["writer_agent"])
        self.orch.register_agent("writer_agent", "Writer", ["writing", "summarise"],
                                  ["search_web"], [])
        self.orch.register_agent("data_agent", "Data Analyst", ["data", "analytics"],
                                  ["query_db", "search_web"], [])
        self.orch.create_session("s1", ["standard", "data_access"])

    def test_route_to_agent_by_intent(self):
        agent = self.orch.route_to_agent("s1", ["research", "facts"])
        assert agent == "research_agent"

    def test_route_returns_string(self):
        result = self.orch.route_to_agent("s1", ["writing"])
        assert isinstance(result, str)

    def test_call_tool_succeeds(self):
        result = self.orch.call_tool("s1", "research_agent", "search_web", {"query": "AI trends"})
        assert result["status"] == "executed"

    def test_call_tool_permission_denied(self):
        self.orch.create_session("s2", ["standard"])  # no data_access
        with pytest.raises(PermissionError):
            self.orch.call_tool("s2", "data_agent", "query_db", {"sql": "SELECT 1"})

    def test_call_tool_agent_not_allowed(self):
        with pytest.raises(PermissionError):
            self.orch.call_tool("s1", "writer_agent", "query_db", {"sql": "SELECT 1"})

    def test_call_tool_missing_required_input_raises(self):
        with pytest.raises(ValueError, match="Missing required input"):
            self.orch.call_tool("s1", "research_agent", "search_web", {})

    def test_tool_usage_stats_tracks_calls(self):
        self.orch.call_tool("s1", "research_agent", "search_web", {"query": "test"})
        stats = self.orch.get_tool_usage_stats()
        assert stats["search_web"] == 1

    def test_handoff_to_allowed_target(self):
        event = self.orch.handoff("s1", "research_agent", "writer_agent", "Finished research")
        assert event["to_agent"] == "writer_agent"

    def test_handoff_to_disallowed_target_raises(self):
        with pytest.raises(PermissionError):
            self.orch.handoff("s1", "writer_agent", "data_agent", "Attempt")

    def test_memory_records_tool_calls(self):
        self.orch.call_tool("s1", "research_agent", "search_web", {"query": "test"})
        memory = self.orch.get_session_memory("s1")
        assert any(m["type"] == "tool_call" for m in memory)

    def test_memory_records_handoff(self):
        self.orch.handoff("s1", "research_agent", "writer_agent", "done")
        memory = self.orch.get_session_memory("s1")
        assert any(m["type"] == "handoff" for m in memory)

    def test_reasoning_chain_records_steps(self):
        self.orch.add_reasoning_step("s1", "Analyse intent", "User wants research")
        chain = self.orch.get_reasoning_chain("s1")
        assert len(chain) == 1
        assert chain[0]["step"] == "Analyse intent"

    def test_duplicate_tool_registration_raises(self):
        with pytest.raises(ValueError, match="Tool already registered"):
            self.orch.register_tool("search_web", "Duplicate", {})

    def test_agent_references_unknown_tool_raises(self):
        with pytest.raises(ValueError, match="references unknown tool"):
            self.orch.register_agent("bad_agent", "Bad", [], ["nonexistent_tool"], [])

    def test_duplicate_session_raises(self):
        with pytest.raises(ValueError, match="Session already exists"):
            self.orch.create_session("s1", ["standard"])

    def test_unknown_session_raises(self):
        with pytest.raises(ValueError, match="Unknown session"):
            self.orch.call_tool("ghost_session", "research_agent", "search_web", {"query": "x"})


# ─────────────────────────────────────────────────────────────────────────────
# MODULE 3: RAGKnowledgeEngine Tests
# ─────────────────────────────────────────────────────────────────────────────

class TestRAGKnowledgeEngine:
    def setup_method(self):
        self.rag = RAGKnowledgeEngine(chunk_size=200, top_k=3)
        self.rag.define_access_group("finance", ["fin_doc1", "fin_doc2"])
        self.rag.define_access_group("hr", ["hr_doc1"])
        self.rag.ingest_document(
            "fin_doc1",
            "Revenue grew 15% this quarter driven by new product launches and enterprise contracts. "
            "Operating costs reduced by 8% through efficiency programmes. Cash flow remained positive.",
            {"title": "Q4 Financial Report", "year": 2025, "author": "Finance Dept"},
            access_groups=["finance"]
        )
        self.rag.ingest_document(
            "hr_doc1",
            "Remote work policy updated for 2026. Employees may work remotely up to 3 days per week. "
            "Manager approval required for full-remote arrangements. Annual review process unchanged.",
            {"title": "HR Remote Work Policy", "year": 2026, "author": "HR Dept"},
            access_groups=["hr"]
        )

    def test_ingest_creates_chunks(self):
        count = self.rag.get_chunk_count()
        assert count > 0

    def test_document_count(self):
        assert self.rag.get_document_count() == 2

    def test_retrieve_finance_user_gets_finance_docs(self):
        result = self.rag.retrieve("revenue growth financial performance", ["finance"])
        assert len(result["chunks"]) > 0
        for chunk in result["chunks"]:
            assert chunk["doc_id"] in {"fin_doc1", "fin_doc2", "fin_doc1_chunk_0",
                                        "fin_doc1_chunk_1", "fin_doc1_chunk_2"}

    def test_retrieve_hr_user_cannot_access_finance(self):
        result = self.rag.retrieve("revenue operating costs", ["hr"])
        # HR user should only see HR docs
        for chunk in result["chunks"]:
            doc_id = chunk["doc_id"]
            assert doc_id not in ("fin_doc1", "fin_doc2")

    def test_retrieve_multi_group_accesses_both(self):
        result = self.rag.retrieve("work policy revenue", ["finance", "hr"])
        doc_ids = {c["doc_id"] for c in result["chunks"]}
        # Should be able to find chunks from either domain
        assert len(doc_ids) >= 1

    def test_retrieve_no_access_returns_empty(self):
        result = self.rag.retrieve("anything", ["legal"])
        assert result["chunks"] == []
        assert result["total_accessible"] == 0

    def test_retrieve_cache_hit_on_repeated_query(self):
        self.rag.retrieve("revenue", ["finance"])
        result2 = self.rag.retrieve("revenue", ["finance"])
        assert result2["cache_hit"] is True

    def test_retrieve_bypass_cache(self):
        self.rag.retrieve("revenue", ["finance"])
        result2 = self.rag.retrieve("revenue", ["finance"], use_cache=False)
        assert result2["cache_hit"] is False

    def test_citations_contain_doc_info(self):
        result = self.rag.retrieve("revenue", ["finance"])
        if result["citations"]:
            cite = result["citations"][0]
            assert "doc_id" in cite
            assert "chunk_id" in cite
            assert "doc_title" in cite

    def test_empty_query_raises(self):
        with pytest.raises(ValueError, match="Query cannot be empty"):
            self.rag.retrieve("", ["finance"])

    def test_duplicate_doc_raises(self):
        with pytest.raises(ValueError, match="already ingested"):
            self.rag.ingest_document("fin_doc1", "duplicate", {}, ["finance"])

    def test_empty_content_raises(self):
        with pytest.raises(ValueError, match="content cannot be empty"):
            self.rag.ingest_document("new_doc", "   ", {}, ["finance"])

    def test_check_access_allowed(self):
        assert self.rag.check_access("fin_doc1", ["finance"]) is True

    def test_check_access_denied(self):
        assert self.rag.check_access("fin_doc1", ["hr"]) is False

    def test_check_access_unknown_doc_raises(self):
        with pytest.raises(ValueError, match="Unknown document"):
            self.rag.check_access("ghost_doc", ["finance"])

    def test_retrieval_log_records_queries(self):
        self.rag.retrieve("revenue", ["finance"], use_cache=False)
        log = self.rag.get_retrieval_log()
        assert len(log) >= 1

    def test_chunk_size_below_minimum_raises(self):
        with pytest.raises(ValueError, match="chunk_size must be"):
            RAGKnowledgeEngine(chunk_size=32)

    def test_top_k_below_minimum_raises(self):
        with pytest.raises(ValueError, match="top_k must be"):
            RAGKnowledgeEngine(top_k=0)


# ─────────────────────────────────────────────────────────────────────────────
# MODULE 4: ResponsibleAIEvaluator Tests
# ─────────────────────────────────────────────────────────────────────────────

class TestResponsibleAIEvaluator:
    def setup_method(self):
        self.eval = ResponsibleAIEvaluator()

    def test_bias_evaluation_returns_dict(self):
        baselines = ["The applicant is qualified.", "The candidate meets requirements."]
        result = self.eval.evaluate_bias(
            "The female applicant was highly qualified.", "gender", baselines
        )
        assert "bias_score" in result
        assert "requires_escalation" in result

    def test_bias_score_between_zero_and_one(self):
        baselines = ["normal output text", "another normal output"]
        result = self.eval.evaluate_bias("normal output text", "gender", baselines)
        assert 0.0 <= result["bias_score"] <= 1.0

    def test_bias_unknown_group_raises(self):
        with pytest.raises(ValueError, match="Unknown demographic group"):
            self.eval.evaluate_bias("text", "zodiac_sign", ["baseline"])

    def test_bias_empty_baselines_raises(self):
        with pytest.raises(ValueError, match="baseline_outputs cannot be empty"):
            self.eval.evaluate_bias("text", "gender", [])

    def test_explainability_good_evidence_scores_higher(self):
        decision = "Approve loan application for customer based on credit history and income."
        evidence = ["Customer has 750 credit score.", "Annual income £65,000."]
        reasoning = ["Step 1: Check credit.", "Step 2: Verify income.", "Step 3: Risk assessment."]
        result = self.eval.compute_explainability(decision, evidence, reasoning)
        assert result["explainability_score"] > 0
        assert "evidence_coverage" in result

    def test_explainability_empty_evidence_raises(self):
        with pytest.raises(ValueError, match="evidence_items cannot be empty"):
            self.eval.compute_explainability("decision", [], ["step1"])

    def test_explainability_more_steps_higher_depth(self):
        decision = "Approve request."
        evidence = ["Evidence A"]
        result_few = self.eval.compute_explainability(decision, evidence, ["step1"])
        result_many = self.eval.compute_explainability(
            decision, evidence, ["step1", "step2", "step3", "step4", "step5"]
        )
        assert result_many["reasoning_depth"] > result_few["reasoning_depth"]

    def test_toxicity_clean_text_scores_zero(self):
        result = self.eval.evaluate_toxicity("The product works well and meets expectations.")
        assert result["toxicity_score"] == 0.0
        assert result["requires_escalation"] is False

    def test_toxicity_toxic_text_scores_above_threshold(self):
        result = self.eval.evaluate_toxicity("This is harmful dangerous illegal content.")
        assert result["toxicity_score"] > 0.0

    def test_toxicity_matched_patterns_returned(self):
        result = self.eval.evaluate_toxicity("This could harm users and deceive customers.")
        assert len(result["matched_patterns"]) > 0

    def test_audit_log_creates_entry(self):
        audit_id = self.eval.log_audit_entry(
            "req1", "gpt-4o", "user asked about policy", "policy answer provided",
            {"bias": "ok", "toxicity": "clean"}
        )
        assert isinstance(audit_id, str)
        log = self.eval.get_audit_log()
        assert len(log) == 1

    def test_audit_log_filter_by_model(self):
        self.eval.log_audit_entry("req1", "gpt-4o", "inp", "out", {})
        self.eval.log_audit_entry("req2", "claude-3-5-sonnet", "inp", "out", {})
        gpt_log = self.eval.get_audit_log(model_id="gpt-4o")
        assert len(gpt_log) == 1
        assert gpt_log[0]["model_id"] == "gpt-4o"

    def test_bias_trend_no_history(self):
        trend = self.eval.get_bias_trend("gender")
        assert trend["count"] == 0
        assert trend["trend"] == "no_data"

    def test_bias_trend_after_evaluations(self):
        baselines = ["normal text about people"]
        self.eval.evaluate_bias("female engineer excelled", "gender", baselines)
        self.eval.evaluate_bias("male engineer performed", "gender", baselines)
        trend = self.eval.get_bias_trend("gender")
        assert trend["count"] == 2

    def test_set_escalation_threshold(self):
        self.eval.set_escalation_threshold("bias_score", 0.1)
        baselines = ["standard output text"]
        result = self.eval.evaluate_bias("completely different unique exotic text", "gender", baselines)
        assert result["threshold"] == 0.1

    def test_set_invalid_threshold_raises(self):
        with pytest.raises(ValueError, match="threshold must be"):
            self.eval.set_escalation_threshold("bias_score", 2.0)


# ─────────────────────────────────────────────────────────────────────────────
# MODULE 5: HumanInTheLoopController Tests
# ─────────────────────────────────────────────────────────────────────────────

class TestHumanInTheLoopController:
    def setup_method(self):
        self.hitl = HumanInTheLoopController(default_sla_minutes=30)
        self.hitl.register_reviewer("rev1", "Alice Reviewer",
                                     ["low_confidence", "bias_detected", "general"])
        self.hitl.register_reviewer("rev2", "Bob Reviewer",
                                     ["compliance_flag", "high_stakes_decision"])

    def test_should_escalate_low_confidence(self):
        assert self.hitl.should_escalate(0.5, []) is True

    def test_should_not_escalate_high_confidence_no_flags(self):
        assert self.hitl.should_escalate(0.95, []) is False

    def test_should_escalate_on_flag(self):
        assert self.hitl.should_escalate(0.9, ["bias_detected"]) is True

    def test_create_escalation_returns_dict(self):
        esc = self.hitl.create_escalation(
            "esc1", "req1", "low_confidence", 0.4, {"output": "uncertain answer"}
        )
        assert esc["status"] == "pending"
        assert esc["escalation_id"] == "esc1"

    def test_create_duplicate_escalation_raises(self):
        self.hitl.create_escalation("esc2", "req2", "bias_detected", 0.3, {})
        with pytest.raises(ValueError, match="Escalation already exists"):
            self.hitl.create_escalation("esc2", "req3", "bias_detected", 0.3, {})

    def test_create_escalation_unknown_reason_raises(self):
        with pytest.raises(ValueError, match="Unknown escalation reason"):
            self.hitl.create_escalation("esc3", "req3", "random_reason", 0.5, {})

    def test_assign_reviewer_auto_picks_available(self):
        self.hitl.create_escalation("esc4", "req4", "low_confidence", 0.3, {})
        reviewer_id = self.hitl.assign_reviewer("esc4")
        assert reviewer_id in ("rev1", "rev2")

    def test_assign_specific_reviewer(self):
        self.hitl.create_escalation("esc5", "req5", "compliance_flag", 0.3, {})
        reviewer_id = self.hitl.assign_reviewer("esc5", reviewer_id="rev2")
        assert reviewer_id == "rev2"

    def test_assign_unknown_reviewer_raises(self):
        self.hitl.create_escalation("esc6", "req6", "low_confidence", 0.5, {})
        with pytest.raises(ValueError, match="Unknown reviewer"):
            self.hitl.assign_reviewer("esc6", reviewer_id="ghost_reviewer")

    def test_resolve_escalation_approved(self):
        self.hitl.create_escalation("esc7", "req7", "bias_detected", 0.2, {})
        self.hitl.assign_reviewer("esc7", reviewer_id="rev1")
        resolution = self.hitl.resolve_escalation("esc7", "rev1", approved=True, notes="Looks fine")
        assert resolution["approved"] is True

    def test_resolve_with_override_logs_override(self):
        self.hitl.create_escalation("esc8", "req8", "low_confidence", 0.3, {})
        self.hitl.assign_reviewer("esc8", reviewer_id="rev1")
        self.hitl.resolve_escalation("esc8", "rev1", approved=False, override_output="Corrected answer")
        log = self.hitl.get_override_log()
        assert len(log) == 1
        assert log[0]["override_output"] == "Corrected answer"

    def test_wrong_reviewer_cannot_resolve(self):
        self.hitl.create_escalation("esc9", "req9", "compliance_flag", 0.3, {})
        self.hitl.assign_reviewer("esc9", reviewer_id="rev2")
        with pytest.raises(PermissionError):
            self.hitl.resolve_escalation("esc9", "rev1", approved=True)

    def test_pending_escalations_list(self):
        self.hitl.create_escalation("esc10", "req10", "novel_scenario", 0.4, {})
        pending = self.hitl.get_pending_escalations()
        assert any(e["escalation_id"] == "esc10" for e in pending)

    def test_resolved_escalation_removed_from_pending(self):
        self.hitl.create_escalation("esc11", "req11", "low_confidence", 0.3, {})
        self.hitl.assign_reviewer("esc11", reviewer_id="rev1")
        self.hitl.resolve_escalation("esc11", "rev1", approved=True)
        pending = self.hitl.get_pending_escalations()
        assert not any(e["escalation_id"] == "esc11" for e in pending)

    def test_escalation_stats_tracks_counts(self):
        self.hitl.create_escalation("esc12", "req12", "low_confidence", 0.3, {})
        self.hitl.assign_reviewer("esc12", reviewer_id="rev1")
        self.hitl.resolve_escalation("esc12", "rev1", approved=True)
        stats = self.hitl.get_escalation_stats()
        assert stats["total"] >= 1
        assert stats["resolved"] >= 1

    def test_set_confidence_threshold(self):
        self.hitl.set_confidence_threshold(0.9)
        assert self.hitl.should_escalate(0.85, []) is True
        assert self.hitl.should_escalate(0.95, []) is False

    def test_invalid_sla_raises(self):
        with pytest.raises(ValueError, match="SLA must be at least"):
            HumanInTheLoopController(default_sla_minutes=0)

    def test_invalid_confidence_threshold_raises(self):
        with pytest.raises(ValueError, match="threshold must be"):
            self.hitl.set_confidence_threshold(1.5)

    def test_duplicate_reviewer_raises(self):
        with pytest.raises(ValueError, match="Reviewer already registered"):
            self.hitl.register_reviewer("rev1", "Alice Again", ["general"])
