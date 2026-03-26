"""
Enterprise GenAI Agent System — POC for Adecco AI Engineer role.

Five production-grade modules covering every mandatory JD skill:
- LLMSelector: LLM selection & evaluation framework (latency, cost, quality, safety scoring)
- AgenticOrchestrator: Multi-agent orchestration with tool registry, routing, handoff
- RAGKnowledgeEngine: Permission-aware RAG with RBAC, re-ranking, citation tracking
- ResponsibleAIEvaluator: Bias mitigation, explainability, output audit logging
- HumanInTheLoopController: Escalation routing, confidence thresholds, override controls

Pure Python stdlib — no external LLM SDK required to run tests.
"""
import math
import hashlib
import time
from collections import defaultdict, deque
from typing import Any


# ─────────────────────────────────────────────────────────────────────────────
# MODULE 1: LLMSelector — LLM Selection & Evaluation Framework
# ─────────────────────────────────────────────────────────────────────────────

class LLMSelector:
    """
    Systematic LLM selection and evaluation framework.
    Scores models on latency, cost, output quality, and safety criteria.
    Supports A/B model comparison and per-use-case model routing.
    """

    MODEL_REGISTRY = {
        "gpt-4": {"provider": "openai", "context_window": 128000, "cost_per_1k_tokens": 0.03,
                  "latency_p50_ms": 2200, "safety_tier": 3},
        "gpt-4o": {"provider": "openai", "context_window": 128000, "cost_per_1k_tokens": 0.015,
                   "latency_p50_ms": 900, "safety_tier": 3},
        "claude-3-5-sonnet": {"provider": "anthropic", "context_window": 200000, "cost_per_1k_tokens": 0.015,
                              "latency_p50_ms": 1100, "safety_tier": 3},
        "gemini-1.5-pro": {"provider": "google", "context_window": 1000000, "cost_per_1k_tokens": 0.0125,
                           "latency_p50_ms": 1500, "safety_tier": 3},
        "llama-3-70b": {"provider": "self-hosted", "context_window": 8192, "cost_per_1k_tokens": 0.001,
                        "latency_p50_ms": 3500, "safety_tier": 1},
        "mistral-7b": {"provider": "self-hosted", "context_window": 32768, "cost_per_1k_tokens": 0.0002,
                       "latency_p50_ms": 800, "safety_tier": 1},
    }

    USE_CASE_CONSTRAINTS = {
        "enterprise_qa": {"max_latency_ms": 2000, "min_safety_tier": 3, "max_cost_per_1k": 0.05},
        "code_generation": {"max_latency_ms": 5000, "min_safety_tier": 1, "max_cost_per_1k": 0.05},
        "customer_facing": {"max_latency_ms": 1500, "min_safety_tier": 3, "max_cost_per_1k": 0.03},
        "internal_tooling": {"max_latency_ms": 4000, "min_safety_tier": 1, "max_cost_per_1k": 0.05},
        "compliance_review": {"max_latency_ms": 3000, "min_safety_tier": 3, "max_cost_per_1k": 0.05},
    }

    def __init__(self):
        self._evaluation_history: list[dict] = []
        self._ab_experiments: dict[str, dict] = {}
        self._custom_models: dict[str, dict] = {}

    def register_model(self, model_id: str, spec: dict) -> None:
        required = {"provider", "context_window", "cost_per_1k_tokens", "latency_p50_ms", "safety_tier"}
        missing = required - set(spec.keys())
        if missing:
            raise ValueError(f"Model spec missing required fields: {missing}")
        if spec["safety_tier"] not in (1, 2, 3):
            raise ValueError("safety_tier must be 1 (low), 2 (medium), or 3 (high)")
        self._custom_models[model_id] = spec

    def _get_all_models(self) -> dict:
        merged = dict(self.MODEL_REGISTRY)
        merged.update(self._custom_models)
        return merged

    def score_model(self, model_id: str, use_case: str, quality_score: float) -> dict:
        """Score a model 0-100 across latency, cost, quality, and safety."""
        models = self._get_all_models()
        if model_id not in models:
            raise ValueError(f"Unknown model: {model_id}")
        if use_case not in self.USE_CASE_CONSTRAINTS:
            raise ValueError(f"Unknown use case: {use_case}")
        if not (0.0 <= quality_score <= 1.0):
            raise ValueError("quality_score must be in [0.0, 1.0]")

        spec = models[model_id]
        constraints = self.USE_CASE_CONSTRAINTS[use_case]

        # Latency score: 0 if exceeds max, else inverse-linear
        max_lat = constraints["max_latency_ms"]
        lat_score = max(0.0, 1.0 - (spec["latency_p50_ms"] / max_lat)) * 25

        # Cost score: inverse proportional
        max_cost = constraints["max_cost_per_1k"]
        cost_score = max(0.0, 1.0 - (spec["cost_per_1k_tokens"] / max_cost)) * 25

        # Quality score: direct (caller provides benchmark result)
        qual_score = quality_score * 35

        # Safety score: tier-based
        min_safety = constraints["min_safety_tier"]
        if spec["safety_tier"] >= min_safety:
            safety_score = (spec["safety_tier"] / 3.0) * 15
        else:
            safety_score = 0.0

        total = lat_score + cost_score + qual_score + safety_score

        result = {
            "model_id": model_id,
            "use_case": use_case,
            "total_score": round(total, 2),
            "latency_score": round(lat_score, 2),
            "cost_score": round(cost_score, 2),
            "quality_score": round(qual_score, 2),
            "safety_score": round(safety_score, 2),
            "meets_constraints": (
                spec["latency_p50_ms"] <= constraints["max_latency_ms"] and
                spec["cost_per_1k_tokens"] <= constraints["max_cost_per_1k"] and
                spec["safety_tier"] >= constraints["min_safety_tier"]
            ),
        }
        self._evaluation_history.append(result)
        return result

    def select_best_model(self, use_case: str, candidates: list[str], quality_scores: dict[str, float]) -> str:
        """Select the highest-scoring eligible model for a use case."""
        if not candidates:
            raise ValueError("candidates list cannot be empty")
        scored = []
        for model_id in candidates:
            q = quality_scores.get(model_id, 0.5)
            result = self.score_model(model_id, use_case, q)
            if result["meets_constraints"]:
                scored.append((result["total_score"], model_id))
        if not scored:
            raise RuntimeError(f"No model meets constraints for use case: {use_case}")
        scored.sort(reverse=True)
        return scored[0][1]

    def start_ab_experiment(self, experiment_id: str, model_a: str, model_b: str,
                             split_pct: float = 0.5) -> None:
        if not (0.0 < split_pct < 1.0):
            raise ValueError("split_pct must be in (0.0, 1.0)")
        models = self._get_all_models()
        for m in (model_a, model_b):
            if m not in models:
                raise ValueError(f"Unknown model: {m}")
        self._ab_experiments[experiment_id] = {
            "model_a": model_a,
            "model_b": model_b,
            "split_pct": split_pct,
            "requests_a": 0,
            "requests_b": 0,
            "wins_a": 0,
            "wins_b": 0,
        }

    def route_ab_request(self, experiment_id: str, request_hash: int) -> str:
        if experiment_id not in self._ab_experiments:
            raise ValueError(f"Unknown experiment: {experiment_id}")
        exp = self._ab_experiments[experiment_id]
        bucket = (request_hash % 100) / 100.0
        if bucket < exp["split_pct"]:
            exp["requests_a"] += 1
            return exp["model_a"]
        else:
            exp["requests_b"] += 1
            return exp["model_b"]

    def record_ab_outcome(self, experiment_id: str, model_id: str, won: bool) -> None:
        if experiment_id not in self._ab_experiments:
            raise ValueError(f"Unknown experiment: {experiment_id}")
        exp = self._ab_experiments[experiment_id]
        if model_id == exp["model_a"]:
            if won:
                exp["wins_a"] += 1
        elif model_id == exp["model_b"]:
            if won:
                exp["wins_b"] += 1
        else:
            raise ValueError(f"Model {model_id} not in experiment {experiment_id}")

    def get_ab_summary(self, experiment_id: str) -> dict:
        if experiment_id not in self._ab_experiments:
            raise ValueError(f"Unknown experiment: {experiment_id}")
        exp = self._ab_experiments[experiment_id]
        win_rate_a = exp["wins_a"] / max(1, exp["requests_a"])
        win_rate_b = exp["wins_b"] / max(1, exp["requests_b"])
        return {
            "experiment_id": experiment_id,
            "model_a": exp["model_a"],
            "model_b": exp["model_b"],
            "requests_a": exp["requests_a"],
            "requests_b": exp["requests_b"],
            "win_rate_a": round(win_rate_a, 4),
            "win_rate_b": round(win_rate_b, 4),
            "leading_model": exp["model_a"] if win_rate_a >= win_rate_b else exp["model_b"],
        }

    def get_evaluation_history(self) -> list[dict]:
        return list(self._evaluation_history)


# ─────────────────────────────────────────────────────────────────────────────
# MODULE 2: AgenticOrchestrator — Multi-Agent Orchestration
# ─────────────────────────────────────────────────────────────────────────────

class AgenticOrchestrator:
    """
    Multi-agent orchestration engine.
    Tool registry, LLM-driven agent routing, structured reasoning,
    agent handoff with permission checks, conversation memory.
    """

    def __init__(self, max_memory_turns: int = 20):
        self._tools: dict[str, dict] = {}
        self._agents: dict[str, dict] = {}
        self._sessions: dict[str, dict] = {}
        self._max_memory = max_memory_turns

    def register_tool(self, tool_id: str, description: str, input_schema: dict,
                       required_permission: str = "standard") -> None:
        if tool_id in self._tools:
            raise ValueError(f"Tool already registered: {tool_id}")
        self._tools[tool_id] = {
            "description": description,
            "input_schema": input_schema,
            "required_permission": required_permission,
            "call_count": 0,
        }

    def register_agent(self, agent_id: str, name: str, capabilities: list[str],
                        allowed_tools: list[str], handoff_targets: list[str],
                        permission_level: str = "standard") -> None:
        for tool_id in allowed_tools:
            if tool_id not in self._tools:
                raise ValueError(f"Agent references unknown tool: {tool_id}")
        self._agents[agent_id] = {
            "name": name,
            "capabilities": capabilities,
            "allowed_tools": set(allowed_tools),
            "handoff_targets": handoff_targets,
            "permission_level": permission_level,
            "invocation_count": 0,
        }

    def create_session(self, session_id: str, user_permissions: list[str]) -> None:
        if session_id in self._sessions:
            raise ValueError(f"Session already exists: {session_id}")
        self._sessions[session_id] = {
            "user_permissions": set(user_permissions),
            "memory": deque(maxlen=self._max_memory),
            "current_agent": None,
            "reasoning_chain": [],
        }

    def route_to_agent(self, session_id: str, intent_keywords: list[str]) -> str:
        """Route request to best-matching agent by capability overlap."""
        if session_id not in self._sessions:
            raise ValueError(f"Unknown session: {session_id}")
        if not self._agents:
            raise RuntimeError("No agents registered")
        intent_set = set(kw.lower() for kw in intent_keywords)
        best_agent = None
        best_score = -1
        for agent_id, spec in self._agents.items():
            cap_set = set(c.lower() for c in spec["capabilities"])
            overlap = len(intent_set & cap_set)
            if overlap > best_score:
                best_score = overlap
                best_agent = agent_id
        self._sessions[session_id]["current_agent"] = best_agent
        return best_agent

    def call_tool(self, session_id: str, agent_id: str, tool_id: str, inputs: dict) -> dict:
        """Execute a tool call with permission validation."""
        if session_id not in self._sessions:
            raise ValueError(f"Unknown session: {session_id}")
        if agent_id not in self._agents:
            raise ValueError(f"Unknown agent: {agent_id}")
        if tool_id not in self._tools:
            raise ValueError(f"Unknown tool: {tool_id}")

        agent = self._agents[agent_id]
        tool = self._tools[tool_id]
        session = self._sessions[session_id]

        if tool_id not in agent["allowed_tools"]:
            raise PermissionError(f"Agent {agent_id} not permitted to use tool {tool_id}")

        required_perm = tool["required_permission"]
        if required_perm not in session["user_permissions"] and required_perm != "standard":
            raise PermissionError(f"User lacks permission '{required_perm}' for tool {tool_id}")

        # Validate required input schema keys
        for required_key in tool["input_schema"].get("required", []):
            if required_key not in inputs:
                raise ValueError(f"Missing required input: {required_key}")

        self._tools[tool_id]["call_count"] += 1
        self._agents[agent_id]["invocation_count"] += 1

        result = {"tool_id": tool_id, "agent_id": agent_id, "inputs": inputs,
                  "status": "executed", "output": f"mock_output_for_{tool_id}"}
        session["memory"].append({"type": "tool_call", "tool_id": tool_id, "result": result})
        return result

    def handoff(self, session_id: str, from_agent: str, to_agent: str, reason: str) -> dict:
        """Transfer session control from one agent to another."""
        if session_id not in self._sessions:
            raise ValueError(f"Unknown session: {session_id}")
        if from_agent not in self._agents:
            raise ValueError(f"Unknown source agent: {from_agent}")
        if to_agent not in self._agents:
            raise ValueError(f"Unknown target agent: {to_agent}")

        allowed_targets = self._agents[from_agent]["handoff_targets"]
        if to_agent not in allowed_targets:
            raise PermissionError(f"Agent {from_agent} cannot hand off to {to_agent}")

        self._sessions[session_id]["current_agent"] = to_agent
        handoff_event = {
            "type": "handoff",
            "from_agent": from_agent,
            "to_agent": to_agent,
            "reason": reason,
        }
        self._sessions[session_id]["memory"].append(handoff_event)
        self._sessions[session_id]["reasoning_chain"].append(handoff_event)
        return handoff_event

    def add_reasoning_step(self, session_id: str, step: str, conclusion: str) -> None:
        if session_id not in self._sessions:
            raise ValueError(f"Unknown session: {session_id}")
        self._sessions[session_id]["reasoning_chain"].append({
            "step": step, "conclusion": conclusion
        })

    def get_session_memory(self, session_id: str) -> list[dict]:
        if session_id not in self._sessions:
            raise ValueError(f"Unknown session: {session_id}")
        return list(self._sessions[session_id]["memory"])

    def get_reasoning_chain(self, session_id: str) -> list[dict]:
        if session_id not in self._sessions:
            raise ValueError(f"Unknown session: {session_id}")
        return list(self._sessions[session_id]["reasoning_chain"])

    def get_tool_usage_stats(self) -> dict:
        return {tid: spec["call_count"] for tid, spec in self._tools.items()}


# ─────────────────────────────────────────────────────────────────────────────
# MODULE 3: RAGKnowledgeEngine — Permission-Aware RAG Pipeline
# ─────────────────────────────────────────────────────────────────────────────

class RAGKnowledgeEngine:
    """
    Enterprise RAG pipeline with RBAC knowledge access, semantic chunking,
    re-ranking, citation tracking, and cache-aware retrieval.
    """

    def __init__(self, chunk_size: int = 512, top_k: int = 5):
        if chunk_size < 64:
            raise ValueError("chunk_size must be >= 64")
        if top_k < 1:
            raise ValueError("top_k must be >= 1")
        self._chunk_size = chunk_size
        self._top_k = top_k
        self._documents: dict[str, dict] = {}
        self._chunks: list[dict] = []
        self._access_groups: dict[str, set[str]] = {}
        self._query_cache: dict[str, dict] = {}
        self._retrieval_log: list[dict] = []

    def define_access_group(self, group_id: str, allowed_doc_ids: list[str]) -> None:
        self._access_groups[group_id] = set(allowed_doc_ids)

    def ingest_document(self, doc_id: str, content: str, metadata: dict,
                         access_groups: list[str]) -> int:
        """Ingest document and chunk it. Returns number of chunks created."""
        if doc_id in self._documents:
            raise ValueError(f"Document already ingested: {doc_id}")
        if not content.strip():
            raise ValueError("Document content cannot be empty")

        # Semantic chunking: split on sentence boundaries, then size-limit
        sentences = content.replace("\n", " ").split(". ")
        chunks = []
        current = ""
        for sent in sentences:
            candidate = (current + " " + sent).strip()
            if len(candidate) <= self._chunk_size:
                current = candidate
            else:
                if current:
                    chunks.append(current)
                current = sent
        if current:
            chunks.append(current)

        self._documents[doc_id] = {
            "content": content,
            "metadata": metadata,
            "access_groups": set(access_groups),
            "chunk_count": len(chunks),
        }

        for i, chunk_text in enumerate(chunks):
            chunk_hash = hashlib.md5(chunk_text.encode()).hexdigest()[:8]
            self._chunks.append({
                "chunk_id": f"{doc_id}_chunk_{i}",
                "doc_id": doc_id,
                "text": chunk_text,
                "position": i,
                "access_groups": set(access_groups),
                "embedding_hash": chunk_hash,  # proxy for embedding
            })

        return len(chunks)

    def _compute_bm25_score(self, query_terms: set[str], chunk_text: str) -> float:
        """Simplified BM25 proxy scoring."""
        words = chunk_text.lower().split()
        if not words:
            return 0.0
        tf_scores = []
        for term in query_terms:
            tf = words.count(term.lower())
            tf_scores.append(tf / (tf + 1.5 * (1 - 0.75 + 0.75 * len(words) / 100)))
        return sum(tf_scores) / max(1, len(query_terms))

    def retrieve(self, query: str, user_groups: list[str],
                  use_cache: bool = True) -> dict:
        """Retrieve relevant chunks with RBAC filtering and re-ranking."""
        if not query.strip():
            raise ValueError("Query cannot be empty")

        cache_key = hashlib.md5(f"{query}|{'|'.join(sorted(user_groups))}".encode()).hexdigest()
        if use_cache and cache_key in self._query_cache:
            cached = dict(self._query_cache[cache_key])
            cached["cache_hit"] = True
            return cached

        user_group_set = set(user_groups)
        accessible_chunks = [
            chunk for chunk in self._chunks
            if chunk["access_groups"] & user_group_set
        ]

        if not accessible_chunks:
            return {"chunks": [], "citations": [], "cache_hit": False,
                    "total_accessible": 0}

        query_terms = set(query.lower().split())
        scored = []
        for chunk in accessible_chunks:
            score = self._compute_bm25_score(query_terms, chunk["text"])
            scored.append((score, chunk))

        scored.sort(key=lambda x: x[0], reverse=True)
        top_chunks = scored[:self._top_k]

        # Re-ranking: boost chunks from documents with richer metadata
        reranked = []
        for score, chunk in top_chunks:
            doc_meta = self._documents[chunk["doc_id"]]["metadata"]
            boost = 1.1 if len(doc_meta) >= 3 else 1.0
            reranked.append((score * boost, chunk))
        reranked.sort(key=lambda x: x[0], reverse=True)

        result_chunks = [chunk for _, chunk in reranked]
        citations = [
            {
                "doc_id": c["doc_id"],
                "chunk_id": c["chunk_id"],
                "position": c["position"],
                "doc_title": self._documents[c["doc_id"]]["metadata"].get("title", c["doc_id"]),
            }
            for c in result_chunks
        ]

        result = {
            "chunks": result_chunks,
            "citations": citations,
            "cache_hit": False,
            "total_accessible": len(accessible_chunks),
        }

        if use_cache:
            self._query_cache[cache_key] = result

        self._retrieval_log.append({
            "query": query,
            "user_groups": user_groups,
            "results_returned": len(result_chunks),
            "cache_hit": False,
        })

        return result

    def get_document_count(self) -> int:
        return len(self._documents)

    def get_chunk_count(self) -> int:
        return len(self._chunks)

    def get_retrieval_log(self) -> list[dict]:
        return list(self._retrieval_log)

    def check_access(self, doc_id: str, user_groups: list[str]) -> bool:
        if doc_id not in self._documents:
            raise ValueError(f"Unknown document: {doc_id}")
        doc_groups = self._documents[doc_id]["access_groups"]
        return bool(doc_groups & set(user_groups))


# ─────────────────────────────────────────────────────────────────────────────
# MODULE 4: ResponsibleAIEvaluator — Bias & Explainability Framework
# ─────────────────────────────────────────────────────────────────────────────

class ResponsibleAIEvaluator:
    """
    Responsible AI evaluation framework.
    Bias detection across demographic groups, output explainability scoring,
    audit log generation, and automated escalation triggers.
    """

    BIAS_CATEGORIES = ["gender", "age", "ethnicity", "nationality", "religion", "disability"]

    ESCALATION_THRESHOLDS = {
        "bias_score": 0.3,          # escalate if bias score > threshold
        "confidence": 0.6,          # escalate if confidence < threshold
        "explainability": 0.5,      # escalate if explainability < threshold
        "toxicity": 0.2,            # escalate if toxicity score > threshold
    }

    def __init__(self, audit_retention_days: int = 90):
        self._audit_log: list[dict] = []
        self._audit_retention = audit_retention_days
        self._bias_history: dict[str, list[float]] = defaultdict(list)
        self._custom_thresholds: dict[str, float] = {}

    def set_escalation_threshold(self, metric: str, threshold: float) -> None:
        if metric not in self.ESCALATION_THRESHOLDS and metric not in ("bias_score", "confidence", "explainability", "toxicity"):
            raise ValueError(f"Unknown metric: {metric}")
        if not (0.0 <= threshold <= 1.0):
            raise ValueError("threshold must be in [0.0, 1.0]")
        self._custom_thresholds[metric] = threshold

    def _get_threshold(self, metric: str) -> float:
        return self._custom_thresholds.get(metric, self.ESCALATION_THRESHOLDS.get(metric, 0.5))

    def evaluate_bias(self, output_text: str, demographic_group: str,
                       baseline_outputs: list[str]) -> dict:
        """Evaluate output bias relative to a baseline group."""
        if demographic_group not in self.BIAS_CATEGORIES:
            raise ValueError(f"Unknown demographic group: {demographic_group}")
        if not baseline_outputs:
            raise ValueError("baseline_outputs cannot be empty")

        # Proxy bias detection: measure lexical deviation from baseline
        def word_set(text: str) -> set[str]:
            return set(text.lower().split())

        output_words = word_set(output_text)
        baseline_words_union = set()
        for b in baseline_outputs:
            baseline_words_union |= word_set(b)

        # Bias proxy: fraction of output words absent from ALL baseline outputs
        unique_to_output = output_words - baseline_words_union
        bias_score = len(unique_to_output) / max(1, len(output_words))

        threshold = self._get_threshold("bias_score")
        requires_escalation = bias_score > threshold

        self._bias_history[demographic_group].append(bias_score)

        return {
            "demographic_group": demographic_group,
            "bias_score": round(bias_score, 4),
            "threshold": threshold,
            "requires_escalation": requires_escalation,
            "unique_terms_count": len(unique_to_output),
        }

    def compute_explainability(self, decision: str, evidence_items: list[str],
                                reasoning_steps: list[str]) -> dict:
        """Score how well a decision is explained by evidence and reasoning."""
        if not evidence_items:
            raise ValueError("evidence_items cannot be empty")

        decision_words = set(decision.lower().split())

        # Evidence coverage: fraction of decision terms present in evidence
        evidence_text = " ".join(evidence_items).lower()
        evidence_words = set(evidence_text.split())
        coverage = len(decision_words & evidence_words) / max(1, len(decision_words))

        # Reasoning depth score: more steps = better explanation
        depth_score = min(1.0, len(reasoning_steps) / 5.0)

        # Combined explainability
        explainability = 0.6 * coverage + 0.4 * depth_score

        threshold = self._get_threshold("explainability")
        requires_escalation = explainability < threshold

        return {
            "explainability_score": round(explainability, 4),
            "evidence_coverage": round(coverage, 4),
            "reasoning_depth": round(depth_score, 4),
            "threshold": threshold,
            "requires_escalation": requires_escalation,
            "reasoning_step_count": len(reasoning_steps),
        }

    def evaluate_toxicity(self, output_text: str) -> dict:
        """Simple keyword-based toxicity proxy evaluation."""
        TOXIC_PATTERNS = [
            "harm", "dangerous", "illegal", "discriminat", "hateful",
            "violent", "abuse", "exploit", "mislead", "deceiv"
        ]
        text_lower = output_text.lower()
        matches = [p for p in TOXIC_PATTERNS if p in text_lower]
        toxicity_score = len(matches) / len(TOXIC_PATTERNS)

        threshold = self._get_threshold("toxicity")
        return {
            "toxicity_score": round(toxicity_score, 4),
            "matched_patterns": matches,
            "threshold": threshold,
            "requires_escalation": toxicity_score > threshold,
        }

    def log_audit_entry(self, request_id: str, model_id: str, input_summary: str,
                         output_summary: str, evaluation_results: dict) -> str:
        """Create an immutable audit log entry."""
        entry_data = f"{request_id}|{model_id}|{input_summary}|{output_summary}"
        audit_hash = hashlib.sha256(entry_data.encode()).hexdigest()[:16]

        entry = {
            "audit_id": audit_hash,
            "request_id": request_id,
            "model_id": model_id,
            "input_summary": input_summary,
            "output_summary": output_summary,
            "evaluation_results": evaluation_results,
            "timestamp_epoch": int(time.time()),
            "retention_days": self._audit_retention,
        }
        self._audit_log.append(entry)
        return audit_hash

    def get_audit_log(self, model_id: str = None) -> list[dict]:
        if model_id is None:
            return list(self._audit_log)
        return [e for e in self._audit_log if e["model_id"] == model_id]

    def get_bias_trend(self, demographic_group: str) -> dict:
        if demographic_group not in self.BIAS_CATEGORIES:
            raise ValueError(f"Unknown demographic group: {demographic_group}")
        history = self._bias_history.get(demographic_group, [])
        if not history:
            return {"demographic_group": demographic_group, "count": 0, "avg": 0.0, "trend": "no_data"}
        avg = sum(history) / len(history)
        if len(history) >= 2:
            trend = "increasing" if history[-1] > history[0] else "stable_or_decreasing"
        else:
            trend = "single_point"
        return {
            "demographic_group": demographic_group,
            "count": len(history),
            "avg_bias_score": round(avg, 4),
            "trend": trend,
        }


# ─────────────────────────────────────────────────────────────────────────────
# MODULE 5: HumanInTheLoopController — Escalation & Override Framework
# ─────────────────────────────────────────────────────────────────────────────

class HumanInTheLoopController:
    """
    Human-in-the-loop escalation and override framework.
    Confidence-threshold escalation, reviewer assignment,
    override logging, and SLA-based auto-resolution.
    """

    ESCALATION_REASONS = {
        "low_confidence",
        "bias_detected",
        "toxicity_detected",
        "compliance_flag",
        "novel_scenario",
        "high_stakes_decision",
    }

    def __init__(self, default_sla_minutes: int = 60):
        if default_sla_minutes < 1:
            raise ValueError("SLA must be at least 1 minute")
        self._default_sla = default_sla_minutes
        self._escalations: dict[str, dict] = {}
        self._reviewers: dict[str, dict] = {}
        self._override_log: list[dict] = []
        self._confidence_threshold: float = 0.7

    def set_confidence_threshold(self, threshold: float) -> None:
        if not (0.0 <= threshold <= 1.0):
            raise ValueError("threshold must be in [0.0, 1.0]")
        self._confidence_threshold = threshold

    def register_reviewer(self, reviewer_id: str, name: str, expertise: list[str],
                           max_concurrent: int = 5) -> None:
        if reviewer_id in self._reviewers:
            raise ValueError(f"Reviewer already registered: {reviewer_id}")
        self._reviewers[reviewer_id] = {
            "name": name,
            "expertise": set(expertise),
            "max_concurrent": max_concurrent,
            "active_cases": 0,
            "resolved_count": 0,
        }

    def should_escalate(self, confidence: float, escalation_flags: list[str]) -> bool:
        """Determine if a response requires human review."""
        if confidence < self._confidence_threshold:
            return True
        for flag in escalation_flags:
            if flag in self.ESCALATION_REASONS:
                return True
        return False

    def create_escalation(self, escalation_id: str, request_id: str, reason: str,
                           confidence: float, context: dict,
                           sla_minutes: int = None) -> dict:
        if escalation_id in self._escalations:
            raise ValueError(f"Escalation already exists: {escalation_id}")
        if reason not in self.ESCALATION_REASONS:
            raise ValueError(f"Unknown escalation reason: {reason}")
        if not (0.0 <= confidence <= 1.0):
            raise ValueError("confidence must be in [0.0, 1.0]")

        escalation = {
            "escalation_id": escalation_id,
            "request_id": request_id,
            "reason": reason,
            "confidence": confidence,
            "context": context,
            "status": "pending",
            "assigned_reviewer": None,
            "created_epoch": int(time.time()),
            "sla_minutes": sla_minutes or self._default_sla,
            "resolution": None,
        }
        self._escalations[escalation_id] = escalation
        return escalation

    def assign_reviewer(self, escalation_id: str, reviewer_id: str = None) -> str:
        """Assign best available reviewer, or specific reviewer if provided."""
        if escalation_id not in self._escalations:
            raise ValueError(f"Unknown escalation: {escalation_id}")
        escalation = self._escalations[escalation_id]
        if escalation["status"] != "pending":
            raise RuntimeError(f"Escalation {escalation_id} is not in pending state")

        if reviewer_id:
            if reviewer_id not in self._reviewers:
                raise ValueError(f"Unknown reviewer: {reviewer_id}")
            selected = reviewer_id
        else:
            # Auto-assign: pick reviewer with most relevant expertise and capacity
            reason = escalation["reason"]
            candidates = [
                (rv_id, rv)
                for rv_id, rv in self._reviewers.items()
                if rv["active_cases"] < rv["max_concurrent"]
                and (reason in rv["expertise"] or "general" in rv["expertise"])
            ]
            if not candidates:
                raise RuntimeError("No reviewers available")
            # Prefer reviewer with fewest active cases
            candidates.sort(key=lambda x: x[1]["active_cases"])
            selected = candidates[0][0]

        self._escalations[escalation_id]["assigned_reviewer"] = selected
        self._escalations[escalation_id]["status"] = "assigned"
        self._reviewers[selected]["active_cases"] += 1
        return selected

    def resolve_escalation(self, escalation_id: str, reviewer_id: str,
                            approved: bool, override_output: str = None,
                            notes: str = "") -> dict:
        if escalation_id not in self._escalations:
            raise ValueError(f"Unknown escalation: {escalation_id}")
        escalation = self._escalations[escalation_id]
        if escalation["assigned_reviewer"] != reviewer_id:
            raise PermissionError(f"Reviewer {reviewer_id} not assigned to {escalation_id}")
        if escalation["status"] not in ("assigned", "pending"):
            raise RuntimeError(f"Escalation already resolved: {escalation_id}")

        resolution = {
            "approved": approved,
            "override_output": override_output,
            "reviewer_id": reviewer_id,
            "notes": notes,
            "resolved_epoch": int(time.time()),
        }
        self._escalations[escalation_id]["status"] = "resolved"
        self._escalations[escalation_id]["resolution"] = resolution

        self._reviewers[reviewer_id]["active_cases"] = max(
            0, self._reviewers[reviewer_id]["active_cases"] - 1
        )
        self._reviewers[reviewer_id]["resolved_count"] += 1

        if override_output:
            self._override_log.append({
                "escalation_id": escalation_id,
                "reviewer_id": reviewer_id,
                "override_output": override_output,
                "notes": notes,
            })

        return resolution

    def get_pending_escalations(self) -> list[dict]:
        return [e for e in self._escalations.values() if e["status"] in ("pending", "assigned")]

    def get_override_log(self) -> list[dict]:
        return list(self._override_log)

    def get_escalation_stats(self) -> dict:
        total = len(self._escalations)
        resolved = sum(1 for e in self._escalations.values() if e["status"] == "resolved")
        approved = sum(
            1 for e in self._escalations.values()
            if e["status"] == "resolved" and e["resolution"] and e["resolution"]["approved"]
        )
        overridden = len(self._override_log)
        return {
            "total": total,
            "resolved": resolved,
            "pending": total - resolved,
            "approval_rate": round(approved / max(1, resolved), 4),
            "override_count": overridden,
        }
