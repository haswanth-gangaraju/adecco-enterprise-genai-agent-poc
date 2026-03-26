# adecco-enterprise-genai-agent-poc

Production-grade Enterprise GenAI Agent system — built as a POC for the Adecco AI Engineer role.

## What This Demonstrates

Five fully-tested modules covering every mandatory JD skill:

| Module | Technique | JD Skill |
|---|---|---|
| `LLMSelector` | LLM scoring, A/B experiments, model selection by use case | LLM selection & evaluation |
| `AgenticOrchestrator` | Tool registry, routing, handoff, structured reasoning, memory | Agentic AI Agents & orchestration |
| `RAGKnowledgeEngine` | RBAC retrieval, chunking, re-ranking, citation tracking, cache | RAG with permission-aware knowledge access |
| `ResponsibleAIEvaluator` | Bias detection, explainability scoring, toxicity evaluation, audit logs | Responsible AI, bias mitigation, auditability |
| `HumanInTheLoopController` | Escalation routing, reviewer assignment, override logging, SLA | Human-in-the-loop controls |

## Structure

```
src/
  enterprise_genai_agent.py   ← All 5 modules
tests/
  test_enterprise_genai_agent.py  ← 86 tests (pytest)
  conftest.py
requirements.txt
```

## Run Tests

```bash
pip install pytest
pytest tests/ -v
```

All 86 tests pass. Pure Python stdlib — no LLM SDK required to run tests.

## Key Techniques

- **LLM Selection**: Systematic model scoring (latency, cost, quality, safety) across 6 built-in models + custom registration. Use-case constraint enforcement. A/B experiment routing with outcome tracking.
- **Agentic Orchestration**: Tool registry with input schema validation and permission tiers. Intent-based agent routing. Multi-agent handoff with target permission checks. Conversation memory (deque with configurable window). Structured reasoning chains.
- **Permission-Aware RAG**: RBAC document access (access groups). BM25-proxy scoring + metadata re-ranking. Query caching by user+query hash. Citation audit trails per retrieval. Semantic chunking by sentence boundaries.
- **Responsible AI**: Lexical bias detection across 6 demographic categories. Explainability scoring via evidence coverage + reasoning depth. Keyword-based toxicity evaluation. SHA-256 audit log entries with retention policy. Bias trend tracking per demographic group.
- **Human-in-the-Loop**: Confidence-threshold and flag-based escalation decisions. Expertise-aware reviewer auto-assignment. SLA-tracked escalation lifecycle (pending → assigned → resolved). Override logging. Reviewer capacity management.
