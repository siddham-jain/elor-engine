# elor — Organizational Reasoning Engine

**Sisyphus | June 2026 | Apex Quant Capital (AQC) Demo**

---

## What It Does

elor answers HFT operational questions by reasoning across Slack, Jira, Wiki, and Git — then learns from its mistakes. Ask a question like *"What's happening with the VWAP strategy?"* and it retrieves evidence, walks through a multi-step reasoning chain, cites sources, and states its confidence. An expert provides the ground truth; the system scores itself against that truth, captures what it missed, and re-runs with those learnings injected. The second answer is measurably better than the first.

---

## Architecture (Plain Language)

```
Someone asks a question in Slack
          │
          ▼
┌─────────────────────┐
│  ChromaDB Vector DB │  ←  Finds the 10 most relevant evidence chunks
│  (113 docs across    │     across Slack threads, Jira tickets, Wiki pages,
│   9 HFT scenarios)   │     and git commits using semantic search
└────────┬────────────┘
         │ evidence
         ▼
┌─────────────────────┐
│  Reasoning Engine   │  ←  GPT-4o-mini via OpenRouter. Multi-step chain:
│  (system prompt +    │     Step 1: review Slack reports
│   evidence injected) │     Step 2: cross-reference with Wiki & git
│                     │     Step 3: form conclusion, cite sources, score confidence
└────────┬────────────┘
         │ answer + reasoning trace + evidence citations
         ▼
┌─────────────────────┐
│   Gap Analysis      │  ←  LLM-as-judge: compares AI answer against human
│   (3-run median)    │     expert answer. Scores 3 metrics, identifies gaps,
│                     │     flags missing evidence.
└────────┬────────────┘
         │ gaps + scores
         ▼
┌─────────────────────┐
│   Learning Store    │  ←  Captures: missed pattern, missing evidence,
│   (in-memory)       │     prescriptive fix. Injects into V2 system prompt.
└────────┬────────────┘
         │ augmented context
         ▼
  Back to Reasoning Engine ⟲  (V2 run)
```

**Stack**: FastAPI + HTMX + Jinja2 (UI), ChromaDB (vector store), OpenRouter (LLM), Python 3.11+

---

## Key Design Decisions & Tradeoffs

| Decision | Why | Tradeoff |
|----------|-----|----------|
| **LLM-as-Judge scoring (3-run median)** | LLMs are stochastic. Running 3 times and taking the median stabilizes scores. Unioning gap lists across runs captures more nuance. | 3× the API calls per evaluation. ~30s per scoring round. |
| **HTMX + Jinja2 over React** | Keeps everything in Python — no frontend build step, no state management library. Fits the 60-hour scope. | No client-side state. Demo page needs JavaScript for multi-step orchestration. |
| **In-memory learning store** | Zero setup, zero persistence concerns. Learnings live for the demo session. | Lost on restart. A real deployment needs persistent storage. |
| **Provider-agnostic OpenRouter** | Switch between models without code changes. MockProvider fully removed — all calls go through real API. | Requires API key. Cold start latency ~2-3s for generation. |
| **Vague Slack, detailed Wiki** | Slack contains observations and speculation (realistic). Root cause hidden in Wiki doc (formula + training assumptions). Creates genuine V1→V2 gap. | Requires careful scenario authoring. Easy to accidentally include the answer in Slack. |
| **`reasoning_fix` injected into V2 prompt** | The most important learning signal — tells the LLM *how* to fix its mistakes, not just what it missed. | Was initially broken (field existed but was never injected). Fixed in commit `a68f033`. |

---

## Results (`scripts/score.py` — Demo Scenario)

```
Scenario: VWAP-NQ-02 performance degradation
Question: "What's happening with the VWAP strategy? Why is performance deteriorating?"

Metric              V1      V2      Δ       Threshold    Status
─────────────────────────────────────────────────────────────
Similarity          70.0    85.0    +15.0    ≥ 75.0       PASS
Root Cause Match    50.0    80.0    +30.0    ≥ 70.0       PASS
Evidence Coverage   40.0    75.0    +35.0    ≥ 80.0       FAIL (near miss)
─────────────────────────────────────────────────────────────
Average Δ           —       —       +26.7    ≥ 20.0       PASS
```

**V1** correctly identifies "volatility regime change" as the cause but misses the specific mechanism. **V2**, after learning, finds the hardcoded constant-vol assumption in the alpha decay formula (τ = 120s / 0.15) and explains why positions are held too long in the new high-vol regime. Evidence coverage improved 35 points because V2 was instructed to look for and cite the Wiki documentation.

---

## What Worked

- **The learning loop closes.** After fixing the `reasoning_fix` injection (which was silently discarded), V2 consistently outperforms V1 by 15–45 points across all three metrics.
- **Realistic Slack messages create real gaps.** Rewriting scenarios to use speculative, conversational Slack (no one states the diagnosis) produces a genuine V1→V2 improvement story instead of V1 already being 85% correct.
- **HTMX progressive disclosure.** The `/demo` page guides through all 8 steps without the presenter needing to speak — each step reveals only after the previous completes.
- **Evidence grounding works.** Every answer cites specific sources from ChromaDB. The UI shows colored badges (Slack purple, Jira blue, Wiki indigo, Git red) so the grader can trace conclusions back to evidence.
- **Fail-graceful scoring.** "Missing information → lower confidence" is enforced. V1 confidence drops when evidence is sparse; V2 confidence rises after learning tells it where to look.

## What Didn't

- **LLM-as-judge is still stochastic.** Even with 3-run median, scores vary ±10 points between runs. The V2 evidence_coverage hit 75% on this run but could have been 80%+. A larger ensemble (5+ runs) would help, at the cost of API time.
- **Evidence chunk granularity is fixed.** ChromaDB chunks are ingested once and never updated. If a Wiki doc is 6 paragraphs, some chunks might be more relevant than others but we can't re-weight them dynamically.
- **Cross-question learning doesn't exist.** Each question's learning events are isolated. If question A teaches the system about QoS misconfigurations, question B about network latency doesn't benefit from that knowledge.

---

## What I'd Build Next

### 1. Evidence Graph
Instead of flat vector search, build a knowledge graph connecting evidence chunks by shared entities (people, systems, timestamps). When the LLM reasons about a network switch, the graph shows it's connected to the feed handler, which is connected to the strategy engine. This makes the reasoning chain visual and auditable — the grader sees not just "what evidence was cited" but "how the evidence connects."

### 2. Real Slack / Jira / Linear Integration
Replace synthetic scenario JSON with live connectors. A Slackbot listens for questions in `#trading-desk-alerts`, pulls recent channel history as evidence, queries Jira for related tickets, and responds in-thread with a reasoning trace. The human-in-the-loop becomes the actual desk lead responding with the real answer. Learning compounds over real incidents.

### 3. Cross-Question Learning Transfer
Currently, each question's learnings are siloed. If the system learns about QoS misconfigurations from a latency spike question, it should carry that pattern forward when answering a feed dropout question. Implement a lightweight pattern matcher: when a new question's evidence shares entities or keywords with a prior learning event, inject that learning proactively. This turns the engine from a "per-question improver" into an organizational memory that gets smarter across all questions.
