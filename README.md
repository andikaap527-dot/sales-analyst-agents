# Sales Analyst Agents — a LangGraph multi-agent team over company data

**Ask a business question; watch a team of agents route it, pull evidence with tools, compute real numbers with pandas, draft an answer, and have a critic numerically verify every figure before it ships. 100% free, local, CPU-only.**

![Demo](assets/demo.png)

## Why this project

Built to demonstrate the **agentic AI** half of the IBM RAG and Agentic AI Professional Certificate on a business problem: turning "how are we doing?" into a grounded, verified answer over a retail company's sales data (Kaggle Superstore, ~10k order lines).

Two rules drive the whole design:

1. **Numbers come from tools, never from LLM arithmetic.** The researcher calls `run_metric` — a real pandas aggregation — for anything numeric. The LLM's job is wording, not math.
2. **Every LLM output is untrusted until code verifies it.** The critic extracts every dollar figure from the draft and checks it against the tool outputs *numerically*. Fabricated or digit-mangled figures trigger a mechanical revision pass; an unfixable draft ships with an explicit reviewer warning instead of silently shipping wrong numbers.

## The agent graph

```mermaid
flowchart TD
    S([business question]) --> R{router\nrules first, LLM fallback}
    R --> RES[researcher]
    RES -.->|tool| T1[search_records\nChromaDB: records + reports]
    RES -.->|tool| T2[run_metric\nreal pandas aggregation]
    RES -.->|tool| T3[lookup_customer\npurchase history]
    RES -->|route = analyze| AN[analyst\ninterpret the numbers]
    RES -->|otherwise| W[writer]
    AN --> W
    W --> C{critic\nnumeric verification of every figure}
    C -->|REVISE, once| W
    C -->|APPROVE| F([answer])
```

| Agent | Role |
|---|---|
| **router** | Classifies the request (`lookup` / `analyze` / `brief`). Deterministic keyword + known-customer rules first; LLM classification only when ambiguous — with output validation. |
| **researcher** | Gathers evidence with 3 tools: filtered semantic search (reports for aggregate questions, records for lookups), `run_metric` pandas aggregations parsed deterministically from the question, and `lookup_customer` profiles. |
| **analyst** | (analyze route) Interprets the computed numbers — what stands out and why. |
| **writer** | Composes the answer from numbered evidence. Revision passes are framed as *mechanical rewrites* ("replace every figure with the exact value"), because small models edit reliably but respond to feedback unreliably. |
| **critic** | Reflection **in code, not vibes**: extracts every figure from the draft, matches it numerically (±1%) against the evidence, guards against instruction-echo drafts, validates citation indices. One revision max, then an explicit reviewer note on anything unresolved. |

## Real run — the critic catching a fabricated figure

Request: `Give me a brief on how the company is doing`

```
TRACE
      router | rule_match          | route=brief
  researcher | tool:search_records | (doc_type=report) -> 2 docs, top='Region report...'
  researcher | tool:run_metric     | {'metric': 'sales', 'group_by': 'category'} -> {...}
  researcher | tool:run_metric     | {'metric': 'profit', 'group_by': 'category'} -> {...}
      writer | draft               | ### Company Performance Summary ...
      critic | review              | REVISE: these figures appear nowhere in the evidence: $1,337.
                                     Copy figures exactly from the evidence...
      writer | draft_revised       | ### Company Performance Summary ...
      critic | review              | APPROVE: every figure verified numerically against the evidence.
    finalize | done                | 602 chars
```

The writer invented **$1,337**; the critic's numeric check caught it; the mechanical rewrite fixed it; the second draft verified clean. That loop — generate → verify with code → repair — is the point of the project.

## Reliability engineering for a 0.5B model

Free local models drift. Instead of pretending otherwise, every decision point has a deterministic guardrail:

- router output validated against a closed set, with keyword fallback;
- metric selection (`sales/profit/margin/quantity` × `region/category/...`) parsed from the question in code;
- evidence figures rendered as whole dollars — decimals invite digit-mangling;
- the critic detects instruction-echo drafts (drafts with no figures at all);
- the revision loop is hard-capped via a counter stored in graph state (state mutations inside LangGraph conditional edges are discarded — the counter must live in a node);
- known residual limitation, documented honestly: numeric verification proves a figure *exists* in the evidence, not that its *label* is right.

## Quickstart

```bash
git clone https://github.com/USERNAME/sales-analyst-agents
cd sales-analyst-agents
python -m venv venv && venv\Scripts\activate     # Windows
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

python -m src.data_prep    # download + clean the Kaggle Superstore dataset
python -m src.ingest       # build the ChromaDB index (~2 min on CPU)
python app.py              # Gradio UI at http://127.0.0.1:7861
```

Or from the CLI:

```bash
python -m src.graph "Compare sales and profit across our regions"
```

## Repo tour

```
src/
  config.py     # models, paths, retrieval knobs
  data_prep.py  # Kaggle download -> clean -> data/orders.parquet
  ingest.py     # order records + generated internal reports -> ChromaDB
  llm.py        # shared local Qwen2.5 chat model
  tools.py      # search_records / run_metric / lookup_customer
  graph.py      # the LangGraph state machine (the interesting file)
app.py          # Gradio UI: answer + live agent trace
```

## Skills demonstrated

Multi-agent orchestration (LangGraph `StateGraph`), conditional routing, tool design with full invocation logging, deterministic tool-call planning, reflection loops verified in code, typed shared state, RAG-as-a-tool, small-model guardrail engineering.

## Related

Part 1 of this portfolio: [sales-rag-chatbot](https://github.com/USERNAME/sales-rag-chatbot) — the RAG pipeline over the same company data, with hybrid retrieval and measured Hit-Rate/MRR.

## License

MIT
