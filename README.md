# Sales Analyst Agents

Ask a business question and a small team of agents works it out: one routes the question, one gathers evidence with tools, one interprets it, one writes the answer, and one checks every number in that answer against the evidence before it ships. You can watch the whole thing happen in the trace panel.

Runs on a laptop, CPU only, no API keys.

![Demo](assets/demo.png)

## The idea

This is the agent half of a portfolio I built after the IBM RAG and Agentic AI certificate. The [other repo](https://github.com/andikaap527-dot/sales-rag-chatbot) does retrieval over the same company sales data; this one is about getting several agents to cooperate without the whole thing falling apart.

I set two rules early on and everything else followed from them:

**Numbers come from tools, never from the model.** Anything numeric goes through `run_metric`, which is a real pandas groupby. The LLM's job is deciding what to say, not doing arithmetic. A 0.5B model asked to add up four regions will confidently produce a wrong total.

**Nothing the model writes is trusted until code checks it.** The critic pulls every dollar figure out of the draft with a regex and matches it against the tool output numerically. If a figure isn't in the evidence, the draft goes back for a rewrite.

## The graph

![Agent graph](assets/agent-graph.svg)

<sub>That's a draw.io file — [`assets/agent-graph.drawio`](assets/agent-graph.drawio) — so you can open it at
[app.diagrams.net](https://app.diagrams.net) (File → Open From → Device) and edit it.</sub>

The **router** picks between lookup, analyze and brief. It tries keyword rules first and only asks the LLM when those don't fire, then validates whatever comes back against the three valid options.

The **researcher** has three tools: a filtered vector search (reports for aggregate questions, order records for lookups), `run_metric` for pandas aggregations, and `lookup_customer` for purchase history. Which metrics to compute is worked out in code from the question, not asked of the model.

The **analyst** only runs on comparison questions and interprets what the numbers show.

The **writer** drafts from numbered evidence. Revisions are worded as a mechanical rewrite ("replace every figure with the exact value from the evidence") rather than as feedback, because a small model will happily reply to feedback by describing the feedback instead of fixing the draft. I found that out the hard way — one run's final answer was literally the reviewer's complaint, restated.

The **critic** is the interesting one. It's not an LLM judging another LLM; it's regex and arithmetic. It also catches drafts with no figures at all, which is what an instruction-echo failure looks like.

## Watching it catch a mistake

Real trace from `Give me a brief on how the company is doing`:

```
      router | rule_match          | route=brief
  researcher | tool:search_records | (doc_type=report) -> 2 docs, top='Region report...'
  researcher | tool:run_metric     | {'metric': 'sales', 'group_by': 'category'} -> {...}
  researcher | tool:run_metric     | {'metric': 'profit', 'group_by': 'category'} -> {...}
      writer | draft               | ### Company Performance Summary ...
      critic | review              | REVISE: these figures appear nowhere in the evidence: $1,337.
      writer | draft_revised       | ### Company Performance Summary ...
      critic | review              | APPROVE: every figure verified numerically against the evidence.
    finalize | done                | 602 chars
```

The writer invented $1,337. Nothing in the data says $1,337. The critic caught it, the rewrite fixed it, the second draft passed. That loop is the whole point of the project.

If a draft still fails after its one revision, the answer ships with the reviewer's complaint attached rather than quietly pretending it's fine.

## The chart

The chart under each answer is drawn from the researcher's `run_metric` results — the same numbers the writer was given. No question parsing, no model involvement, just a rendering of what the tool returned. Ask it to compare two metrics over the same dimension and you get two panels side by side, each with its own scale, because sales and profit differ by an order of magnitude and a shared axis makes profit invisible.

Questions that don't compute anything numeric, like a customer lookup, don't get a chart.

## Making a 0.5B model behave

Most of the real work here was guardrails. A few that mattered:

- LangGraph throws away state changes made inside conditional edge functions, so a revision counter set there loops forever. It has to be set in a node. This cost me a solid hour of thinking inference was just slow, when the graph was actually spinning.
- Money is rendered to whole dollars before it reaches the prompt. Given `$91,522.78` the model produced `$91,522,789`. Given `$91,523` it copies it correctly.
- Every LLM decision has a deterministic fallback, so nothing can dead-end.
- The revision loop is capped at one pass.

One limitation I haven't solved: the critic proves a figure exists in the evidence, not that it's been given the right label. A draft that swaps two correct numbers between two correct labels passes. Catching that needs structured output from the writer rather than prose, which is where I'd go next.

## The data

[Superstore](https://www.kaggle.com/datasets/vivek468/superstore-dataset-final) from Kaggle: 9,994 order lines from a fictional US office-supplies retailer, 2014-2017. It's a public dataset, so `kagglehub` pulls it without a login and you don't need a Kaggle account to run any of this.

It suits the project because it carries text fields (customer, product, city) alongside numbers (sales, profit, discount, quantity) across four dimensions worth slicing by: region, category, segment and year. That mix is what creates the problem the whole thing is built around, since no single row can answer "which region sells best?".

Worth saying plainly: it's synthetic. It began life as a Tableau sample, not a real company's books.

It ends up in three places:

| Where | What |
|---|---|
| `src/config.py` | the dataset id, `vivek468/superstore-dataset-final` - the only place it's named |
| `~/.cache/kagglehub/datasets/vivek468/.../Sample - Superstore.csv` | the raw 2.2 MB download, outside the repo |
| `data/orders.parquet` | the cleaned 460 KB version, committed so a fresh clone has working data immediately |

`src/data_prep.py` handles the download and the cleaning.

## Running it

```bash
git clone https://github.com/andikaap527-dot/sales-analyst-agents
cd sales-analyst-agents
python -m venv venv && venv\Scripts\activate     # Windows
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

python -m src.data_prep    # pulls the Superstore dataset from Kaggle
python -m src.ingest       # builds the ChromaDB index, ~2 min
python app.py              # http://127.0.0.1:7861
```

Anonymous Kaggle download, ungated Hugging Face models, so no accounts or tokens needed. A full agent run takes a few minutes on CPU — most of that is four separate LLM calls.

Or from the terminal:

```bash
python -m src.graph "Compare sales and profit across our regions"
```

## What's in here

```
src/
  config.py     # paths, models, settings
  data_prep.py  # Kaggle -> cleaned parquet
  ingest.py     # order records + generated reports -> ChromaDB
  llm.py        # the shared local model
  tools.py      # search_records / run_metric / lookup_customer
  graph.py      # the state machine, where most of the thinking is
  chart.py      # renders whatever run_metric returned
app.py          # Gradio UI with the live trace
```

LangGraph, ChromaDB, `all-MiniLM-L6-v2`, `Qwen2.5-0.5B-Instruct`.
