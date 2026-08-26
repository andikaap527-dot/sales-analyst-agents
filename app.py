"""Gradio UI for the multi-agent sales analyst team.

Run:  python app.py   (from the repo root, after data_prep + ingest)
"""
import re

import gradio as gr
import pandas as pd

from src.chart import chart_from_findings
from src.config import PROCESSED_PARQUET
from src.graph import run

_df = pd.read_parquet(PROCESSED_PARQUET)

_NODE = (
    "<div style='background:{bg};border:1px solid {border};border-radius:10px;"
    "padding:8px 14px;text-align:center;'>"
    "<div style='font-size:15px;'>{icon}</div>"
    "<div style='font-size:12px;font-weight:700;color:#e2e8f0;'>{name}</div>"
    "<div style='font-size:10px;color:#94a3b8;'>{role}</div></div>"
)
_ARROW = "<div style='color:#475569;font-size:16px;align-self:center;'>→</div>"

_PIPELINE = _ARROW.join([
    _NODE.format(icon="🧭", name="router", role="rules first, LLM fallback", bg="#1e293b", border="#334155"),
    _NODE.format(icon="🔎", name="researcher", role="3 tools · pandas metrics", bg="#1e293b", border="#334155"),
    _NODE.format(icon="📊", name="analyst", role="interprets the numbers", bg="#1e293b", border="#334155"),
    _NODE.format(icon="✍️", name="writer", role="drafts from evidence", bg="#1e293b", border="#334155"),
    _NODE.format(icon="🧐", name="critic", role="verifies every figure", bg="#312e1b", border="#a16207"),
])

# Gradio's CSS overrides inherited text colour, so every element carries its own
_B = "font-weight:700;color:#f8fafc;"

HEADER_HTML = f"""
<div style="background:linear-gradient(120deg,#0f172a 0%,#312e81 60%,#6d28d9 100%);
            border-radius:18px;padding:26px 28px;">
  <div style="font-size:30px;font-weight:800;letter-spacing:-.02em;color:#ffffff;">
    🤖 <span style="color:#ffffff;">Sales</span>
    <span style="color:#c4b5fd;">Analyst Agents</span></div>
  <div style="margin-top:6px;font-size:14px;color:#cbd5e1;max-width:900px;">
    <span style="color:#cbd5e1;">A </span>
    <span style="{_B}">LangGraph multi-agent team</span>
    <span style="color:#cbd5e1;"> over the company's sales data
    ({len(_df):,} order lines, Kaggle Superstore). Numbers come from </span>
    <span style="{_B}">real pandas aggregations — never LLM arithmetic</span>
    <span style="color:#cbd5e1;"> — and a critic verifies every figure in the draft
    numerically before it ships. </span>
    <span style="color:#94a3b8;">LangGraph · ChromaDB · MiniLM · Qwen2.5 · 100% free · local · CPU</span>
  </div>
</div>
<div style="display:flex;gap:8px;margin-top:12px;flex-wrap:wrap;justify-content:space-between;
            background:#0f172a;border:1px solid #334155;border-radius:14px;padding:12px 16px;">
  {_PIPELINE}
</div>
"""

EXAMPLES = [
    "Compare sales and profit across our regions",
    "Give me a brief on how the company is doing",
    "What has customer Claire Gute bought from us?",
    "Why is our margin low in the Furniture category?",
]

_ICONS = {"router": "🧭", "researcher": "🔎", "analyst": "📊", "writer": "✍️",
          "critic": "🧐", "finalize": "✅"}


def _flatten(detail: str) -> str:
    """Trace details quote the draft, which may contain markdown tables and
    headings. Left alone they render as real tables and eat the entries below.
    Collapsing the newlines is enough to defuse both."""
    return re.sub(r"\s+", " ", detail).replace("|", "\\|").replace("#", "")


def respond(question: str):
    yield "*Agents running (CPU — a full run takes a few minutes) ...*", gr.update(visible=False), ""
    result = run(question)
    trace_md = "\n\n".join(
        f"{_ICONS.get(s['node'], '•')} **`{s['node']}`** · {s['action']}  \n"
        f"<sub>{_flatten(s['detail'])}</sub>"
        for s in result["trace"]
    )
    fig = chart_from_findings(result.get("findings", []))
    yield result["final"], gr.update(value=fig, visible=fig is not None), trace_md


with gr.Blocks(title="Sales Analyst Agents") as demo:
    gr.HTML(HEADER_HTML)
    question = gr.Textbox(label="Business question", placeholder=EXAMPLES[0])
    gr.Examples(EXAMPLES, inputs=question)
    go = gr.Button("Run agents", variant="primary")
    with gr.Row():
        with gr.Column(scale=3):
            # chart above the prose: it's the summary, and the written answer
            # can run long enough to push it off the screen otherwise
            chart = gr.Plot(label="Charted straight from the agent's run_metric calls", visible=False)
            brief = gr.Markdown(label="Answer", value="*The verified answer appears here.*")
        with gr.Column(scale=2):
            trace = gr.Markdown(label="Agent trace", value="*Every node and tool call appears here, live.*")

    go.click(respond, question, [brief, chart, trace])
    question.submit(respond, question, [brief, chart, trace])

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7861)
