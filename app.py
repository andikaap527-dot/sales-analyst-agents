"""Gradio UI for the multi-agent sales analyst team.

Run:  python app.py   (from the repo root, after data_prep + ingest)
"""
import gradio as gr

from src.graph import run

DESCRIPTION = """# Sales Analyst Agents
A **LangGraph multi-agent team** over a retail company's sales data (Kaggle
Superstore): `router -> researcher (3 tools) -> analyst -> writer -> critic
(reflection loop)`. Numbers come from **real pandas aggregations** — never LLM
arithmetic. Watch the agent trace on the right.
Stack: LangGraph · ChromaDB · MiniLM · Qwen2.5-0.5B — 100% free, local, CPU.
"""

EXAMPLES = [
    "Compare sales and profit across our regions",
    "Give me a brief on how the company is doing",
    "What has customer Claire Gute bought from us?",
    "Why is our margin low in the Furniture category?",
]


def respond(question: str):
    yield "*Agents running (CPU — a full run takes a few minutes) ...*", ""
    result = run(question)
    trace_md = "\n".join(
        f"**`{s['node']}`** · {s['action']}  \n<sub>{s['detail']}</sub>"
        for s in result["trace"]
    )
    yield result["final"], trace_md


with gr.Blocks(title="Sales Analyst Agents") as demo:
    gr.Markdown(DESCRIPTION)
    question = gr.Textbox(label="Business question", placeholder=EXAMPLES[0])
    gr.Examples(EXAMPLES, inputs=question)
    go = gr.Button("Run agents", variant="primary")
    with gr.Row():
        with gr.Column(scale=3):
            brief = gr.Markdown(label="Answer", value="*The answer appears here.*")
        with gr.Column(scale=2):
            trace = gr.Markdown(label="Agent trace", value="*The agent trace appears here.*")

    go.click(respond, question, [brief, trace])
    question.submit(respond, question, [brief, trace])

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7861)
