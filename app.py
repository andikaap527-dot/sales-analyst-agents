"""Gradio front end.

Run it with `python app.py` from the repo root. The data and the vector index
are built automatically the first time, so there's nothing to prepare.
"""
import os
import re
from pathlib import Path

import gradio as gr
import pandas as pd

from src.config import CHROMA_DIR, PROCESSED_PARQUET


def bootstrap() -> None:
    """Build the data and the index if they aren't there yet.

    Saves a first-time user two commands, and it's what lets this run on a
    fresh Hugging Face Space, where the repo arrives without either.
    """
    if not PROCESSED_PARQUET.exists():
        from src import data_prep
        data_prep.main()
    if not Path(CHROMA_DIR).exists():
        from src import ingest
        ingest.main()


bootstrap()

from src.chart import chart_from_findings
from src.graph import run

df = pd.read_parquet(PROCESSED_PARQUET)

PIPELINE = [
    ("router", "picks lookup, analyze or brief"),
    ("researcher", "3 tools, incl. real pandas metrics"),
    ("analyst", "interprets the numbers"),
    ("writer", "drafts from numbered evidence"),
    ("critic", "checks every figure against the tools"),
]

HEADER = (
    '<div id="hdr">'
    '<div class="name">Sales analyst agents</div>'
    "<p>Ask a business question and five agents work it out between them. Every "
    "number comes from a real pandas aggregation rather than the model, and the "
    "last agent checks each figure in the draft against the tool output before "
    f"the answer is shown. Built on {len(df):,} order lines of company sales data.</p>"
    '<div id="pipe">'
    + '<span class="arr">→</span>'.join(
        f'<div class="node{" critic" if name == "critic" else ""}">'
        f'<span class="n">{name}</span><span class="r">{role}</span></div>'
        for name, role in PIPELINE
    )
    + "</div></div>"
)

CSS = """
#hdr { padding: 4px 2px 18px; border-bottom: 1px solid var(--border-color-primary); }
#hdr .name { font-size: 21px; font-weight: 600; letter-spacing: -0.01em; }
#hdr p { margin: 8px 0 0; max-width: 78ch; font-size: 13.5px; line-height: 1.55;
         color: var(--body-text-color-subdued); }
#pipe { display: flex; align-items: stretch; flex-wrap: wrap; gap: 8px; margin-top: 16px; }
#pipe .node { border: 1px solid var(--border-color-primary); border-radius: 7px;
              padding: 7px 12px; min-width: 108px; }
#pipe .node.critic { border-color: #b45309; }
#pipe .n { display: block; font-size: 12.5px; font-weight: 600;
           font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }
#pipe .r { display: block; font-size: 10.5px; margin-top: 2px;
           color: var(--body-text-color-subdued); }
#pipe .arr { align-self: center; color: var(--body-text-color-subdued); font-size: 13px; }
#trace { font-size: 12.5px; line-height: 1.5; }
#trace code { font-size: 11px; }
"""

EXAMPLES = [
    "Compare sales and profit across our regions",
    "Give me a brief on how the company is doing",
    "What has customer Claire Gute bought from us?",
    "Why is our margin low in the Furniture category?",
]


def flatten(detail: str) -> str:
    """Trace entries quote the draft, which may contain markdown tables and
    headings. Collapsing the newlines stops them rendering as real markdown and
    swallowing every entry below."""
    return re.sub(r"\s+", " ", detail).replace("|", "\\|").replace("#", "")


def respond(question: str):
    question = (question or "").strip()
    if not question:
        yield "Ask a business question to start.", gr.update(visible=False), ""
        return

    yield "Agents are working. A full run takes a few minutes on CPU.", gr.update(visible=False), ""
    result = run(question)

    trace = "\n\n".join(
        f"**`{step['node']}`** · {step['action']}  \n<sub>{flatten(step['detail'])}</sub>"
        for step in result["trace"]
    )
    fig = chart_from_findings(result.get("findings", []))
    yield result["final"], gr.update(value=fig, visible=fig is not None), trace


with gr.Blocks(title="Sales analyst agents") as demo:
    gr.HTML(HEADER)
    question = gr.Textbox(
        label="Business question",
        placeholder="e.g. compare sales and profit across our regions",
        autofocus=True,
    )
    go = gr.Button("Run agents", variant="primary")
    gr.Examples(EXAMPLES, inputs=question, label="Try one")

    with gr.Row():
        with gr.Column(scale=3):
            # chart first: the written answer can run long enough to push it
            # off the screen otherwise
            chart = gr.Plot(label="Straight from the agent's run_metric calls", visible=False)
            answer = gr.Markdown("The verified answer appears here.", label="Answer")
        with gr.Column(scale=2):
            trace = gr.Markdown(
                "Each node and tool call is logged here as it happens.",
                label="Agent trace",
                elem_id="trace",
            )

    go.click(respond, question, [answer, chart, trace])
    question.submit(respond, question, [answer, chart, trace])

if __name__ == "__main__":
    # Spaces needs 0.0.0.0; locally that would expose the app on the LAN.
    # GRADIO_SHARE=1 gives a temporary public link, handy from Colab.
    on_spaces = bool(os.environ.get("SPACE_ID"))
    demo.launch(
        css=CSS,  # Gradio 6 wants styling here, not on Blocks
        share=bool(os.environ.get("GRADIO_SHARE")),
        server_name="0.0.0.0" if on_spaces else "127.0.0.1",
        server_port=None if on_spaces else 7861,
    )
