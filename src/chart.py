"""Turns the researcher's run_metric tool calls into a chart.

Nothing here inspects the question or the LLM's prose. It reads the numbers
the agent already computed with pandas, so the chart is literally a rendering
of a tool result. If the agent didn't compute anything numeric (a customer
lookup, say), there's no chart to draw and this returns None.
"""
import matplotlib

matplotlib.use("Agg")  # no GUI backend inside Gradio

import matplotlib.pyplot as plt

# transparent background so the plot sits on whatever the page is using
FG = "#374151"
MUTED = "#6b7280"
SERIES = ["#6d28d9", "#047857"]
NEG = "#b91c1c"


def _fmt(value: float, unit: str) -> str:
    if unit == "%":
        return f"{value:.1f}%"
    if unit != "$":
        return f"{value:,.0f}"
    if abs(value) >= 1000:
        return f"${value / 1000:,.0f}K"
    return f"${value:,.0f}"


def _panel(ax, labels, values, unit, color, title):
    colors = [NEG if v < 0 else color for v in values]
    ax.barh(labels, values, color=colors, height=0.6)
    span = max((abs(v) for v in values), default=1) or 1
    for y, v in enumerate(values):
        pad = span * 0.03
        ax.text(v + (pad if v >= 0 else -pad), y, _fmt(v, unit),
                va="center", ha="left" if v >= 0 else "right",
                color=FG, fontsize=8, fontweight="600")
    ax.set_title(title, color=FG, fontsize=10, fontweight="700", loc="left", pad=8)
    ax.patch.set_alpha(0)
    ax.tick_params(colors=MUTED, labelsize=8.5, length=0)
    ax.set_xticks([])
    for side in ("top", "right", "bottom", "left"):
        ax.spines[side].set_visible(False)
    ax.margins(x=0.22)


def chart_from_findings(findings: list[dict]):
    """matplotlib Figure built from the metric findings, or None."""
    metrics = [f for f in findings if f.get("kind") == "metric" and f.get("top")]
    if not metrics:
        return None

    # "compare sales and profit by region" produces two metrics over the same
    # dimension - show them as two panels so each keeps its own scale
    first = metrics[0]
    dim = first.get("group_by")
    same_dim = [m for m in metrics if m.get("group_by") == dim][:2]

    labels = list(same_dim[0]["top"].keys())[::-1]  # biggest bar on top
    n_rows = len(labels)
    height = max(2.3, 0.45 * n_rows + 1.2)

    fig, axes = plt.subplots(
        1, len(same_dim), figsize=(3.4 * len(same_dim) + 1.2, height), dpi=130
    )
    if len(same_dim) == 1:
        axes = [axes]
    fig.patch.set_alpha(0)

    for i, (ax, m) in enumerate(zip(axes, same_dim)):
        values = [m["top"].get(label, 0) for label in labels]
        _panel(ax, labels, values, m.get("unit", ""), SERIES[i % len(SERIES)],
               f"{m['metric'].title()} by {dim}")
        if i > 0:
            ax.set_yticklabels([])

    # leave a strip at the top: Gradio floats its own label chip over the plot
    fig.tight_layout(rect=(0, 0, 1, 0.87))
    return fig
