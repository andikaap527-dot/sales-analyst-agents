"""LangGraph multi-agent sales analyst team.

Graph:  router -> researcher -> (analyst?) -> writer -> critic -> [revise once] -> END

Two design rules keep a 0.5B local model honest:
  1. Numbers come from TOOLS (pandas aggregations), never from LLM arithmetic.
  2. Every LLM decision has a deterministic fallback - keyword routing, a
     code-based (not model-based) citation check in the critic, and a
     hard-capped revision loop - so the graph can never dead-end.
"""
import re
from functools import lru_cache
from typing import Literal, TypedDict

import pandas as pd
from langgraph.graph import END, START, StateGraph

from src.config import PROCESSED_PARQUET
from src.llm import generate
from src.tools import lookup_customer, run_metric, search_records


class AgentState(TypedDict, total=False):
    question: str
    route: str             # "lookup" | "analyze" | "brief"
    findings: list[dict]   # numbered evidence: records, reports, metrics
    analysis: str          # analyst output (analyze route only)
    draft: str             # writer output
    critique: str          # critic verdict + reason
    revision_count: int    # incremented by the critic; hard-caps the loop at 1
    trace: list[dict]      # every node/tool step, shown live in the UI
    final: str


def _log(state: AgentState, node: str, action: str, detail: str) -> None:
    state.setdefault("trace", []).append(
        {"node": node, "action": action, "detail": str(detail)[:300]}
    )


@lru_cache(maxsize=1)
def _customers() -> list[str]:
    df = pd.read_parquet(PROCESSED_PARQUET, columns=["customer"])
    return sorted(df.customer.unique().tolist())


# --------------------------------------------------------------------------- #
# Nodes
# --------------------------------------------------------------------------- #
def router(state: AgentState) -> AgentState:
    """Classify the request. Deterministic rules first; LLM only when unsure."""
    q = state["question"].lower()
    route = None
    if any(c.lower() in q for c in _customers()) or "order " in q or "customer" in q:
        route = "lookup"
    elif any(w in q for w in ("compare", "versus", " vs ", "difference", "why", "analyz", "analys", "trend", "margin")):
        route = "analyze"
    elif any(w in q for w in ("brief", "report", "overview", "summary", "how are we", "how did we", "state of")):
        route = "brief"

    if route is None:  # ambiguous -> ask the LLM, but validate its answer
        raw = generate(
            "Classify the business question. Reply with exactly one word: "
            "lookup, analyze, or brief.",
            state["question"],
        ).lower()
        route = next((r for r in ("lookup", "analyze", "brief") if r in raw), "analyze")
        _log(state, "router", "llm_classify", f"raw='{raw}' -> route={route}")
    else:
        _log(state, "router", "rule_match", f"route={route}")

    state["route"] = route
    return state


def _detect_metric_calls(question: str, route: str) -> list[dict]:
    """Deterministic parse of which pandas aggregations the question needs.
    A question naming several metrics ("compare sales and profit") gets one
    run_metric call per metric, so the writer never has to infer a number."""
    q = question.lower()
    metrics = []
    if "sales" in q or "revenue" in q or "sell" in q:
        metrics.append("sales")
    if "profit" in q and "margin" not in q:
        metrics.append("profit")
    if "margin" in q or "profitab" in q:
        metrics.append("margin")
    if "quantit" in q or "units" in q or "volume" in q:
        metrics.append("quantity")
    if not metrics:
        metrics = ["sales", "profit"] if route in ("analyze", "brief") else ["sales"]

    dims = [d for d in ("region", "category", "subcategory", "segment", "state", "month", "product") if d in q]
    if not dims:
        dims = ["region"] if route == "analyze" else ["category"]

    return [{"metric": m, "group_by": d} for d in dims[:2] for m in metrics[:2]]


def researcher(state: AgentState) -> AgentState:
    """Gather evidence: semantic search + pandas metrics + customer lookups."""
    question = state["question"]
    findings: list[dict] = []

    # Tool 1: semantic search - aggregate questions read internal reports,
    # lookup questions read order records
    doc_type = "report" if state["route"] in ("analyze", "brief") else None
    hits = search_records(question, k=2 if doc_type else 3, doc_type=doc_type)
    top_title = hits[0]["title"] if hits else "-"
    _log(state, "researcher", "tool:search_records",
         f"query='{question}' (doc_type={doc_type or 'any'}) -> {len(hits)} docs, top='{top_title}'")
    findings += [{"kind": "document", **h} for h in hits]

    # Tool 2: customer lookup when the question names a known customer
    q_low = question.lower()
    named = [c for c in _customers() if c.lower() in q_low]
    if named:
        customer = max(named, key=len)
        profile = lookup_customer(customer)
        _log(state, "researcher", "tool:lookup_customer", f"{customer} -> {profile}")
        findings.append({"kind": "customer_profile", "title": f"Customer profile - {customer}", **profile})

    # Tool 3: real aggregations for analyze/brief questions - never LLM math
    if state["route"] in ("analyze", "brief"):
        for call in _detect_metric_calls(question, state["route"]):
            result = run_metric(**call)
            _log(state, "researcher", "tool:run_metric", f"{call} -> {result}")
            findings.append({
                "kind": "metric",
                "title": f"Computed metric: {call['metric']} by {call['group_by']}",
                **result,
            })

    state["findings"] = findings[:6]
    return state


def _render_findings(findings: list[dict]) -> str:
    blocks = []
    for i, f in enumerate(findings, 1):
        if f["kind"] == "document":
            blocks.append(f"[{i}] {f['title']}: {f['excerpt'][:220]}")
        elif f["kind"] == "customer_profile":
            recent = "; ".join(f.get("recent_purchases", [])[:3])
            blocks.append(
                f"[{i}] {f['title']}: {f.get('orders')} orders, total spent "
                f"${f.get('total_spent'):,}, favorite category {f.get('favorite_category')}. "
                f"Recent: {recent}"
            )
        else:  # metric - whole dollars only: decimals invite digit-mangling by small LLMs
            unit = f.get("unit", "")
            if unit == "%":
                top = ", ".join(f"{k}: {v:.1f}%" for k, v in f.get("top", {}).items())
            elif unit == "$":
                top = ", ".join(f"{k}: ${v:,.0f}" for k, v in f.get("top", {}).items())
            else:
                top = ", ".join(f"{k}: {v:,.0f}" for k, v in f.get("top", {}).items())
            blocks.append(f"[{i}] {f['title']}, filter {f.get('filter')}: {top}")
    return "\n".join(blocks)


def analyst(state: AgentState) -> AgentState:
    """Analyze route only: interpret the computed numbers."""
    state["analysis"] = generate(
        "You are a sales analyst. Interpret the evidence in one short paragraph "
        "- what stands out and why it matters. Cite evidence as [1], [2], ... "
        "Use ONLY the numbers provided.",
        f"Question: {state['question']}\n\nEvidence:\n{_render_findings(state['findings'])}",
    )
    _log(state, "analyst", "interpret", state["analysis"])
    return state


def writer(state: AgentState) -> AgentState:
    """Compose the answer, grounded in the numbered evidence.

    A revision pass is framed as a mechanical rewrite of the previous draft -
    small models reliably edit a text; they unreliably 'respond to feedback'.
    """
    revising = bool(state.get("critique", "").startswith("REVISE"))
    evidence = _render_findings(state["findings"])
    extra = f"\n\nAnalyst notes:\n{state['analysis']}" if state.get("analysis") else ""

    if revising and "appear nowhere" in state.get("critique", ""):
        # mechanical figure-fix: small models edit reliably, they don't "respond
        # to feedback" reliably - so no reviewer framing, just a rewrite task
        output = generate(
            "Rewrite the answer below. Replace every figure with the exact "
            "value from the evidence. Change nothing else. Output only the "
            "rewritten answer.",
            f"Evidence:\n{evidence}\n\nAnswer:\n{state['draft']}\n\nRewritten answer:",
        )
    else:
        # both the first draft and a full re-draft (when the previous draft was
        # unusable) run the same generation - the critic re-verifies either way
        output = generate(
            "You write short business answers for company staff. Give the key "
            "numbers first, then 2-4 bullet points. Every bullet must end with "
            "its evidence number in brackets, for example: '- The West region "
            "leads with $725,458 in sales [2]'. Use ONLY the provided evidence "
            "- never invent figures.",
            f"Question: {state['question']}\n\nEvidence:\n{evidence}{extra}",
        )
    state["draft"] = output
    _log(state, "writer", "draft_revised" if revising else "draft", output)
    return state


def _numbers_in(text: str) -> set[float]:
    """Dollar-scale figures in a text, normalised (>= 100 to skip counts/percents)."""
    values = set()
    for tok in re.findall(r"\$?\d[\d,]*(?:\.\d+)?", text):
        try:
            v = float(tok.lstrip("$").replace(",", ""))
        except ValueError:
            continue
        if v >= 100:
            values.add(round(v))
    return values


def critic(state: AgentState) -> AgentState:
    """Reflection, done in code not vibes: verify every figure in the draft
    exists in the evidence, and that claims carry [n] citations."""
    draft = state.get("draft", "")
    cited = {int(n) for n in re.findall(r"\[(\d+)\]", draft)}
    n_findings = len(state.get("findings", []))

    evidence_numbers = _numbers_in(_render_findings(state.get("findings", [])))
    fabricated = sorted(
        v for v in _numbers_in(draft)
        if not any(abs(v - e) <= max(1, 0.01 * e) for e in evidence_numbers)
    )

    draft_numbers = _numbers_in(draft)
    if fabricated:
        listed = ", ".join(f"${v:,.0f}" for v in fabricated[:3])
        state["critique"] = (
            f"REVISE: these figures appear nowhere in the evidence: {listed}. "
            "Copy figures exactly from the evidence - do not merge or reformat them."
        )
    elif evidence_numbers and not draft_numbers:
        # guards against the model echoing instructions instead of answering
        state["critique"] = (
            "REVISE: the draft contains no figures. Answer the question using "
            "the exact numbers from the evidence."
        )
    elif cited and max(cited) > n_findings:
        state["critique"] = (
            f"REVISE: the draft cites [{max(cited)}] but only {n_findings} evidence items exist."
        )
    elif cited:
        state["critique"] = "APPROVE: figures verified against evidence, citations check out."
    else:
        # grounding is what matters; [n] markers are best-effort for a 0.5B model
        state["critique"] = (
            "APPROVE: every figure verified numerically against the evidence "
            "(citation markers absent)."
        )

    if state["critique"].startswith("REVISE"):
        # Track loop count HERE, in a node: state mutations inside conditional
        # edge functions are discarded by LangGraph and would loop forever.
        state["revision_count"] = state.get("revision_count", 0) + 1
    _log(state, "critic", "review", state["critique"])
    return state


def route_after_critic(state: AgentState) -> Literal["writer", "finalize"]:
    if state["critique"].startswith("REVISE") and state.get("revision_count", 0) <= 1:
        return "writer"
    return "finalize"


def finalize(state: AgentState) -> AgentState:
    final = state.get("draft", "No draft produced.")
    if state.get("critique", "").startswith("REVISE"):
        # revision cap reached with issues still open - publish honestly flagged
        final += f"\n\n> ⚠ Reviewer note (unresolved after 1 revision): {state['critique'][8:]}"
    state["final"] = final
    _log(state, "finalize", "done", f"{len(state['final'])} chars")
    return state


def route_after_researcher(state: AgentState) -> Literal["analyst", "writer"]:
    return "analyst" if state["route"] == "analyze" else "writer"


# --------------------------------------------------------------------------- #
# Graph assembly
# --------------------------------------------------------------------------- #
def build_graph():
    g = StateGraph(AgentState)
    g.add_node("router", router)
    g.add_node("researcher", researcher)
    g.add_node("analyst", analyst)
    g.add_node("writer", writer)
    g.add_node("critic", critic)
    g.add_node("finalize", finalize)

    g.add_edge(START, "router")
    g.add_edge("router", "researcher")
    g.add_conditional_edges("researcher", route_after_researcher)
    g.add_edge("analyst", "writer")
    g.add_edge("writer", "critic")
    g.add_conditional_edges("critic", route_after_critic)
    g.add_edge("finalize", END)
    return g.compile()


def run(question: str) -> AgentState:
    graph = build_graph()
    # recursion_limit is belt-and-braces: revision_count already caps the loop
    return graph.invoke(
        {"question": question, "trace": []}, config={"recursion_limit": 15}
    )


if __name__ == "__main__":
    import sys

    q = " ".join(sys.argv[1:]) or "Compare sales and profit across our regions"
    result = run(q)
    print("TRACE")
    for step in result["trace"]:
        print(f"  {step['node']:>10} | {step['action']:<22} | {step['detail'][:90]}")
    print("\nFINAL ANSWER\n" + "-" * 40)
    print(result["final"])
