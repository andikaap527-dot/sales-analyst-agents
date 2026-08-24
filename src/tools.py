"""Tools available to the analyst-researcher agent.

The key design point: numeric questions are answered by run_metric - a REAL
pandas aggregation - never by asking the LLM to do arithmetic. Each tool
returns JSON-serialisable data so calls can be logged verbatim into the agent
trace shown in the UI.
"""
from functools import lru_cache

import pandas as pd
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

from src.config import CHROMA_DIR, COLLECTION_NAME, EMBEDDING_MODEL, PROCESSED_PARQUET

GROUP_DIMS = ("region", "category", "subcategory", "segment", "state", "year", "month", "product")
METRICS = ("sales", "profit", "quantity", "margin")


@lru_cache(maxsize=1)
def _store() -> Chroma:
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=CHROMA_DIR,
    )


@lru_cache(maxsize=1)
def _orders() -> pd.DataFrame:
    return pd.read_parquet(PROCESSED_PARQUET)


def search_records(query: str, k: int = 4, doc_type: str | None = None) -> list[dict]:
    """Semantic search over the hybrid index (order records + internal reports).

    doc_type: optionally restrict to "report" or "order" documents.
    """
    flt = {"doc_type": {"$eq": doc_type}} if doc_type else None
    results = _store().similarity_search(query, k=k, filter=flt)
    return [
        {
            "doc_id": doc.metadata.get("doc_id"),
            "type": doc.metadata.get("doc_type"),
            "title": doc.metadata.get("title"),
            "excerpt": doc.page_content[:300],
        }
        for doc in results
    ]


def run_metric(
    metric: str = "sales",
    group_by: str = "region",
    filter_dim: str | None = None,
    filter_value: str | None = None,
    top_n: int = 5,
) -> dict:
    """Deterministic pandas aggregation over the order data.

    metric: sales | profit | quantity | margin (profit/sales %)
    group_by: region | category | subcategory | segment | state | year | month | product
    Optional filter, e.g. filter_dim="region", filter_value="West".
    """
    if metric not in METRICS or group_by not in GROUP_DIMS:
        return {"error": f"metric must be one of {METRICS}, group_by one of {GROUP_DIMS}"}

    df = _orders()
    if filter_dim and filter_value:
        if filter_dim not in GROUP_DIMS:
            return {"error": f"filter_dim must be one of {GROUP_DIMS}"}
        df = df[df[filter_dim].astype(str).str.lower() == str(filter_value).lower()]
        if df.empty:
            return {"error": f"no rows where {filter_dim} == {filter_value}"}

    g = df.groupby(group_by)
    if metric == "margin":
        series = (g["profit"].sum() / g["sales"].sum() * 100).round(1)
        unit = "%"
    else:
        series = g[metric].sum().round(2)
        unit = "$" if metric in ("sales", "profit") else "units"

    series = series.sort_values(ascending=False)
    return {
        "metric": metric,
        "group_by": group_by,
        "filter": f"{filter_dim}={filter_value}" if filter_dim else "none",
        "unit": unit,
        "top": {str(k): float(v) for k, v in series.head(top_n).items()},
        "bottom": {str(k): float(v) for k, v in series.tail(min(top_n, max(0, len(series) - top_n))).items()},
    }


def lookup_customer(name: str) -> dict:
    """Purchase history summary for one customer (exact name match)."""
    df = _orders()
    g = df[df["customer"].str.lower() == name.lower()]
    if g.empty:
        return {"error": f"no customer named {name}"}
    return {
        "customer": g.iloc[0]["customer"],
        "segment": g.iloc[0]["segment"],
        "orders": int(g.order_id.nunique()),
        "total_spent": round(float(g.sales.sum()), 2),
        "total_profit": round(float(g.profit.sum()), 2),
        "favorite_category": g.groupby("category")["sales"].sum().idxmax(),
        "recent_purchases": [
            f"{r.order_date.date()}: {r.quantity}x {r.product} (${r.sales:.2f})"
            for r in g.sort_values("order_date", ascending=False).head(5).itertuples()
        ],
    }
