"""Build the vector store from the company's sales data.

Tabular data needs a hybrid document strategy for RAG:
  1. ORDER RECORDS - every order line rendered as a sentence, for lookup
     questions ("what did Claire Gute buy?").
  2. INTERNAL REPORTS - auto-generated aggregate summaries (company overview,
     per region / category / segment / year, top & bottom performers), for
     aggregate questions ("which region sells best?") that row-level retrieval
     alone can never answer.

Both are embedded with all-MiniLM-L6-v2 into a persistent ChromaDB collection.
"""
import shutil
import time
from pathlib import Path

import pandas as pd
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings

from src.config import CHROMA_DIR, COLLECTION_NAME, EMBEDDING_MODEL, PROCESSED_PARQUET


def order_documents(df: pd.DataFrame) -> list[Document]:
    docs = []
    for r in df.itertuples():
        text = (
            f"Order {r.order_id} on {r.order_date.date()}: customer {r.customer} "
            f"({r.segment} segment) bought {r.quantity}x {r.product} "
            f"[{r.category} / {r.subcategory}] for ${r.sales:.2f} "
            f"(profit ${r.profit:.2f}, discount {r.discount:.0%}). "
            f"Shipped {r.ship_mode} to {r.city}, {r.state} ({r.region} region)."
        )
        docs.append(
            Document(
                page_content=text,
                metadata={
                    "doc_id": r.line_id,
                    "doc_type": "order",
                    "title": f"Order {r.order_id} - {r.customer}",
                    # exact-match keys for hybrid retrieval (see rag_chain.py)
                    "customer": r.customer,
                    "order_id": r.order_id,
                    "order_date": str(r.order_date.date()),
                },
            )
        )
    return docs


def _money(x: float) -> str:
    return f"${x:,.0f}"


def _group_report(df: pd.DataFrame, dim: str, value: str) -> str:
    """One internal report for a slice of the business (a region, a category...)."""
    g = df[df[dim] == value]
    by_year = g.groupby("year")["sales"].sum()
    top_products = g.groupby("product")["sales"].sum().nlargest(3)
    top_sub = g.groupby("subcategory")["sales"].sum().nlargest(3)
    margin = g.profit.sum() / g.sales.sum() * 100
    lines = [
        f"Internal sales report - {dim} {value}.",
        f"Total sales {_money(g.sales.sum())} across {g.order_id.nunique():,} orders; "
        f"total profit {_money(g.profit.sum())} (margin {margin:.1f}%).",
        "Sales by year: " + ", ".join(f"{y}: {_money(v)}" for y, v in by_year.items()) + ".",
        "Top sub-categories: " + ", ".join(f"{s} ({_money(v)})" for s, v in top_sub.items()) + ".",
        "Top products: " + "; ".join(f"{p} ({_money(v)})" for p, v in top_products.items()) + ".",
    ]
    return " ".join(lines)


def report_documents(df: pd.DataFrame) -> list[Document]:
    """Auto-generated 'internal reports' embedded alongside the raw orders.

    Each report carries a `slice_value` metadata key (e.g. "west", "furniture",
    "2017", "overview") so rag_chain.retrieve() can route questions that name a
    business dimension straight to the right report.
    """
    reports: list[tuple[str, str, str]] = []  # (title, slice_value, text)

    # Company overview
    by_region = df.groupby("region")["sales"].sum().sort_values(ascending=False)
    by_cat = df.groupby("category")["sales"].sum().sort_values(ascending=False)
    by_year = df.groupby("year")["sales"].sum()
    reports.append((
        "Company overview",
        "overview",
        "Internal sales report - company overview. "
        f"Superstore total sales {_money(df.sales.sum())} and total profit "
        f"{_money(df.profit.sum())} over {df.order_id.nunique():,} orders from "
        f"{df.order_date.min().date()} to {df.order_date.max().date()}. "
        "Sales by region (best to worst): "
        + ", ".join(f"{r} ({_money(v)})" for r, v in by_region.items()) + ". "
        "Sales by category: "
        + ", ".join(f"{c} ({_money(v)})" for c, v in by_cat.items()) + ". "
        "Sales by year: "
        + ", ".join(f"{y}: {_money(v)}" for y, v in by_year.items()) + "."
    ))

    # One report per region / category / segment / year
    for dim in ("region", "category", "segment"):
        for value in sorted(df[dim].unique()):
            reports.append((
                f"{dim.title()} report - {value}", str(value).lower(),
                _group_report(df, dim, value),
            ))
    for year in sorted(df["year"].unique()):
        g = df[df["year"] == year]
        by_q = g.groupby(g.order_date.dt.quarter)["sales"].sum()
        reports.append((
            f"Year report - {year}",
            str(year),
            f"Internal sales report - year {year}. Total sales {_money(g.sales.sum())}, "
            f"profit {_money(g.profit.sum())}, {g.order_id.nunique():,} orders. "
            "Sales by quarter: "
            + ", ".join(f"Q{q}: {_money(v)}" for q, v in by_q.items()) + ". "
            f"Best region: {g.groupby('region')['sales'].sum().idxmax()}; "
            f"best category: {g.groupby('category')['sales'].sum().idxmax()}."
        ))

    # Top & bottom performers
    prod = df.groupby("product").agg(sales=("sales", "sum"), profit=("profit", "sum"))
    reports.append((
        "Top products report",
        "top products",
        "Internal sales report - top 10 products by revenue: "
        + "; ".join(f"{p} ({_money(v)})" for p, v in prod.sales.nlargest(10).items()) + "."
    ))
    reports.append((
        "Loss-makers report",
        "loss-makers",
        "Internal sales report - the 10 least profitable products (loss-makers): "
        + "; ".join(f"{p} (profit {_money(v)})" for p, v in prod.profit.nsmallest(10).items()) + "."
    ))

    return [
        Document(
            page_content=text,
            metadata={
                "doc_id": f"R{i:03d}",
                "doc_type": "report",
                "title": title,
                "slice_value": slice_value,
            },
        )
        for i, (title, slice_value, text) in enumerate(reports)
    ]


def main() -> None:
    df = pd.read_parquet(PROCESSED_PARQUET)
    orders = order_documents(df)
    reports = report_documents(df)
    docs = reports + orders
    print(f"{len(orders):,} order records + {len(reports)} internal reports = {len(docs):,} documents")

    if Path(CHROMA_DIR).exists():
        shutil.rmtree(CHROMA_DIR)  # rebuild from scratch for a deterministic index

    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    store = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=CHROMA_DIR,
    )

    start = time.time()
    batch = 500
    for i in range(0, len(docs), batch):
        store.add_documents(docs[i : i + batch])
        print(f"  embedded {min(i + batch, len(docs)):,}/{len(docs):,}  ({time.time() - start:.0f}s)")

    print(f"Chroma collection '{COLLECTION_NAME}' holds {store._collection.count():,} documents")
    print(f"Persisted to {CHROMA_DIR}")


if __name__ == "__main__":
    main()
