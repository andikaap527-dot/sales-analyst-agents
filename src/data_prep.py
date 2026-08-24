"""Download the Superstore sales dataset from Kaggle and clean it.

Source: Kaggle `vivek468/superstore-dataset-final` (public, downloaded
anonymously via kagglehub). ~10k retail orders of a US office-supplies
company: customers, products, regions, sales, profit.

Output: data/orders.parquet
"""
from pathlib import Path

import kagglehub
import pandas as pd

from src.config import KAGGLE_DATASET, PROCESSED_PARQUET

# canonical column names we rely on downstream
RENAME = {
    "order id": "order_id",
    "order date": "order_date",
    "ship date": "ship_date",
    "ship mode": "ship_mode",
    "customer id": "customer_id",
    "customer name": "customer",
    "segment": "segment",
    "city": "city",
    "state": "state",
    "region": "region",
    "product id": "product_id",
    "category": "category",
    "sub-category": "subcategory",
    "product name": "product",
    "sales": "sales",
    "quantity": "quantity",
    "discount": "discount",
    "profit": "profit",
}


def main() -> None:
    print(f"Downloading {KAGGLE_DATASET} via kagglehub ...")
    dataset_dir = kagglehub.dataset_download(KAGGLE_DATASET)
    csv_path = next(Path(dataset_dir).glob("*.csv"))
    print(f"Downloaded {csv_path.name}")

    # Superstore CSVs are often windows-1252 encoded
    try:
        df = pd.read_csv(csv_path, encoding="utf-8")
    except UnicodeDecodeError:
        df = pd.read_csv(csv_path, encoding="windows-1252")
    print(f"Raw rows: {len(df):,}  columns: {list(df.columns)}")

    df.columns = [c.strip().lower() for c in df.columns]
    df = df.rename(columns=RENAME)
    keep = [c for c in RENAME.values() if c in df.columns]
    df = df[keep]

    for col in ("order_date", "ship_date"):
        df[col] = pd.to_datetime(df[col], format="mixed", dayfirst=False)
    df["product"] = df["product"].str.strip()
    df["year"] = df["order_date"].dt.year
    df["month"] = df["order_date"].dt.to_period("M").astype(str)

    df = df.dropna(subset=["order_id", "product", "sales"]).reset_index(drop=True)
    df.insert(0, "line_id", [f"L{i:05d}" for i in df.index])  # one row = one order line

    PROCESSED_PARQUET.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(PROCESSED_PARQUET, index=False)
    size_mb = PROCESSED_PARQUET.stat().st_size / 1e6
    span = f"{df.order_date.min().date()} .. {df.order_date.max().date()}"
    print(f"Saved {len(df):,} order lines ({span}) -> {PROCESSED_PARQUET} ({size_mb:.1f} MB)")
    print(f"Total sales ${df.sales.sum():,.0f} | total profit ${df.profit.sum():,.0f}")


if __name__ == "__main__":
    main()
