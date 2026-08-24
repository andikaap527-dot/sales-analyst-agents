"""Central configuration for the company sales RAG chatbot."""
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

# Data: the classic "Superstore" retail company dataset (public on Kaggle,
# downloaded anonymously via kagglehub - no Kaggle account required)
KAGGLE_DATASET = "vivek468/superstore-dataset-final"
PROCESSED_PARQUET = REPO_ROOT / "data" / "orders.parquet"

# Vector store
CHROMA_DIR = str(REPO_ROOT / "chroma_db")
COLLECTION_NAME = "sales_data"

# Models (all ungated on Hugging Face -> no account/token required)
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
LLM_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"

# Retrieval
TOP_K = 4                     # sources passed to the LLM
FETCH_K = 20                  # MMR candidate pool
MAX_NEW_TOKENS = 300

RANDOM_SEED = 42
