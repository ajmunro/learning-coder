"""Build embeddings for a codebase and store them in ChromaDB."""
import sys
import voyageai
import chromadb
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

EXTENSIONS = {".py", ".ts", ".tsx", ".js", ".jsx", ".go", ".rs", ".rb", ".java", ".md"}
IGNORE_DIRS = {".git", "node_modules", "venv", "agent-env", "__pycache__", ".agent-db", "dist", "build"}

# Voyage limits: 120k tokens per batch, 128 items per batch.
# Keep a safety margin to avoid edge-case truncation.
MAX_TOKENS_PER_BATCH = 100_000
MAX_ITEMS_PER_BATCH = 128
# voyage-code-3 has a 32k context per item; truncate anything longer.
MAX_TOKENS_PER_CHUNK = 30_000

vo = voyageai.Client()
db = chromadb.PersistentClient(path=".agent-db")
collection = db.get_or_create_collection("codebase")


def chunk_file(path: Path, chunk_size: int = 200):
    """Split a file into line-based chunks."""
    try:
        lines = path.read_text(errors="ignore").splitlines()
    except (UnicodeDecodeError, PermissionError):
        return
    for i in range(0, len(lines), chunk_size):
        yield "\n".join(lines[i : i + chunk_size]), i


def should_index(path: Path) -> bool:
    if path.suffix not in EXTENSIONS:
        return False
    if any(part in IGNORE_DIRS for part in path.parts):
        return False
    return True


def count_tokens(text: str) -> int:
    """Use Voyage's tokenizer for accurate counts."""
    return vo.count_tokens([text], model="voyage-code-3")


def truncate_to_tokens(text: str, max_tokens: int) -> str:
    """Truncate text by approximate token count."""
    if count_tokens(text) <= max_tokens:
        return text
    # Rough heuristic: ~4 chars per token. Trim and verify.
    approx_chars = max_tokens * 4
    truncated = text[:approx_chars]
    while count_tokens(truncated) > max_tokens and len(truncated) > 100:
        truncated = truncated[: int(len(truncated) * 0.9)]
    return truncated


def batch_by_tokens(docs, ids, metas):
    """Yield batches that stay under both token and item limits."""
    batch_docs, batch_ids, batch_metas = [], [], []
    batch_tokens = 0

    for doc, did, meta in zip(docs, ids, metas):
        doc_tokens = count_tokens(doc)

        # If a single doc exceeds the per-item limit, truncate it
        if doc_tokens > MAX_TOKENS_PER_CHUNK:
            doc = truncate_to_tokens(doc, MAX_TOKENS_PER_CHUNK)
            doc_tokens = count_tokens(doc)

        # Flush current batch if adding this doc would exceed either limit
        would_exceed = (
            batch_tokens + doc_tokens > MAX_TOKENS_PER_BATCH
            or len(batch_docs) >= MAX_ITEMS_PER_BATCH
        )
        if would_exceed and batch_docs:
            yield batch_docs, batch_ids, batch_metas
            batch_docs, batch_ids, batch_metas = [], [], []
            batch_tokens = 0

        batch_docs.append(doc)
        batch_ids.append(did)
        batch_metas.append(meta)
        batch_tokens += doc_tokens

    if batch_docs:
        yield batch_docs, batch_ids, batch_metas


def index_project(root: str = "."):
    """Walk the project and embed every code chunk."""
    root_path = Path(root).resolve()
    print(f"Indexing {root_path}...")

    docs, ids, metas = [], [], []
    for f in root_path.rglob("*"):
        if not f.is_file() or not should_index(f):
            continue
        for chunk, line in chunk_file(f):
            if not chunk.strip():
                continue
            docs.append(chunk)
            ids.append(f"{f}:{line}")
            metas.append({"file": str(f), "line": line})

    if not docs:
        print("No files to index.")
        return

    total = len(docs)
    processed = 0
    for batch_docs, batch_ids, batch_metas in batch_by_tokens(docs, ids, metas):
        embeds = vo.embed(batch_docs, model="voyage-code-3").embeddings
        collection.upsert(
            documents=batch_docs,
            embeddings=embeds,
            ids=batch_ids,
            metadatas=batch_metas,
        )
        processed += len(batch_docs)
        print(f"  Indexed {processed}/{total} chunks")

    print(
        f"Done. Indexed {total} chunks across "
        f"{len(set(m['file'] for m in metas))} files."
    )


if __name__ == "__main__":
    root = sys.argv[1] if len(sys.argv) > 1 else "."
    index_project(root)
