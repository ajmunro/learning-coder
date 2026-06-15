"""Build embeddings for a codebase and store them in ChromaDB."""
import sys
import voyageai
import chromadb
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

EXTENSIONS = {".py", ".ts", ".tsx", ".js", ".jsx", ".go", ".rs", ".rb", ".java", ".md"}
IGNORE_DIRS = {".git", "node_modules", "venv", "agent-env", "__pycache__", ".agent-db", "dist", "build"}

vo = voyageai.Client()
db = chromadb.PersistentClient(path=".agent-db")
collection = db.get_or_create_collection("codebase")


def chunk_file(path: Path, chunk_size: int = 200):
    """Split a file into overlapping line chunks."""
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

    # Voyage AI has a batch limit, so chunk requests
    batch_size = 128
    for i in range(0, len(docs), batch_size):
        batch = docs[i : i + batch_size]
        embeds = vo.embed(batch, model="voyage-code-3").embeddings
        collection.upsert(
            documents=batch,
            embeddings=embeds,
            ids=ids[i : i + batch_size],
            metadatas=metas[i : i + batch_size],
        )
        print(f"  Indexed {min(i+batch_size, len(docs))}/{len(docs)} chunks")

    print(f"Done. Indexed {len(docs)} chunks across {len(set(m['file'] for m in metas))} files.")


if __name__ == "__main__":
    root = sys.argv[1] if len(sys.argv) > 1 else "."
    index_project(root)
