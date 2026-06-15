"""Semantic retrieval over the indexed codebase."""
import voyageai
import chromadb
from dotenv import load_dotenv

load_dotenv()

vo = voyageai.Client()
db = chromadb.PersistentClient(path=".agent-db")
collection = db.get_or_create_collection("codebase")


def retrieve(query: str, top_k: int = 8) -> list[dict]:
    """Return the top_k most relevant code chunks for a query."""
    embed = vo.embed([query], model="voyage-code-3").embeddings[0]
    results = collection.query(embeddings=[embed], n_results=top_k)

    if not results["documents"] or not results["documents"][0]:
        return []

    return [
        {"file": meta["file"], "line": meta["line"], "content": doc}
        for doc, meta in zip(results["documents"][0], results["metadatas"][0])
    ]


def format_context(chunks: list[dict]) -> str:
    """Format chunks as a readable context block."""
    if not chunks:
        return "(no relevant code found in index)"
    return "\n\n".join(
        f"### {c['file']} (line {c['line']})\n{c['content']}" for c in chunks
    )
