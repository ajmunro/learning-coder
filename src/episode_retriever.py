"""Retrieve past accepted episodes that are similar to the current task."""
import voyageai
from dotenv import load_dotenv

from src.memory import get_all_accepted

load_dotenv()
vo = voyageai.Client()


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = sum(x * x for x in a) ** 0.5
    nb = sum(x * x for x in b) ** 0.5
    return dot / (na * nb + 1e-9)


def get_similar_episodes(task: str, top_k: int = 3) -> list[dict]:
    """Embed task and all past accepted episodes, return top_k by cosine similarity."""
    accepted = get_all_accepted()
    if not accepted:
        return []

    tasks = [e["task"] for e in accepted]
    q_embed = vo.embed([task], model="voyage-code-3").embeddings[0]
    all_embeds = vo.embed(tasks, model="voyage-code-3").embeddings

    scored = sorted(
        zip([_cosine(q_embed, e) for e in all_embeds], accepted),
        key=lambda x: x[0],
        reverse=True,
    )
    return [ep for _, ep in scored[:top_k]]


def format_episodes(episodes: list[dict]) -> str:
    if not episodes:
        return ""
    parts = ["## Patterns from past accepted tasks in this codebase:"]
    for e in episodes:
        snippet = e["output"][:500]
        parts.append(f"### Past task: {e['task']}\n{snippet}")
    return "\n\n".join(parts)
