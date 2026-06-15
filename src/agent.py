"""Core agentic loop: Claude reasons, tools execute, results flow back."""
import os
from pathlib import Path
import anthropic
from dotenv import load_dotenv

from src.retriever import retrieve, format_context
from src.episode_retriever import get_similar_episodes, format_episodes
from src.tools import TOOLS, execute_tool
from src.memory import log_episode, mark_accepted, stats

load_dotenv()
client = anthropic.Anthropic()

MODELS = {
    "haiku":  "claude-haiku-4-5",
    "sonnet": "claude-sonnet-4-6",
    "opus":   "claude-opus-4-7",
}
DEFAULT_MODEL = "haiku"
MAX_TURNS = 15

SYSTEM_PROMPT = """You are a senior software engineer with full access to this codebase.

You have four tools:
- search_codebase: semantic search over the indexed code
- read_file: read a specific file's contents
- write_file: write content to a file (shows a diff for confirmation)
- run_command: run shell commands such as tests or linting

Workflow:
1. Always search_codebase first to understand context before making changes
2. Read specific files when you need full context
3. Make changes via write_file (a diff will be shown to the user)
4. After writing code, run the relevant tests to verify your work
5. If tests fail, fix the issue and re-run

Be decisive. Don't loop searching for the same thing repeatedly. If you have enough information, act.
When you have completed the task, give a brief final summary and stop."""


def _read_requirements() -> str:
    target = Path(os.environ.get("TARGET_CODEBASE", "."))
    req_path = target / "REQUIREMENTS.md"
    if req_path.exists():
        return f"\n## Project requirements (from REQUIREMENTS.md):\n{req_path.read_text()}\n"
    return ""


def run_agent(task: str, auto_confirm: bool = False, model: str = DEFAULT_MODEL) -> str:
    model_id = MODELS.get(model, MODELS[DEFAULT_MODEL])
    print(f"\n→ Task: {task}")
    print(f"  Model: {model_id}")
    print(f"  Memory: {stats()}\n")

    learned = format_episodes(get_similar_episodes(task))
    context = format_context(retrieve(task, top_k=4))
    requirements = _read_requirements()

    user_message = f"""Task: {task}
{requirements}
{learned}

## Relevant code from the index:
{context}
"""

    messages = [{
        "role": "user",
        "content": [{
            "type": "text",
            "text": user_message,
            "cache_control": {"type": "ephemeral"},
        }],
    }]
    files_changed: list[str] = []
    last_test_result = ""
    final_text = ""

    for turn in range(MAX_TURNS):
        response = client.messages.create(
            model=model_id,
            max_tokens=4096,
            system=[{
                "type": "text",
                "text": SYSTEM_PROMPT,
                "cache_control": {"type": "ephemeral"},
            }],
            tools=TOOLS,
            messages=messages,
        )

        # Collect any text the model emitted this turn
        turn_text = "".join(
            b.text for b in response.content
            if getattr(b, "type", None) == "text"
        )
        if turn_text:
            final_text = turn_text

        # Natural finish
        if response.stop_reason == "end_turn":
            print(f"\nAgent:\n{final_text}\n")
            break

        # Hit max_tokens mid-response — stop rather than loop
        if response.stop_reason == "max_tokens":
            print(f"\n[Stopped: response hit max_tokens. Partial output:]\n{final_text}\n")
            break

        # Collect tool calls
        tool_uses = [b for b in response.content if getattr(b, "type", None) == "tool_use"]

        # No tool calls and no end_turn — model is stuck. Bail out.
        if not tool_uses:
            print(f"\n[Stopped: no tool calls and no end_turn (stop_reason={response.stop_reason})]\n{final_text}\n")
            break

        # Append assistant turn and tool results
        messages.append({"role": "assistant", "content": response.content})

        tool_results = []
        for block in tool_uses:
            print(f"  → {block.name}({list(block.input.keys())})")
            result = execute_tool(block.name, block.input, auto_confirm=auto_confirm)
            if block.name == "write_file" and "Written" in str(result):
                files_changed.append(block.input.get("path", ""))
            if block.name == "run_command":
                last_test_result = str(result)[:500]
            tool_results.append({
                "type": "tool_result",
                "tool_use_id": block.id,
                "content": str(result)[:4000] or "(empty)",
            })

        messages.append({"role": "user", "content": tool_results})
    else:
        print(f"\n[Stopped: reached MAX_TURNS={MAX_TURNS}. Last output:]\n{final_text}\n")

    # Log episode
    episode_id = log_episode(
        task=task,
        output=final_text or "(no output)",
        files_changed=files_changed,
        test_result=last_test_result,
    )

    if not auto_confirm:
        accepted = input("\nAccept this output for future learning? (y/N): ").strip().lower() == "y"
        mark_accepted(episode_id, accepted)
        if accepted:
            print("Logged as accepted.")

    return final_text
