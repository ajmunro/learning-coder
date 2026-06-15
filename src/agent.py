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

MODEL = "claude-haiku-4-5"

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

When learned patterns from past accepted tasks are provided, follow those conventions closely — they reflect this team's preferences."""


def _read_requirements() -> str:
    """Load REQUIREMENTS.md from the target codebase if present."""
    target = Path(os.environ.get("TARGET_CODEBASE", "."))
    req_path = target / "REQUIREMENTS.md"
    if req_path.exists():
        return f"\n## Project requirements (from REQUIREMENTS.md):\n{req_path.read_text()}\n"
    return ""


def run_agent(task: str, auto_confirm: bool = False) -> str:
    """Run the agent on a task. Returns the final response."""
    print(f"\n→ Task: {task}")
    print(f"  Memory: {stats()}\n")

    # Build initial context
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
        }]
    }]
    files_changed: list[str] = []
    last_test_result = ""

    # The agentic loop
    while True:
        response = client.messages.create(
            model=MODEL,
            max_tokens=4096,
            system=[
                {
                    "type": "text",
                    "text": SYSTEM_PROMPT,
                    "cache_control": {"type": "ephemeral"},
                }
            ],
            tools=TOOLS,  # tools are auto-cached when system is
            messages=messages,
        )

        if response.stop_reason == "end_turn":
            final_text = "".join(
                b.text for b in response.content if hasattr(b, "text") and b.type == "text"
            )
            print(f"\nAgent:\n{final_text}\n")
            break

        # Append assistant's tool calls to history
        messages.append({"role": "assistant", "content": response.content})

        # Execute each tool call
        tool_results = []
        for block in response.content:
            if block.type == "tool_use":
                print(f"  → {block.name}({list(block.input.keys())})")
                result = execute_tool(block.name, block.input, auto_confirm=auto_confirm)
                if block.name == "write_file" and "Written" in result:
                    files_changed.append(block.input.get("path", ""))
                if block.name == "run_command":
                    last_test_result = result[:500]
                tool_results.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": str(result)[:4000],
                    }
                )

        messages.append({"role": "user", "content": tool_results})

    # Log the episode
    episode_id = log_episode(
        task=task,
        output=final_text,
        files_changed=files_changed,
        test_result=last_test_result,
    )

    # Ask for feedback
    if not auto_confirm:
        accepted = input("\nAccept this output for future learning? (y/N): ").strip().lower() == "y"
        mark_accepted(episode_id, accepted)
        if accepted:
            print("Logged as accepted. Future similar tasks will reference this.")

    return final_text
