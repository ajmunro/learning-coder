"""Agent tools: read, write, run commands, search."""
import subprocess
from pathlib import Path

from src.retriever import retrieve, format_context
from src.safe_tools import safe_write_file

TOOLS = [
    {
        "name": "read_file",
        "description": "Read the full contents of a file.",
        "input_schema": {
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"],
        },
    },
    {
        "name": "write_file",
        "description": "Write content to a file. Shows a diff and requires confirmation.",
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "content": {"type": "string"},
            },
            "required": ["path", "content"],
        },
    },
    {
        "name": "run_command",
        "description": "Run a shell command (e.g. tests, linting). Output is captured and returned.",
        "input_schema": {
            "type": "object",
            "properties": {"command": {"type": "string"}},
            "required": ["command"],
        },
    },
    {
        "name": "search_codebase",
        "description": "Semantic search across the indexed codebase. Returns relevant code chunks.",
        "input_schema": {
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
        },
    },
]


def execute_tool(name: str, inputs: dict, auto_confirm: bool = False) -> str:
    """Dispatch a tool call to the right handler."""
    try:
        if name == "read_file":
            path = Path(inputs["path"])
            if not path.exists():
                return f"Error: {path} does not exist"
            return path.read_text(errors="ignore")

        elif name == "write_file":
            return safe_write_file(inputs["path"], inputs["content"], auto_confirm=auto_confirm)

        elif name == "run_command":
            result = subprocess.run(
                inputs["command"],
                shell=True,
                capture_output=True,
                text=True,
                timeout=60,
            )
            output = (result.stdout or "") + (result.stderr or "")
            return output or f"(no output, exit code {result.returncode})"

        elif name == "search_codebase":
            return format_context(retrieve(inputs["query"]))

        else:
            return f"Error: unknown tool {name}"

    except subprocess.TimeoutExpired:
        return "Error: command timed out after 60 seconds"
    except Exception as e:
        return f"Error: {type(e).__name__}: {e}"
