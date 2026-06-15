"""Safety guardrails: diff-based file writes with confirmation."""
import difflib
from pathlib import Path


def safe_write_file(path: str, new_content: str, auto_confirm: bool = False) -> str:
    """Write a file after showing a diff and (optionally) asking for confirmation."""
    p = Path(path)
    old_content = p.read_text(errors="ignore") if p.exists() else ""

    if old_content == new_content:
        return f"No changes needed for {path}"

    diff = list(
        difflib.unified_diff(
            old_content.splitlines(keepends=True),
            new_content.splitlines(keepends=True),
            fromfile=f"a/{path}",
            tofile=f"b/{path}",
            n=3,
        )
    )

    print("\n" + "=" * 60)
    print(f"Proposed change to {path}:")
    print("=" * 60)
    print("".join(diff[:80]))
    if len(diff) > 80:
        print(f"... ({len(diff) - 80} more lines)")
    print("=" * 60)

    if not auto_confirm:
        confirm = input(f"Apply this change? (y/N): ").strip().lower()
        if confirm != "y":
            return f"Change to {path} cancelled by user"

    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(new_content)
    return f"Written: {path}"
