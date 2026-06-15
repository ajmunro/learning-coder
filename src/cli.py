"""Command-line interface for the coding agent."""
import argparse
import sys

from src.agent import run_agent
from src.memory import stats


def main():
    parser = argparse.ArgumentParser(
        prog="agent",
        description="A continuously-learning coding agent",
    )
    parser.add_argument("task", nargs="?", help="The task description")
    parser.add_argument("--file", help="Read task from a file")
    parser.add_argument(
        "--auto-confirm",
        action="store_true",
        help="Skip confirmation prompts (use in CI only)",
    )
    parser.add_argument(
        "--stats",
        action="store_true",
        help="Show memory stats and exit",
    )
    args = parser.parse_args()

    if args.stats:
        s = stats()
        print(f"Total episodes: {s['total']}")
        print(f"Accepted:       {s['accepted']}")
        return 0

    if args.file:
        with open(args.file) as f:
            task = f.read()
    elif args.task:
        task = args.task
    else:
        task = input("Task: ").strip()

    if not task:
        print("Error: empty task", file=sys.stderr)
        return 1

    run_agent(task, auto_confirm=args.auto_confirm)
    return 0


if __name__ == "__main__":
    sys.exit(main())
