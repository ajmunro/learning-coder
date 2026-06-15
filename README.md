# Learning Coder

A continuously-learning coding agent that indexes your codebase, takes actions via tools, and builds memory from accepted outputs.

## Architecture

```
Layer 1 — Context engine    indexer + file watcher + ChromaDB
Layer 2 — Agent core        Claude + tools (read/write/run/search)
Layer 3 — Learning loop     SQLite memory + episode retrieval
Layer 4 — Production        CLI + CI feedback + safety guardrails
```

## Quick start (macOS)

### Prerequisites

```bash
# 1. Install Homebrew if you don't have it
/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"

# 2. Install Python 3.12
brew install python@3.12

# 3. Install Xcode Command Line Tools (for C extensions)
xcode-select --install
```

### Setup

```bash
# Clone the repo
git clone https://github.com/YOUR_USERNAME/learning-coder.git
cd learning-coder

# Run the setup script
./scripts/setup.sh

# Add your API keys
cp .env.example .env
# Edit .env and add your ANTHROPIC_API_KEY and VOYAGE_API_KEY
```

### Get API keys

- **Anthropic**: https://console.anthropic.com/settings/keys
- **Voyage AI**: https://dash.voyageai.com/

### First run

```bash
# Activate the virtual environment
source venv/bin/activate

# Index your codebase (point this at the project you want the agent to learn)
python -m src.indexer /path/to/your/project

# Run the agent
python -m src.cli "add input validation to the user signup endpoint"

# In another terminal, start the file watcher to keep the index fresh
python -m src.watcher /path/to/your/project
```

## Project structure

```
learning-coder/
├── src/
│   ├── __init__.py
│   ├── indexer.py          # Build codebase embeddings
│   ├── watcher.py          # Auto-reindex on file save
│   ├── retriever.py        # Semantic code retrieval
│   ├── tools.py            # Agent tool definitions
│   ├── memory.py           # SQLite episode log
│   ├── episode_retriever.py # Find similar past tasks
│   ├── safe_tools.py       # Diff-based safe writes
│   ├── agent.py            # Core agent loop
│   └── cli.py              # Command-line interface
├── tests/
│   └── test_smoke.py
├── scripts/
│   └── setup.sh            # One-shot Mac setup
├── .github/workflows/
│   └── agent-feedback.yml  # CI feedback loop
├── REQUIREMENTS.md         # Living spec (agent reads this)
├── .env.example
├── .gitignore
├── pyproject.toml
└── README.md
```

## How the learning loop works

1. You run the agent on a task. It searches the codebase, makes changes, runs tests.
2. The agent asks you to accept or reject the output.
3. Accepted outputs are stored in `agent_memory.db`.
4. On the next similar task, the agent retrieves past accepted episodes and uses them as few-shot examples.
5. Over time, the agent reflects your team's conventions without any model retraining.

## License

MIT
