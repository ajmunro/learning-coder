#!/bin/bash
set -e

echo "Setting up learning-coder on macOS..."

# Check Python 3.10+
if ! command -v python3 &> /dev/null; then
    echo "Python 3 not found. Install via: brew install python@3.12"
    exit 1
fi

PYTHON_VERSION=$(python3 -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')
echo "Found Python $PYTHON_VERSION"

# Check Xcode Command Line Tools
if ! xcode-select -p &> /dev/null; then
    echo "Installing Xcode Command Line Tools..."
    xcode-select --install
    echo "Please re-run this script after Xcode tools finish installing."
    exit 0
fi

# Create venv
if [ ! -d "venv" ]; then
    echo "Creating virtual environment..."
    python3 -m venv venv
fi

# Activate and install
echo "Installing dependencies..."
source venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

# Copy env file
if [ ! -f ".env" ]; then
    cp .env.example .env
    echo ""
    echo "Created .env file. Please edit it and add your API keys:"
    echo "  - ANTHROPIC_API_KEY (https://console.anthropic.com/settings/keys)"
    echo "  - VOYAGE_API_KEY (https://dash.voyageai.com/)"
fi

echo ""
echo "Setup complete. Next steps:"
echo "  1. Edit .env with your API keys"
echo "  2. source venv/bin/activate"
echo "  3. python -m src.indexer /path/to/your/codebase"
echo "  4. python -m src.cli 'your first task'"
