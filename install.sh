#!/bin/bash

echo "Installing Ordic dependencies..."
pip install -r requirements.txt

echo "Installing Ordic package..."
pip install -e .

echo "Running tests..."
python tests/test_ordic.py

if [ $? -eq 0 ]; then
    echo ""
    echo "========================================"
    echo "Installation complete!"
    echo "========================================"
    echo ""
    echo "To run the demo, execute:"
    echo "  python examples/demo.py"
    echo ""
else
    echo ""
    echo "Installation encountered errors."
    exit 1
fi
