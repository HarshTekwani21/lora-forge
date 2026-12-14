"""Thin compatibility shim — real CLI lives in lora_forge/cli.py.
Canonical usage: `pip install -e .` then `lora-forge demo`, or `python -m lora_forge demo`.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lora_forge.cli import main

if __name__ == "__main__":
    main()
