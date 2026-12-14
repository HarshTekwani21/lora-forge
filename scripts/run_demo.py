"""Run the demo via the package CLI (equivalent to: python -m lora_forge demo)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lora_forge.cli import main

if __name__ == "__main__":
    sys.argv = [sys.argv[0], "demo"]
    main()
