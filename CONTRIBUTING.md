# Contributing

Small, focused contributions are welcome. This project is deliberately kept
simple — please preserve that spirit.

## Development setup

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e .
pip install pytest ruff
```

## Before opening a pull request

- `python -m ruff check .` passes
- `python -m pytest -q` passes
- New or changed behavior has a test

## Style

- Line length: 100
- Match the existing module layout rather than introducing new abstractions
- One logical change per commit; messages in imperative form
