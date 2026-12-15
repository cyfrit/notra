# Contributing to Notra

Thank you for your interest in contributing to **Notra**!

## Development Setup

```bash
git clone https://github.com/cyfrit/notra.git
cd notra
uv venv
uv pip install --extra-index-url https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match -e ".[dev]"
```

## Running Tests & Linting

```bash
uv run ruff check notra tests examples
uv run pytest -v
```

## Guidelines

- Keep `notra` strictly focused on lightweight, standalone PyTorch inference.
- Every model architecture change must preserve `safetensors` checkpoint compatibility and pass all rollout and exporter tests.
- Exporters must consume `TranscriptionResult` (`notra/ir.py`) without coupling to PyTorch tensors or model internals.
- All code contributions are licensed under the [MIT License](LICENSE).
