# Conventions for agents working on this repository

## Language
- Code in English: identifiers, comments, docstrings, error messages,
  program output and commit messages.
- Documentation in Italian: `README.md` and `docs/*.md`.

## Workflow
- Small steps; each step ends with a commit and a stop for code review.
- Verify against the official transformers oracle (`tools/reference.py`,
  `data/golden_*.safetensors`), not only against hand-written NumPy.
- Refactorings must keep every CLI output byte-identical.
- Python tools run in `tools/.venv` (see `tools/requirements.txt`).
