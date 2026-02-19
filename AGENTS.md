# Agent Instructions

## README Authority and Session Start
- At the beginning of every session, read `README.md` before taking action.
- Treat `README.md` as the latest authoritative description of the system.
- When implementation changes, update `README.md` in the same session so documentation does not drift from the codebase.

## Python Environment Policy
- Always use the local virtual environment at `.venv` for any Python-related work in this repository.
- Never run system/global `python`, `pip`, `pytest`, or Python-based CLIs directly.

## Required Invocation Style
- Use explicit venv binaries:
  - `.venv/bin/python`
  - `.venv/bin/pip`
  - `.venv/bin/pytest`
- If a tool is installed as a console script, run it from `.venv/bin/<tool>`.

## Before Running Python Commands
- If `.venv` does not exist, create it first with: `python3 -m venv .venv`.
- Install dependencies via `.venv/bin/pip`, not global `pip`.

## Scope
- This policy applies to all agent actions involving Python code execution, dependency installation, linting, testing, and scripting in this repo.
