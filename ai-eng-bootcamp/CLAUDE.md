# AI Engineering Bootcamp

Workspace for AI engineering bootcamp exercises and projects.

## Layout
- One directory per module or project (e.g. `01-prompting/`, `02-rag/`).
- Keep each project self-contained, with its own README and dependencies.

## Conventions
- Never commit secrets: keep API keys in `.env` (gitignored) and load them from the environment.
- Default to the latest Claude models (e.g. `claude-opus-5-5`, `claude-sonnet-5-5`) unless an exercise says otherwise.
- Prefer small, runnable examples; add a short note on how to run each one.

## Notes for Claude
- Explain the reasoning behind changes, since this is a learning project.
- Ask before adding heavy dependencies or frameworks.
