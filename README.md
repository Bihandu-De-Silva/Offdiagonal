# Offdiagonal

Circle your model's mistakes. Your agent sees what you circled.

Offdiagonal will put an interactive map of a text classifier's errors inside a chat. You draw a lasso around a suspicious group, the agent describes what sets it apart, and the explanation is tested on held-out rows that neither of you has seen.

**Status:** just started. The repository is set up, but nothing described above works yet. The design is in [docs/BUILD_SPEC.md](docs/BUILD_SPEC.md) and the plan is in [docs/ISSUES.md](docs/ISSUES.md).

## Development

You need [uv](https://docs.astral.sh/uv/) and [Node.js](https://nodejs.org/) 24. uv installs Python itself if you don't have it.

Check the Python package, from the repository root:

```
uv sync
uv run ruff format --check
uv run ruff check
uv run pyright
uv run pytest
```

Check the view:

```
cd view
npm ci
npm run lint
npm run typecheck
npm test
npm run build
```

CI runs the same commands on every pull request.

## Licence

[MIT](LICENSE)
