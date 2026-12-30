# Changelog

Versions follow [semantic versioning](https://semver.org/). Before 1.0, a minor version may change how things work.

## Unreleased

- Code to load and check CSV, JSONL and Parquet files. It isn't connected to the chat yet.

## 0.1.0 (not released yet)

The first version that shows the main idea: circle errors on a map, and the agent knows which ones you mean. It works with made-up demo data only.

### Added

- `offdiagonal demo` builds a run from 3,000 made-up support tickets with known error patterns. It works offline.
- `offdiagonal serve` runs the MCP server for a chat app.
- An error map in the chat, with zoom, pan, colours by label, and light and dark themes.
- A lasso, and a click to select the nearest cluster. The server counts every row inside the shape, including rows the map doesn't draw.
- The agent is told what you selected. **Ask about these** posts the question for you.
- `describe_selection` gives the agent error rates inside and outside the selection, the labels that get confused, and up to 20 shortened example rows.
- `OFFDIAGONAL_SHARE_TEXT=false` keeps the example rows from the agent.
- On Windows, runs are saved in `.offdiagonal` in your user folder. Claude Desktop can give programs a private copy of `AppData`, which hid runs built in a terminal.
- Half of the rows are held back from the map and from the agent's descriptions, ready for the held-out test.

### Not there yet

- You can't load your own file.
- Explanations can't be tested on the held-out rows, so treat what the agent says as a guess.
- Failure modes can't be saved.
