# Changelog

Versions follow [semantic versioning](https://semver.org/). Before 1.0, a minor version may change how things work.

## 0.2.0 (not released yet)

The first version whose answers you can check: load your own predictions, and test an explanation on rows that neither you nor the agent has seen.

### Added

- `test_hypothesis` tests an idea on held-out rows, either as a rule or as the shape you drew. It gives the error rates, a 95% interval, a verdict, and how many ideas were tested so far.
- Every different rule is counted once, and all results are corrected for the number of ideas tested (Fisher's exact test, Newcombe intervals and Holm's correction).
- A small rule language for stating an idea that can be tested. Rules are data and are never run as code.
- A rule can't use a column that gives away the errors, such as `is_correct`, or a copy of one label together with the other label.
- `describe_selection` says what sets a group apart: distinctive words, and differences in length, layout, labels and your own columns.
- A walkthrough with a real public dataset, in `docs/walkthrough.md`.
- A simulation in `bench/` that shows why ideas are tested on held-out rows.
- `load_predictions` loads your own CSV, JSONL or Parquet file from the chat. The path `demo` gives the made-up tickets.
- Only files in the folders you list in `OFFDIAGONAL_ROOTS` can be opened. Without that setting, only the demo loads.

### Changed

- The slow work runs in a process of its own, one run at a time, so the chat stays responsive. It carries on if the chat app is closed, where the system allows that.
- A run that is cut off is marked as interrupted, and one that takes over 15 minutes is stopped (`OFFDIAGONAL_WORKER_TIMEOUT`).
- The map shows the progress of a run that isn't ready, and then appears by itself.
- Loading the same file with the same settings again gives the same run.
- Logs no longer contain full paths, and each run has its own `worker.log`.
- The demo run is built again, because a run belongs to the version that made it.

### Not there yet

- Patterns that hold up can't be saved or exported.
- Without the map, you can't select a group.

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
