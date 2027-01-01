# Changelog

Versions follow [semantic versioning](https://semver.org/). From 1.0 on, a change that breaks how you use Offdiagonal gets a new major version.

## 1.1.0 (not released yet)

Two versions of a model side by side, and classifiers of images.

### Added

- Compare two versions of a model: `compare_with` in `load_predictions`, the tool `compare_models`, and "change" as a colour on the map.
- `demo v2`, a newer model for the demo data with one thing fixed and one broken.
- Image classifiers: a column `image`, rules about brightness, sharpness and size, and small images beside the map.
- Texts can be grouped by meaning with a small language model. This is optional: see "Grouping by meaning" in the README. The default stays as it was, because the models found no more patterns in the benchmark.
- Chat apps that support MCP tasks can wait for `load_predictions` by themselves, and cancel it. All others work as before.
- `offdiagonal serve-demo` serves the made-up tickets on the web, for a public demo. It can't open files, keeps visitors apart, and deletes everything after two hours.

### Changed

- The demo run is built again, because a run belongs to the version that made it.

### Fixed

- Loading a file with 10,000 rows or more failed on Windows.

### Known limits

- Images were only tried with made-up pictures. Nearly identical ones, such as frames of a video, can land in both halves.

## 1.0.0 (not released yet)

Evidence, speed, safety and accessibility, and an installer.

### Added

- A desktop extension, `offdiagonal.mcpb`. It installs in Claude Desktop without a terminal, and has settings for the allowed folders and for example rows.
- `offdiagonal serve` accepts the allowed folders as arguments.
- `bench/recovery.py` measures how often real patterns are found. The README says where the method fails.
- `bench/speed.py` measures how long everything takes.
- A security policy, tests for each known threat, and weekly checks of the dependencies.
- A list of clusters beside the map, keyboard control of the map, and two-finger zoom.

### Changed

- The demo run is built again, because a run belongs to the version that made it.
- Large files are ready sooner: 50,000 rows took 56 seconds instead of 93 on a test machine with 4 cores.
- Label colours have better contrast, and colour-blind people can tell them apart.
- A selected cluster has a clearer outline, and narrow windows have a better layout.

### Fixed

- A file with one giant row could use up the memory of the server.
- Some invisible characters in a dataset still reached the agent.
- A rare word could appear in the name of a cluster.
- Columns with long names couldn't be used in rules under the name that was shown.
- The keyboard focus got lost after some buttons.

### Known limits

- No support for Macs with an Intel processor or for Windows on ARM, because libraries Offdiagonal needs don't exist for them.
- Not tested with a screen reader yet.

## 0.3.0 (not released yet)

The workflow from a first look to a report you can share.

### Added

- `save_failure_mode` keeps a pattern under a name. Two marks stay separate: whether you confirmed it, and whether the held-out rows support it. Anything not supported is marked as unverified.
- You confirm a failure mode in a form, if the chat app has one, or with **Confirm** on the large map. Until then it is a proposal.
- `select_rows` selects a cluster, or all rows that match a rule, without the map. The whole analysis works in a text-only client.
- `export_report` writes a Markdown report: the data, the method, every tested idea with its result, and the limits. Ideas that failed are listed too.
- A skill, `error-analysis`, teaches the workflow to agents that support skills over MCP. [What it changed](https://github.com/Bihandu-De-Silva/offdiagonal/blob/main/docs/skill-comparison.md) was measured.
- `offdiagonal runs list` and `offdiagonal runs rm <run_id>`.
- The map shows your newest selection again after a reload. The zoom comes back too, if the chat app can keep it.
- **Try again** when the map could not be loaded.

### Changed

- With several maps open in one chat, only the newest one works. The older ones say so.
- A map whose run was deleted says that the run no longer exists.
- `open_error_map` describes more in words, and says how to go on if the chat app can't show the map.
- Testing a selection that was made with a rule counts as testing that rule.
- The demo run is built again, because a run belongs to the version that made it.

### Not there yet

- Selecting a cluster on the map with the keyboard.
- An installer. For now, you build it from the source.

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
