# Offdiagonal

**Circle your model's mistakes. Your agent sees what you circled.**

Offdiagonal finds out *why* a text classifier gets things wrong, inside a chat with an AI agent:

1. **Circle.** Draw a lasso around a suspicious group on a map of the errors.
2. **Ask.** The agent knows exactly which rows you mean, and says what sets them apart.
3. **Test.** The explanation is checked on rows that neither of you has seen, because a group that looks bad may only be bad luck.

![The error map, with a lasso around a group in which 54.4% of the predictions are wrong, against 12.4% elsewhere](https://raw.githubusercontent.com/Bihandu-De-Silva/offdiagonal/main/docs/images/map.png)

*The large map with the demo data, shown in a test page.*

It runs on your computer as a [Model Context Protocol](https://modelcontextprotocol.io/) (MCP) server. [Install it](#install), or read [why the test matters](#why-the-held-out-test-matters) and [how often it finds real patterns](#how-well-are-real-patterns-found).

> **Version 1.1 is being released.** If the download below isn't there yet, [build it from the source](#other-ways-to-install).

## The problem

Suppose a classifier is 87% accurate. The remaining 13% often isn't random. It has patterns, such as "very short messages" or "tickets that quote another ticket". Finding them usually means scrolling through misclassified rows in a notebook.

An AI agent helps less than you might expect, for two reasons:

- **You can't point.** An agent can print 200 failures, but you have no easy way to say "these ones, here".
- **It is easy to be convinced.** An agent can write a plausible explanation for almost any group of rows, whether or not it is true.

Offdiagonal is designed around both. The name comes from the confusion matrix: correct predictions sit on the diagonal, and everything interesting is off it.

## Install

For the [Claude desktop app](https://claude.ai/download), without a terminal. You need Windows on an Intel or AMD processor, or a Mac with an Apple processor (M1 or newer).

1. Download [offdiagonal.mcpb](https://github.com/Bihandu-De-Silva/offdiagonal/releases/latest/download/offdiagonal.mcpb).
2. In Claude, open **Settings > Extensions** and drag the file onto the page. Select **Install** and confirm.
3. Optional: under **Folders with your predictions**, pick a folder with your own files. The demo works without one.
4. Start a new chat and ask: "Load the demo data and open its error map."

The first start downloads about 200 MB and can take a few minutes. If the extension is shown as failed after that, turn it off and on again.

**Then try it:**

1. When the map is ready, press **Open map** and draw around a group with many solid dots. Those are the errors.
2. Press **Ask about these**, or type your own question.
3. Ask: "Test your best explanation on the held-out rows."
4. If it holds up, ask: "Save it as a failure mode." Then press **Confirm** beside the map.
5. Ask: "Export a report."

In a chat app that can't show the map, such as a terminal, ask the agent to pick a cluster or to select rows by a rule. Everything else works the same, but a failure mode can only be confirmed there if the app can show a form.

You don't need a mouse: pick a cluster with the keyboard, in the list beside the map. The colours are chosen to stay apart for colour-blind people.

### Other ways to install

**In any MCP app, with [uv](https://docs.astral.sh/uv/getting-started/installation/).** Add this to the app's MCP settings. In Claude Desktop they are under **Settings > Developer > Edit Config**.

```json
{
  "mcpServers": {
    "offdiagonal": {
      "command": "uvx",
      "args": ["offdiagonal", "serve"]
    }
  }
}
```

Then quit the app completely and open it again. On Windows, quit it from the icon near the clock, because closing the window is not enough.

**From the source.** You also need [Git](https://git-scm.com/) and [Node.js](https://nodejs.org/) 24.15 or newer in the 24 series.

```
git clone https://github.com/Bihandu-De-Silva/offdiagonal.git
cd offdiagonal
uv sync
cd view
npm ci
npm run build
cd ..
uv run offdiagonal demo
```

The last command is a test, and prepares the demo data. In the settings above, use `"command": "uv"` and `"args": ["run", "--directory", "/full/path/to/offdiagonal", "offdiagonal", "serve"]`. On Windows, write each `\` in a path as `\\`.

[docs/host-support.md](https://github.com/Bihandu-De-Silva/offdiagonal/blob/main/docs/host-support.md) lists which apps can show the map, and what was tried in them.

## Your own files

A file needs one row per text, with the text, the correct label and the predicted label. CSV, JSONL and Parquet work, up to 50,000 rows and 200 MB. No row may be longer than 10 million characters.

**1. Allow a folder.** The server opens no file outside the folders you list, whatever the agent asks for. It's best to allow a folder that holds only prediction files.

- *With the extension:* open its settings under **Settings > Extensions** and pick the folder under **Folders with your predictions**.
- *Otherwise:* add `OFFDIAGONAL_ROOTS` with the full path of the folder, next to `"args"`:

```json
"env": { "OFFDIAGONAL_ROOTS": "/full/path/to/my/predictions" }
```

On Windows, write each `\` as `\\`, such as `"D:\\predictions"`. For more than one folder, put `;` between them on Windows and `:` elsewhere. Then quit the chat app completely and open it again.

**2. Ask for it.** For example: "Load predictions.csv and show me its error map." If your columns have other names than `text`, `y_true` and `y_pred`, the agent is told which columns there are and suggests which is which. An `id` and a `confidence` from 0 to 1 are used if they exist, and other columns are kept.

**3. Wait for the map.** Opening the map early shows the progress. On a test machine with 4 cores, 10,000 rows took 18 seconds and 50,000 rows about a minute. The first file takes about a minute and a half longer. You can keep chatting, and one file is prepared at a time.

Loading the same file again brings back the same run.

The [walkthrough](https://github.com/Bihandu-De-Silva/offdiagonal/blob/main/docs/walkthrough.md) does all of this with a real public dataset. Three ideas about a banking classifier are tested there, and one of them doesn't hold up.

**Compare two versions of a model.** Ask: "Load new.csv as the newer version of this run, and tell me what changed." Both files need the same rows. The agent then says which failure modes got better or worse, judged on held-out rows, and the map can show what was fixed and what broke. To try it without files: "Load the demo, then load `demo v2` as its newer version, and compare them."

**Images.** A file can have a column `image` with the path of each picture instead of `text`. The pictures must be in a folder you allowed. The map puts pictures together that look alike in colour and layout; it doesn't know what they show. Rules can use size, brightness, contrast, saturation and sharpness. So far this was only tried with made-up pictures.

These settings go into `"env"` as well. The extension has only the folders and whether the agent may read example rows.

| Setting | Meaning | Default |
|---|---|---|
| `OFFDIAGONAL_ROOTS` | Folders the server may open files in | none, so only the demo loads |
| `OFFDIAGONAL_SHARE_TEXT` | `false` keeps example rows and images from the agent | `true` |
| `OFFDIAGONAL_MAX_ROWS` | Most rows in a file | 50,000 |
| `OFFDIAGONAL_MAX_IMAGES` | Most images in a file | 10,000 |
| `OFFDIAGONAL_MAX_MB` | Largest file, in MB | 200 |
| `OFFDIAGONAL_WORKER_TIMEOUT` | Minutes a run may take | 15 |
| `OFFDIAGONAL_EMBEDDER` | How texts are grouped: `tfidf`, `blink-8M` or `blink-multilingual-64M` | `tfidf` |

### Grouping by meaning

The map puts texts with similar wording together. If people say the same thing in very different words, a small language model can group them a little better. It is optional, needs one download, and doesn't work with the desktop extension:

```
uvx --from "offdiagonal[semantic]" offdiagonal get-model blink-8M
```

From the source, it is `uv run offdiagonal get-model blink-8M`. Then change the app's settings to `"args": ["--from", "offdiagonal[semantic]", "offdiagonal", "serve"]`, add `"OFFDIAGONAL_EMBEDDER": "blink-8M"` to `"env"`, and load your file again. `blink-8M` is for English (32 MB), `blink-multilingual-64M` for more than 100 languages (268 MB). If the download stops at a firewall, set `HF_HUB_DISABLE_XET=1` and try again.

Don't expect much. On requests written by people, `blink-8M` gave 70% of the topics a cluster of their own, against 65% by wording. In our benchmark it found no more patterns. That is why it isn't the default.

## If something doesn't work

- *The extension can't be installed:* some versions of Claude Desktop had trouble with extension files. Update the app, or use the settings for `uvx` above.
- *The extension fails to start:* it may still be downloading. Wait a few minutes, then turn it off and on again. On a Mac with an Intel processor, or Windows on ARM, it can't run, because libraries it needs don't exist for them.
- *The server doesn't start:* the app may not find `uv` or `uvx`. Use its full path, which `where uvx` (Windows) or `which uvx` (macOS) prints.
- *"PATH_NOT_ALLOWED":* the file isn't in a folder you allowed, or the chat app wasn't restarted after you changed that.
- *A run failed or was interrupted:* the message names the run's `worker.log`. Load the file again to retry.
- *It says there are no runs:* ask it to load the demo data. If you made a run in a terminal, compare the folder it prints with what you expect. The chat app and your terminal may be using different data folders. Set `OFFDIAGONAL_HOME` to the same folder in both. In the config, that is `"env": { "OFFDIAGONAL_HOME": "/full/path/to/a/folder" }` next to `"args"`.
- *The map says it has not been built:* repeat the `npm` commands, then restart the chat app.

## How it works

1. **Load** a file of predictions: the text, the correct label and the predicted label.
2. **Look** at a map of the errors in the chat, where similar texts sit close together.
3. **Circle** a group that looks suspicious.
4. **Ask** the agent what the group has in common. It receives a reference to exactly the group you circled.
5. **Test** the explanation. The agent writes it as a precise rule, such as "five words or fewer", and the rule is checked on held-out rows. A rule can use the text, its length and layout, one of the two labels, or any extra column in your file.
6. **Save** the pattern as a named failure mode if it holds up. Only you can confirm it. One that the held-out rows don't support is marked as unverified, whoever confirmed it.
7. **Export** a Markdown report for people who weren't in the chat. It lists every idea that was tested, also the ones that failed.

The agent gets this workflow as a [skill](https://github.com/Bihandu-De-Silva/offdiagonal/blob/main/src/offdiagonal/skills/error-analysis/SKILL.md) if the chat app supports skills over MCP, and as short instructions otherwise. In [a small comparison](https://github.com/Bihandu-De-Silva/offdiagonal/blob/main/docs/skill-comparison.md) with 5 runs each, the agent tested its ideas before claiming them both with and without the skill.

## Why the held-out test matters

If you spot a cluster because it looks bad and then test it on the same rows, the test is circular. In any dataset some region looks worst by chance alone.

We measured this on 10,000 made-up datasets where every error was pure chance, so there was no pattern to find:

![Bar chart: 60.1% false alarms on the same rows, 3.5% on held-out rows](https://raw.githubusercontent.com/Bihandu-De-Silva/offdiagonal/main/bench/results/null_simulation.svg)

| Tested on | False alarms |
|---|---|
| The same rows it was spotted in | 60.1% |
| Held-out rows | 3.5% |

The first number depends on how many places you choose from (25 here). The second stays under the 5% that the test allows. Run it yourself with `uv run python bench/null_simulation.py`.

Offdiagonal therefore splits every file in two:

| Half | Used for |
|---|---|
| **Explore** | The map, the example rows and the agent's descriptions |
| **Confirm** | Testing explanations, and nothing else |

Each test asks whether rows matching the rule are wrong more often than the other rows in the confirm half. It uses Fisher's exact test and reports the size of the difference as well as a verdict. Every distinct idea is counted, and the bar rises as you try more of them (a Holm correction), so testing twenty ideas until one passes doesn't work. Repeating a rule, also in other words, counts once.

### What a result will and won't tell you

- A supported rule shows an **association**, not a cause.
- "Not supported" doesn't mean "disproved". Small groups are hard to confirm, and splitting the file leaves fewer rows on each side.
- A verdict needs at least 20 matching held-out rows. Below that, the answer is "too few rows", whatever the numbers look like.
- Every row counts as a separate piece of evidence. If one text occurs many times in your file, a result looks surer than it is.
- The count of ideas belongs to one loaded file. The same data in a changed file, or loaded with other settings, starts again from zero.
- Asking many related questions of the same held-out rows slowly wears them out, even with the correction.
- The split protects against fooling yourself. It is not a lock: an agent that can open your files some other way could read the held-out rows.
- A rule can't use a column that lines up exactly with right and wrong, such as `is_correct`, or both labels at once. A column that gives errors away only partly, such as a loss, is not noticed, and a rule on it proves nothing.
- Distances on the map are approximate, because many dimensions are squeezed into two.

### How well are real patterns found?

We made 6,800 datasets of 3,000 support tickets in which we decided what goes wrong. Ordinary tickets were wrong 10% of the time. One kind of ticket was wrong more often, and four other kinds only looked suspicious.

**If you already have the right idea**, this is how often the held-out rows support it:

| Tickets of that kind | 15% wrong | 20% wrong | 30% wrong | 45% wrong |
|---|---|---|---|---|
| 30 | 0% | 0% | 3% | 5% |
| 60 | 5% | 20% | 61% | 98% |
| 120 | 10% | 36% | 92% | 100% |
| 240 | 22% | 70% | 100% | 100% |

**If you don't**, the map has to lead you there. A simple automatic search, which takes the three worst-looking clusters, did this with 120 tickets that were wrong 45% of the time:

| Pattern | Found |
|---|---|
| Pasted error logs | 100% |
| Phone call transcripts | 100% |
| Tickets that quote an older ticket | 17% |
| Very short tickets | 2% |

**So it fails in three ways:**

- **Small patterns.** Only about half of the rows are held out, and a verdict needs 20 of them. A pattern with fewer than about 60 rows in the file will usually be missed.
- **Weak patterns.** Something that is wrong 15% of the time instead of 10% is mostly missed, even with 240 rows.
- **Patterns that aren't about wording.** The map puts texts with similar words together. A pattern in length or layout is spread over many clusters, so you have to think of it yourself. Once you do, testing it works as well as for the others.

False alarms stayed rare: a wrong idea was supported in about 1% of the datasets. A person or an agent may find more or less than the automatic search, and real texts are messier than these. Run it yourself with `uv run python bench/recovery.py`.

## Architecture

MCP is the standard way to give an AI agent tools. This is the design:

```mermaid
flowchart LR
  You(["You"])
  subgraph Chat["Chat app that supports MCP"]
    Agent["AI agent"]
    View["Error map<br/>(TypeScript, sandboxed)"]
  end
  subgraph Local["Your computer"]
    Server["Offdiagonal server<br/>(Python)"]
    Data[("Runs, selections<br/>and test results")]
  end

  You -->|lasso| View
  You -->|questions| Agent
  View -->|shape you drew| Server
  View -->|"what was selected"| Agent
  Agent -->|tool calls| Server
  Server --> Data
```

- **The analysis is in Python**, separate from the MCP code, so it can be tested on its own.
- **The map is in TypeScript** and runs in the chat app's sandbox. It sends only the shape you drew, and the server decides which rows are inside.
- **Rules are a small, fixed format**, not code. The server never runs code written by an agent.

## Privacy

Read this before you load sensitive text.

**"Local" describes where the analysis runs. It does not mean your data stays on your computer.** Any row the agent reads goes to the AI model's provider as part of the chat, and previews on the map may pass through the chat app's systems.

| Goes to the model's provider | Stays on your computer |
|---|---|
| Example rows from the explore half: shortened text and both labels | The text and labels of every held-out row |
| Column names, labels, and the distinctive words of a group | The original file |
| Counts, error rates and test results, also of the held-out half | Logs, which hold no text |

What limits this:

- The agent gets at most 20 example rows per question, 8 unless it asks for more, each cut to 300 characters.
- Small copies of example images go to the model's provider too, at most 20 per question. They hold no camera notes, but they show what the picture shows.
- Setting `OFFDIAGONAL_SHARE_TEXT` to `false` holds back the example rows, also in reports. The agent still sees numbers, labels and the names of the clusters, which are made of words from your texts.
- The server only opens files in folders you have allowed. It looks up where a link really leads first.
- Its logs hold no text from your data and no full paths.
- There is no telemetry.

Runs are saved on your computer: on Windows in `.offdiagonal` in your user folder, elsewhere in your system's usual folder for program data. `OFFDIAGONAL_HOME` changes that. A run holds its own copy of your rows. `offdiagonal runs list` shows the runs, and `offdiagonal runs rm <run_id>` deletes one for good. Without a terminal, delete the whole folder to remove everything. Removing the extension doesn't delete it.

A report is saved in the folder of its run. It contains up to three example rows for each supported idea, unless `OFFDIAGONAL_SHARE_TEXT` is `false`. Read it before you share it.

Two risks remain. The working copy of the data on your disk is not encrypted. And text in a dataset can contain instructions aimed at the agent (prompt injection). The design reduces that risk but can't remove it. [SECURITY.md](https://github.com/Bihandu-De-Silva/offdiagonal/blob/main/SECURITY.md) says what is left, what you can do about it, and how to report a problem.

## Scope

Version 1.1 is for **single-label classification of texts or images**, with predictions in CSV, JSONL or Parquet files of up to 50,000 rows. It won't train models, edit your dataset or relabel anything.

## Roadmap

| Stage | What it adds | State |
|---|---|---|
| Foundations | Project setup, automated checks, proof that a map view can appear in a real chat app | Done |
| v0.1 | Demo data, the map, and a lasso the agent can see | Built, not released |
| v0.2 | Your own files, and explanations tested on held-out rows | Built, not released |
| v0.3 | Saved failure modes, a report you can share, and use without the map | Built, not released |
| v1.0 | Benchmarks, accessibility, a security review and an extension that installs without a terminal | Built, not released |
| v1.1 | Comparing two versions of a model, image classifiers, optional grouping by meaning, and MCP tasks | Built, not released |
| Public demo | Trying it without installing anything | The code is ready, see [docs/hosting.md](https://github.com/Bihandu-De-Silva/offdiagonal/blob/main/docs/hosting.md). It isn't online |

Progress is tracked in the [issues](https://github.com/Bihandu-De-Silva/offdiagonal/issues).

## Related tools

Each part of this exists somewhere already:

- [Embedding Atlas](https://github.com/apple/embedding-atlas) draws large interactive embedding maps in a browser. Over MCP, an agent can query the data and read the outline of your lasso.
- [FiftyOne](https://github.com/voxel51/fiftyone) is a mature tool for exploring datasets and evaluating models, focused on computer vision. It has embedding plots with lasso selection and an [MCP server](https://github.com/voxel51/fiftyone-mcp-server). An agent outside its app could not see the lasso when this was checked in December 2026.
- The [DepMap portal](https://depmap.org/portal/) for cancer data has a plot inside the chat, where you lasso points and send their names to the assistant.
- [Janus](https://arxiv.org/abs/2606.09046) is a research method that checks error patterns of language models on held-out data.
- [Domino](https://arxiv.org/abs/2203.14960) is a research method that finds groups of errors automatically.

So lassos, embedding maps, selections an agent can see and held-out checks are not new. Offdiagonal is about joining them for classifiers, mainly of text: what you circle becomes a rule, the rule is tested on rows neither you nor the agent has seen, and every attempt is counted. The test is the main point. No tool was found that does all of this, but the search was not exhaustive.

## Development

[From the source](#other-ways-to-install) sets up everything you need. Restart the chat app after each new build of the view, because the server reads it when it starts.

Check the Python package, from the repository root:

```
uv run ruff format --check
uv run ruff check
uv run pyright
uv run pytest
```

Check the map view:

```
cd view
npm ci
npm run lint
npm run typecheck
npm test
npm run build
npx playwright install chromium
npm run e2e
```

`npm run e2e` opens the built view in a small fake chat app, draws a lasso with a real browser, and checks the messages the view sends. On Linux it also compares each state of the view with a picture in `view/e2e/pictures`. After a change you meant to make, `npm run e2e -- --update-snapshots` takes new ones. The browser has to be installed only once.

The same checks run on every pull request, with Python on both Linux and Windows.

| Folder | Contents |
|---|---|
| `src/offdiagonal/core/` | Analysis code. It never imports MCP, and a test enforces this |
| `src/offdiagonal/server/` | The MCP server |
| `src/offdiagonal/skills/` | The workflow for agents |
| `view/` | The map that appears in the chat |
| `src/offdiagonal/worker.py` | The slow steps, in a process of their own: reading, splitting, embedding, the map and the groups |
| `bench/` | The false-alarm, recovery and speed measurements, and their results |
| `view/e2e/` | Browser tests, and the messages the view and the server agree on |
| `extension/` | The desktop extension. `uv run python extension/build.py` packs it into `dist/` |
| `deploy/` | The container image of the public demo |
| `examples/` | Makes the file for the walkthrough |
| `tests/` | Python tests |

## Licence

[MIT](https://github.com/Bihandu-De-Silva/offdiagonal/blob/main/LICENSE)

<!-- mcp-name: io.github.Bihandu-De-Silva/offdiagonal -->
