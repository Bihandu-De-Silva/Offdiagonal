# Offdiagonal

**Circle your model's mistakes. Your agent sees what you circled.**

Offdiagonal is a tool for finding out *why* a text classifier gets things wrong. It puts an interactive map of the classifier's errors inside a chat with an AI agent. You draw a lasso around a group that looks suspicious and the agent describes what sets it apart. The next version will test that explanation on rows that neither of you has seen.

The name comes from the confusion matrix. Correct predictions sit on the diagonal, and everything interesting is off it.

![The error map, with a lasso around a group in which 54.4% of the predictions are wrong, against 12.4% elsewhere](docs/images/map.png)

*The large map with the demo data, shown in a test page.*

> **Status: early development.** Version 0.1 works with made-up demo data. You can circle errors on the map, and the agent knows which ones you mean. You can't load your own file or test an explanation on held-out rows yet. See [Roadmap](#roadmap).

## The problem

Suppose a classifier is 87% accurate. The remaining 13% often isn't random. It has patterns, such as "very short messages" or "tickets that quote another ticket". Finding them usually means scrolling through misclassified rows in a notebook.

An AI agent helps less than you might expect, for two reasons:

- **You can't point.** An agent can print 200 failures, but you have no easy way to say "these ones, here".
- **It is easy to be convinced.** An agent can write a plausible explanation for almost any group of rows, whether or not it is true.

Offdiagonal is designed around both.

## Quickstart

You need [uv](https://docs.astral.sh/uv/getting-started/installation/), [Node.js](https://nodejs.org/) 24.15 or newer in the 24 series, [Git](https://git-scm.com/), and a chat app that supports MCP Apps. These steps use Claude Desktop.

**1. Get the code and build it.** uv installs Python itself if you don't have it.

```
git clone https://github.com/Bihandu-De-Silva/offdiagonal.git
cd offdiagonal
uv sync
cd view
npm ci
npm run build
cd ..
```

**2. Make the demo run.** It needs no internet connection. The first time can take a minute or two, because a library compiles itself.

```
uv run offdiagonal demo
```

**3. Tell Claude Desktop about it.** Open **Settings > Developer > Edit Config** and add this to the file, with the full path of the folder you cloned. On Windows, write each `\` in the path as `\\`.

```json
{
  "mcpServers": {
    "offdiagonal": {
      "command": "uv",
      "args": ["run", "--directory", "/full/path/to/offdiagonal", "offdiagonal", "serve"]
    }
  }
}
```

**4. Quit Claude Desktop completely and open it again.** On Windows, quit it from the icon near the clock, because closing the window is not enough.

**5. Try it.**

1. Ask: "Open the error map of the demo run."
2. Press **Open map**, then draw around a group with many solid dots. Those are the errors.
3. Press **Ask about these**, or type your own question.

**If something doesn't work**

- *The server doesn't start:* Claude Desktop may not find `uv`. Replace `"uv"` with its full path, which `where uv` (Windows) or `which uv` (macOS) prints.
- *It says there are no runs:* run `uv run offdiagonal demo` again, and compare the folder it prints with what you expect. The chat app and your terminal may be using different data folders. Set `OFFDIAGONAL_HOME` to the same folder in both. In the config, that is `"env": { "OFFDIAGONAL_HOME": "/full/path/to/a/folder" }` next to `"args"`.
- *The map says it has not been built:* repeat the `npm` commands, then restart Claude Desktop.

[docs/host-support.md](docs/host-support.md) lists what was tried in which chat app.

## How it will work

Steps 2 to 4 work now, with demo data.

1. **Load** a file of predictions: the text, the correct label and the predicted label.
2. **Look** at a map of the errors in the chat, where similar texts sit close together.
3. **Circle** a group that looks suspicious.
4. **Ask** the agent what the group has in common. It receives a reference to exactly the group you circled.
5. **Test** the explanation. The agent writes it as a precise rule, such as "five words or fewer", and the rule is checked on held-out rows.
6. **Save** the pattern as a named failure mode if it holds up.

You will also be able to select groups from a list, for keyboard use and for chat apps that can't show the map.

## Why the held-out test matters

If you spot a cluster because it looks bad and then test it on the same rows, the test is circular. In any dataset some region looks worst by chance alone.

Offdiagonal will therefore split every file in two:

| Half | Used for |
|---|---|
| **Explore** | The map, the example rows and the agent's descriptions |
| **Confirm** | Testing explanations, and nothing else |

Each test asks whether rows matching the rule are wrong more often than the other rows in the confirm half. It uses Fisher's exact test and reports the size of the difference as well as a verdict. Every distinct idea is counted, and the bar rises as you try more of them (a Holm correction), so testing twenty ideas until one passes doesn't work.

### What a result will and won't tell you

- A supported rule shows an **association**, not a cause.
- "Not supported" doesn't mean "disproved". Small groups are hard to confirm, and splitting the file leaves fewer rows on each side.
- Asking many related questions of the same held-out rows slowly wears them out, even with the correction.
- The split protects against fooling yourself. It is not a lock: an agent that can open your files some other way could read the held-out rows.
- Distances on the map are approximate, because many dimensions are squeezed into two.

## Architecture

Offdiagonal is a local [Model Context Protocol](https://modelcontextprotocol.io/) (MCP) server, the standard way to give an AI agent tools. This is the planned design:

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

Version 0.1 only knows its own made-up demo data, so there is nothing private in it. It's worth knowing the following before you plan to use a later version on sensitive text.

**"Local" describes where the analysis runs. It does not mean your data stays on your computer.** Any row the agent reads goes to the AI model's provider as part of the chat, and previews on the map may pass through the chat app's systems.

What limits this today:

- The agent gets at most 20 example rows per question, 8 unless it asks for more, each cut to 300 characters.
- Setting `OFFDIAGONAL_SHARE_TEXT` to `false` holds back the example rows. The agent still sees numbers, labels and the names of the clusters, which are made of words from your texts.
- There is no telemetry.

Runs are saved on your computer: on Windows in `.offdiagonal` in your user folder, elsewhere in your system's usual folder for program data. `OFFDIAGONAL_HOME` changes that.

Planned for when you can load your own files: the server will only open files in folders you have allowed.

Two risks remain. The working copy of the data on your disk is not encrypted. And text in a dataset can contain instructions aimed at the agent (prompt injection). The design reduces that risk but can't remove it.

## Scope

The first full version is for **single-label text classification**, with predictions in CSV, JSONL or Parquet files of up to 50,000 rows. It won't train models, edit your dataset or relabel anything.

## Roadmap

| Stage | What it adds | State |
|---|---|---|
| Foundations | Project setup, automated checks, proof that a map view can appear in a real chat app | Done |
| v0.1 | Demo data, the map, and a lasso the agent can see | Built, not released |
| v0.2 | Your own files, and explanations tested on held-out rows | Planned |
| v0.3 | Saved failure modes and a report you can share | Planned |
| v1.0 | Benchmarks, accessibility, security review and an easy installer | Planned |

Progress is tracked in the [issues](https://github.com/Bihandu-De-Silva/offdiagonal/issues).

## Related tools

Each part of this exists somewhere already:

- [Embedding Atlas](https://github.com/apple/embedding-atlas) draws large interactive embedding maps in a browser. Over MCP, an agent can query the data and read the outline of your lasso.
- [FiftyOne](https://github.com/voxel51/fiftyone) is a mature tool for exploring datasets and evaluating models, focused on computer vision. It has embedding plots with lasso selection and an [MCP server](https://github.com/voxel51/fiftyone-mcp-server). An agent outside its app could not see the lasso when this was checked in December 2026.
- The [DepMap portal](https://depmap.org/portal/) for cancer data has a plot inside the chat, where you lasso points and send their names to the assistant.
- [Janus](https://arxiv.org/abs/2606.09046) is a research method that checks error patterns of language models on held-out data.
- [Domino](https://arxiv.org/abs/2203.14960) is a research method that finds groups of errors automatically.

So lassos, embedding maps, selections an agent can see and held-out checks are not new. Offdiagonal is about joining them for text classifiers: what you circle becomes a rule, the rule is tested on rows neither you nor the agent has seen, and every attempt is counted. The test is the main point, and it arrives in v0.2. No tool was found that does all of this, but the search was not exhaustive.

## Development

The [quickstart](#quickstart) sets up everything you need. Restart the chat app after each new build of the view, because the server reads it when it starts.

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

`npm run e2e` opens the built view in a small fake chat app, draws a lasso with a real browser, and checks the messages the view sends. The browser has to be installed only once.

The same checks run on every pull request, with Python on both Linux and Windows.

| Folder | Contents |
|---|---|
| `src/offdiagonal/core/` | Analysis code. It never imports MCP, and a test enforces this |
| `src/offdiagonal/server/` | The MCP server |
| `view/` | The map that appears in the chat |
| `src/offdiagonal/worker.py` | The slow steps: splitting, embedding, the map and the groups |
| `view/e2e/` | Browser tests, and the messages the view and the server agree on |
| `tests/` | Python tests |

## Licence

[MIT](LICENSE)
