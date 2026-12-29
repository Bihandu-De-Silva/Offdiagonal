# Offdiagonal
 
**Circle your model's mistakes. Your agent sees what you circled.**
 
Offdiagonal is a tool for finding out *why* a text classifier gets things wrong. It puts an interactive map of the classifier's errors inside a chat with an AI agent. You draw a lasso around a group that looks suspicious, the agent describes what sets it apart, and the explanation is then tested on rows that neither of you has seen.
 
The name comes from the confusion matrix. Correct predictions sit on the diagonal, and everything interesting is off it.
 
> **Status: early development.** You can build a demo run from made-up tickets and open its error map in a chat. The lasso, most agent tools and the held-out test are designed but not built yet, and you can't load your own file. See [Roadmap](#roadmap).
 
## The problem
 
Suppose a classifier is 87% accurate. The remaining 13% often isn't random. It has patterns, such as "very short messages" or "tickets that quote another ticket". Finding them usually means scrolling through misclassified rows in a notebook.
 
An AI agent helps less than you might expect, for two reasons:
 
- **You can't point.** An agent can print 200 failures, but you have no easy way to say "these ones, here".
- **It is easy to be convinced.** An agent can write a plausible explanation for almost any group of rows, whether or not it is true.
 
Offdiagonal is designed around both.
 
## How it will work
 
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
 
The current version only knows its own made-up demo data. This is how the finished tool is meant to behave, and it's worth knowing before you plan to use it on sensitive text.
 
**"Local" describes where the analysis runs. It does not mean your data stays on your computer.** Any row the agent reads goes to the AI model's provider as part of the chat, and previews on the map may pass through the chat app's systems.
 
The design limits this:
 
- The agent gets a small number of shortened example rows, not the whole file.
- A setting will hold back row text and share only statistics and distinctive words. Those words can still reveal something about the content.
- The server will only open files in folders you have allowed.
- There will be no telemetry.
 
Two risks remain. The working copy of your data on disk will not be encrypted. And text in a dataset can contain instructions aimed at the agent (prompt injection). The design reduces that risk but can't remove it.
 
## Scope
 
The first full version is for **single-label text classification**, with predictions in CSV, JSONL or Parquet files of up to 50,000 rows. It won't train models, edit your dataset or relabel anything.
 
## Roadmap
 
| Stage | What it adds | State |
|---|---|---|
| Foundations | Project setup, automated checks, proof that a map view can appear in a real chat app | In progress |
| v0.1 | Demo data, the map, and a lasso the agent can see | Planned |
| v0.2 | Your own files, and explanations tested on held-out rows | Planned |
| v0.3 | Saved failure modes and a report you can share | Planned |
| v1.0 | Benchmarks, accessibility, security review and an easy installer | Planned |
 
Progress is tracked in the [issues](https://github.com/Bihandu-De-Silva/offdiagonal/issues).
 
## Related tools
 
Several good tools cover parts of this already:
 
- [FiftyOne](https://github.com/voxel51/fiftyone) is a mature tool for exploring datasets and evaluating models, focused on computer vision. It has embedding plots with lasso selection, and an [MCP server](https://github.com/voxel51/fiftyone-mcp-server).
- [Embedding Atlas](https://github.com/apple/embedding-atlas) draws large interactive embedding maps, and lets agents query data and create charts over MCP.
- [Domino](https://arxiv.org/abs/2203.14960) is a research method that finds groups of errors automatically.
 
Lassos, embedding maps and MCP access are not new. Offdiagonal aims to combine three things: selecting inside the chat itself, a selection that the agent can see, and a held-out test that keeps count of every idea you try.
 
## Development
 
You need [uv](https://docs.astral.sh/uv/) and [Node.js](https://nodejs.org/) 24.15 or newer in the 24 series. uv installs Python itself if you don't have it.
 
```
git clone https://github.com/Bihandu-De-Silva/offdiagonal.git
cd offdiagonal
uv sync
uv run offdiagonal demo
```
 
`offdiagonal demo` makes 3,000 synthetic support tickets, splits them into the two halves, places them on a map and groups similar ones. It needs no internet connection. The first run can take a minute or two, because UMAP compiles itself; later ones take seconds. The result is saved on your computer.
 
To see the map, build the view, add `uv run --directory <this folder> offdiagonal serve` to a chat app that supports MCP Apps, and ask it to open the error map:
 
```
cd view
npm ci
npm run build
```
 
**Open map** shows it in a larger view. Scroll to zoom, drag to move, and press a label under the map to highlight its errors. Solid dots are errors and small rings are correct predictions.
 
Restart the chat app after each new build, because the server reads the view when it starts.
 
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
```
 
The same checks run on every pull request, with Python on both Linux and Windows.
 
| Folder | Contents |
|---|---|
| `src/offdiagonal/core/` | Analysis code. It never imports MCP, and a test enforces this |
| `src/offdiagonal/server/` | The MCP server |
| `view/` | The map that appears in the chat |
| `src/offdiagonal/worker.py` | The slow steps: splitting, embedding, the map and the groups |
| `tests/` | Python tests |
 
## Licence
 
[MIT](LICENSE)
