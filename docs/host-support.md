# Host support

Which chat hosts can show the view, and what they let it do. Checked by hand, because hosts change without notice.

| | MCP Inspector | Claude Desktop |
|---|---|---|
| Date | 2026-12-29 | 2026-12-29 |
| Host version | 2.21.0 | 20.3155.2.0. Calls itself "Claude 1.0.0" to the view and "local-agent-mode-offdiagonal 1.0.0" to the server |
| Operating system | Linux, Chrome | Windows 11 |
| Connected through | command line | `claude_desktop_config.json` (location below) |
| Protocol version | 2025-11-25 (its default) | 2025-11-25, not the current 2026-07-28 |
| View shows "connected" | yes | yes |
| Button saves a selection | yes | yes, 122 rows and 9 errors |
| Agent reports the row count | has no agent | yes, the same numbers |
| Context updates | no | yes. The view reported "The agent's context was updated" |
| Posting messages | yes, though it doesn't declare it | yes, "Ask about it" started a new agent turn |
| Fullscreen | yes | yes, as a side panel. The view seems to reload and forget the selection |
| Elicitation | not checked | not declared, so `save_failure_mode` fell back to "proposed" as designed |

**Declared and working are different things.** Press each button to find out what works.

**Where Claude Desktop keeps its config.** The packaged Windows app checked here reads `C:\Users\<user>\AppData\Local\Claude-Data\claude_pzs8sxrjxfjjc\claude_desktop_config.json`, not `%APPDATA%\Claude`. Quit the app from the system tray and reopen it after a change. Closing the window is not enough.

**Selections and reloads in Claude Desktop.** Each press of the button saves a new selection (`sel_1`, then `sel_2`). The view seems to reload when it moves to the side panel and forgets the selection, although the server still has it. Since version 0.3 the view loads the newest selection from the server. The zoom is kept only by a host that offers saved view state, which Claude Desktop does not.

## Which apps should show the map

The [list of the Model Context Protocol](https://modelcontextprotocol.io/extensions/client-matrix), read on 31 December 2026, names these chat apps as able to show views such as the map: Claude (web and desktop), ChatGPT, VS Code with GitHub Copilot, Microsoft 365 Copilot, Cursor, Goose and Glean, and Kiro and Cherry Studio in part. **Only Claude Desktop was tried with Offdiagonal.** Offdiagonal runs on your computer, so an app also has to be able to start local servers. An app that runs only on the web can't use it.

Claude Code can't show views. The analysis works there without the map.

## Tasks

With [tasks](https://modelcontextprotocol.io/extensions/tasks/overview), a chat app waits for a slow tool by itself, and the agent doesn't have to ask about the run again and again. Offdiagonal offers this for `load_predictions`, but only to an app that declares it with the newest protocol (2026-07-28). Every other app gets the run ID at once, as before.

The same list, read on 31 December 2026, names Claude on the web, Claude Code, Kiro, Glean, MCPJam and MCP Inspector for tasks, among others. **It doesn't name Claude Desktop**, which also used the older protocol when we checked. The Python SDK (2.4.1, the newest version that day) has no tasks yet, so `server/tasks.py` holds the server's side of them. None of these apps was tried with it, only the test client in `tests/tasks_client.py`.

## The desktop extension

| | Windows 11 | macOS, Apple processor | Linux |
|---|---|---|---|
| Date | not tried yet | not tried yet | 2026-12-31 |
| Installed by dragging the file in | | | no, started by a script the way the extension's settings say |
| First start works, or needs a second try | | | works, in 5 seconds on a very fast connection |
| Demo data loads and the map opens | | | loads. The map wasn't opened |
| A file from a picked folder loads | | | yes |
| A file from another folder is refused | | | yes |
| Turning off example rows works | | | yes |

The Linux column used uv 0.9.7, the version that Claude Desktop was [reported](https://github.com/anthropics/claude-code/issues/101708) to bring along in October 2026. A Mac with an Intel processor and Windows on ARM can't run it, because numba (Intel Macs) and PyArrow (Windows on ARM) have no ready-made packages for them.

## What this means for the build

1. The map renders in Claude Desktop, which was the main risk in issue 02. Its checks are complete, so M1 can start.
2. Claude Desktop declares no elicitation, so confirming a failure mode must never depend on it. The fallback to "proposed" works and must stay.
3. Claude Desktop speaks the older protocol version. Test both versions, and avoid features that exist only in the newest.

## How to check a host

Run `uv run offdiagonal demo` once first, so there is a run to open. The table above was filled in with the made-up data of issue 02, so its numbers differ.

1. Ask: "Open the error map". The agent should call `get_run` and then `open_error_map`, and the map should appear with a line such as "1,501 rows, 210 errors (14.0%)".
2. Press **Open map**. The map should fill the larger view, with a row of controls above it. If the view loads again in the new place, the map should come back by itself, and the controls should still be there.
3. Scroll to zoom, drag to move, and press **Reset**. Switch the app between light and dark.
4. Choose **Lasso** and draw around a group of points. The shape should stay on the map, with the number of rows and errors beside it. Zoom, and check that the shape stays around the same points.
5. Ask: "What did I just select?" The agent should report the same numbers.
6. Click a point without drawing, then press **Ask about these**. The agent should start answering about that cluster.
7. Ask: "Save a failure mode called Short tickets". A host with elicitation shows a form. Without it, the status is "proposed", and the large map lists it within a few seconds. Press **Confirm** there.
8. Ask: "Select the largest cluster without the map and describe it". The agent should call `select_rows`.
9. Ask: "Open the error map again". The older map should fade and say that a newer one is open.
10. Close the chat and open it again. The newest map should show your last selection.
11. Ask: "Report the host" for the protocol version.
