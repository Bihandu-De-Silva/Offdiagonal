# Offdiagonal: issues

42 issues in build order. Read with `BUILD_SPEC.md`. The first 37 take you to v1.0, and the rest are optional.

**If you only do part of this:** issues 01 to 16 give you v0.1, which already shows the main idea. Issues 17 to 27 make it trustworthy, which is what sets it apart.

## How to work

1. Do the issues in order. Each lists what it depends on.
2. One issue, one branch, one pull request.
3. An issue is finished when every "Done when" box is ticked, not when the code exists.
4. After each one, add three lines to `docs/learning-log.md`: what you learned, what surprised you, what you would do differently.

**Sizes** compare issues with each other: S is small, M is medium, L is large. If an L feels too big, split it.

**Every issue also needs:** tests for new behaviour, all checks passing, and the spec updated if the design changed.

## Adding these to GitHub

In Claude Code, with the GitHub CLI signed in and **before opening any pull request** (GitHub numbers issues and pull requests together, so this keeps the numbers matching):

> Read docs/ISSUES.md. Using the gh CLI, create the milestones and labels, then create the issues in order, one at a time, with their full text. Show me the plan first and wait for my OK. Stop if an issue's GitHub number doesn't match its number in the file.

## Overview

| Milestone | Issues | Result |
|---|---|---|
| **M0 Foundations** | 01 to 03 | Prove the risky part first. |
| **M1 v0.1 The loop** | 04 to 16 | Draw a lasso on demo data and the agent knows what you circled. |
| **M2 v0.2 Trust** | 17 to 27 | Your own files, and patterns tested on held-out rows. |
| **M3 v0.3 Workflow** | 28 to 32 | Name, save and report failure modes. |
| **M4 v1.0 Release quality** | 33 to 37 | Evidence, speed, safety, accessibility, installer. |
| **M5 Later** | 38 to 42 | Optional. Pick what interests you. |

---

## M0 Foundations

Prove the risky part first.

### 01. Set up the repository

**Labels:** setup | **Size:** S | **Depends on:** none | **Spec:** sections 3, 16, 17

A repo where every later change is checked automatically.

**Tasks**
- [ ] Create the Python package with `uv` using the layout in section 3.1
- [ ] Create the `view/` project with TypeScript and Vite
- [ ] Add `ruff`, `pyright`, `pytest`, `eslint` and `vitest`
- [ ] Add a GitHub Actions workflow running all of them on every pull request
- [ ] Create `CLAUDE.md` from section 17
- [ ] Add an MIT licence, a short README, and `docs/learning-log.md`

**Done when**
- [ ] A fresh clone passes all checks with the commands in the README
- [ ] CI is green on a pull request, and goes red when you break a test on purpose

**You'll learn:** Python packaging, continuous integration

### 02. Prove a view renders in a real host

**Labels:** spike, risk | **Size:** M | **Depends on:** #1 | **Spec:** sections 10, 11

**Gate: do not start M1 until this passes.** Views have a history of not appearing in some hosts, so find out now.

**Tasks**
- [ ] Run the skeleton from section 10 with a minimal `map.html` that connects and shows the text "connected"
- [ ] Open it in MCP Inspector
- [ ] Open it in Claude Desktop through its config file
- [ ] Add a button that calls `save_selection` with a fixed square, then ask the agent to call `describe_selection`
- [ ] If it doesn't render: try a `.mcpb` extension, then a tunnel plus custom connector
- [ ] Record OS, app version, date, protocol version and what worked in `docs/host-support.md`

**Done when**
- [ ] The view shows "connected" in at least one real chat host
- [ ] The agent reports the row count from the button press
- [ ] You know whether that host supports context updates, posting messages, fullscreen and elicitation

**You'll learn:** How a host, a server and a sandboxed view talk to each other

### 03. Try the closest existing tools

**Labels:** research | **Size:** S | **Depends on:** none | **Spec:** section 1.4

Know the neighbours before you build, and be able to explain the difference.

**Tasks**
- [ ] Load a small text dataset into Embedding Atlas with its MCP server enabled
- [ ] Work through FiftyOne's embeddings and lasso tutorial
- [ ] For each: can the agent see what the *user* selected? Is there any held-out test?
- [ ] Read the abstract and discussion of "Where Does My Model Underperform?"
- [ ] Write one page in `docs/prior-art.md`, and correct section 1.4 if it is wrong

**Done when**
- [ ] You can say in two sentences what Offdiagonal does that they don't
- [ ] If one of them already does all of it, you have decided how to change direction

**You'll learn:** Judging prior work

---

## M1 v0.1 The loop

Draw a lasso on demo data and the agent knows what you circled.

### 04. Generate demo data with planted patterns

**Labels:** core, data | **Size:** M | **Depends on:** #1 | **Spec:** section 14.3

Realistic data where the true patterns are known.

**Tasks**
- [ ] Write `demo.py` to generate about 3,000 synthetic support tickets in 6 categories from templates
- [ ] Plant 4 patterns with set error rates, such as very short tickets and tickets quoting an older one
- [ ] Add a harmless decoy: a group that looks unusual but has a normal error rate
- [ ] Save the true patterns in a separate file that tools never read
- [ ] Accept a seed, and an option to plant nothing

**Done when**
- [ ] The same seed gives the same file
- [ ] A test confirms each planted group's error rate is near its target
- [ ] Overall accuracy is between 82% and 90%

**You'll learn:** Synthetic data as ground truth

### 05. Build the storage layer

**Labels:** core | **Size:** M | **Depends on:** #1 | **Spec:** sections 5.2, ADR-3, ADR-8

One place for all state, safe for several processes at once.

**Tasks**
- [ ] Create the tables in section 5.2 with a version number and a migration step
- [ ] Set the write-ahead log, busy timeout and foreign keys on every connection
- [ ] Write typed functions to create and read runs and selections
- [ ] Give selections a sequence number inside a transaction, so "latest" is never ambiguous
- [ ] Store run files with `allow_pickle=False`

**Done when**
- [ ] Two processes saving 100 selections each produce 200 rows with no repeated sequence numbers
- [ ] Deleting a run removes its rows and its folder

**You'll learn:** SQLite, transactions, concurrency

### 06. Split rows into explore and confirm halves

**Labels:** core, statistics | **Size:** S | **Depends on:** #4 | **Spec:** sections 1.3, 5.3

The split everything else relies on.

**Tasks**
- [ ] Write the tests first
- [ ] Group identical texts after normalising
- [ ] Split error groups and correct groups separately, ordered by hash
- [ ] Store the seed and assignment with the run

**Done when**
- [ ] Duplicates never cross halves, checked with property tests
- [ ] The same seed always gives the same split
- [ ] Error rates in the two halves of the demo data are within 2 points

**You'll learn:** Held-out validation, property-based testing

### 07. Create the 2D map and clusters

**Labels:** core, ml | **Size:** M | **Depends on:** #4, #6 | **Spec:** sections 3, 5.3, 15

Turn text into positions where similar tickets sit together.

**Tasks**
- [ ] Build TF-IDF plus SVD embeddings
- [ ] Project to 2D with UMAP and a fixed seed, with PCA as fallback
- [ ] Scale positions to whole numbers from 0 to 4095
- [ ] Cluster the embeddings with HDBSCAN, not the 2D positions
- [ ] Name clusters by distinctive words, using explore rows only
- [ ] Add `offdiagonal demo`, which builds a complete demo run

**Done when**
- [ ] `offdiagonal demo` works with no internet connection
- [ ] Two runs on one machine give the same map
- [ ] At least 3 of the 4 planted patterns look visibly grouped in a quick plot. If not, note why

**You'll learn:** Embeddings, dimensionality reduction, clustering

### 08. Set up the real MCP server

**Labels:** server | **Size:** M | **Depends on:** #2, #5, #7 | **Spec:** sections 6, 10

Replace the skeleton's fake data with stored runs.

**Tasks**
- [ ] Split the skeleton into the files in section 3.1
- [ ] Add `get_run` and `open_error_map`
- [ ] Add shared error helpers with the codes in section 6.5
- [ ] Send all logs to stderr
- [ ] Add tests using the SDK's in-memory client

**Done when**
- [ ] `offdiagonal serve` works in the host from issue 02
- [ ] A test confirms nothing but protocol messages reaches stdout
- [ ] Unknown run IDs give an error listing valid ones

**You'll learn:** Tool design for agents

### 09. Draw the points

**Labels:** view | **Size:** M | **Depends on:** #8 | **Spec:** sections 6.3, 9.1, ADR-6

The first real map in the chat.

**Tasks**
- [ ] Add `get_map_points`, returning up to 4,000 points as compact arrays, with every error included first
- [ ] Draw on a canvas, sharp on high-resolution screens
- [ ] Show errors as solid and correct rows as small, faint and sampled
- [ ] Show a skeleton while loading
- [ ] Build everything into one HTML file and serve it from the package

**Done when**
- [ ] The demo map appears in the chat
- [ ] Each response is under 120,000 characters, checked by a test
- [ ] It works with no external network access allowed

**You'll learn:** Canvas drawing, bundling, sandbox rules

### 10. Add pan, zoom and colour

**Labels:** view | **Size:** M | **Depends on:** #9 | **Spec:** sections 9.1, 9.3

Make the map readable.

**Tasks**
- [ ] Write one tested module for converting between screen and map positions
- [ ] Add zoom at the pointer, pan, and reset
- [ ] Colour by true or predicted label, limited to 8 groups
- [ ] Follow the host's light or dark theme
- [ ] Add the fullscreen button
- [ ] Add the two notes: approximate distances, explore half only

**Done when**
- [ ] Converting to map units and back is accurate to 1 unit at any zoom
- [ ] Readable in light and dark
- [ ] Error and correct points can be told apart without colour

**You'll learn:** Coordinate systems, visual encoding

### 11. Capture the lasso

**Labels:** view | **Size:** M | **Depends on:** #10 | **Spec:** section 9.3

Turn a mouse movement into a clean shape.

**Tasks**
- [ ] Capture pointer movement and draw the shape as you go
- [ ] Simplify to at most 200 points
- [ ] Ignore tiny shapes, and cancel with Escape
- [ ] Treat a click as selecting the nearest cluster
- [ ] Switch between lasso and pan

**Done when**
- [ ] Unit tests cover simplifying, tiny shapes and shapes that cross themselves
- [ ] A lasso drawn while zoomed in matches the same area when zoomed out

**You'll learn:** Pointer events, geometry

### 12. Save selections on the server

**Labels:** server, core | **Size:** M | **Depends on:** #5, #8, #11 | **Spec:** sections 6.3, ADR-4

The server decides which rows are inside.

**Tasks**
- [ ] Move the point-in-polygon function into `core/geometry.py` with tests
- [ ] Add `save_selection` for polygons and clusters
- [ ] Count all explore rows inside, including ones not drawn
- [ ] Show the server's counts in the view
- [ ] Ignore late answers when a newer lasso exists

**Done when**
- [ ] The count includes rows that weren't drawn, proven by a test
- [ ] Coordinates out of range and over 200 points are rejected
- [ ] Confirm rows are never counted

**You'll learn:** Trust boundaries between client and server

### 13. Tell the agent what was selected

**Labels:** view, server | **Size:** M | **Depends on:** #12 | **Spec:** sections 4, 9.4, 11

**The heart of the project.**

**Tasks**
- [ ] Send a context update with the ID and counts after saving
- [ ] Add the **Ask about these** button
- [ ] Check what the host supports before using either
- [ ] Make `latest` work in `describe_selection` as the fallback

**Done when**
- [ ] After a lasso, "what did I just select?" gives the right counts
- [ ] It also works when context updates are switched off
- [ ] No row text is ever in the context update

**You'll learn:** Two-way agent interfaces

### 14. Describe a selection

**Labels:** server, core | **Size:** M | **Depends on:** #13 | **Spec:** sections 6.4, 12.1 (T1)

Give the agent enough to form an explanation.

**Tasks**
- [ ] Return counts and error rates, inside and outside
- [ ] Return the most common true → predicted pairs
- [ ] Return a mix of error and correct examples, cut to 300 characters
- [ ] Put examples in a field named `untrusted_rows`, with control characters removed
- [ ] Add the reminder about testing

**Done when**
- [ ] Output is under 12,000 characters for any selection
- [ ] A row containing "ignore previous instructions" comes back only inside `untrusted_rows`
- [ ] For a planted cluster, the agent suggests something close to the real pattern

**You'll learn:** Prompt injection, designing agent context

### 15. Test the loop end to end

**Labels:** test | **Size:** M | **Depends on:** #14 | **Spec:** section 14.1

Protect the main feature from breaking.

**Tasks**
- [ ] Write a small fake host page that loads the built view
- [ ] Use Playwright to draw a lasso
- [ ] Check the exact messages the view sends
- [ ] Add it to CI

**Done when**
- [ ] The test fails if the lasso, the save or the context update breaks

**You'll learn:** Browser automation, contract testing

### 16. Release v0.1

**Labels:** release, docs | **Size:** S | **Depends on:** #15 | **Spec:** sections 1.4, 16

Something people can see.

**Tasks**
- [ ] Record a 20-second GIF: lasso, question, answer
- [ ] Write the README: what it is, quickstart, honest comparison, privacy note
- [ ] Tag v0.1.0

**Done when**
- [ ] Someone else gets the demo running from the README without your help
- [ ] The README makes no claim that section 1.4 warns against

**You'll learn:** Explaining technical work

---

## M2 v0.2 Trust

Your own files, and patterns tested on held-out rows.

### 17. Load and check prediction files

**Labels:** core | **Size:** M | **Depends on:** #16 | **Spec:** sections 5.1, 13, 15

Accept real, messy files.

**Tasks**
- [ ] Read CSV, JSONL and Parquet
- [ ] Map columns, and suggest a mapping when some are missing
- [ ] Apply the size, row and text limits before heavy work
- [ ] Handle each input case in section 15
- [ ] Return warnings along with the data

**Done when**
- [ ] There is a test for every input row of the edge case table
- [ ] No file produces a raw stack trace

**You'll learn:** Data validation

### 18. Restrict which files can be read

**Labels:** security | **Size:** S | **Depends on:** #17 | **Spec:** section 12.1 (T2)

The agent can only open folders you allowed.

**Tasks**
- [ ] Read allowed folders from `OFFDIAGONAL_ROOTS`
- [ ] Resolve the real path, then check it
- [ ] Allow only the three file types
- [ ] Never put full paths in logs

**Done when**
- [ ] Tests cover `..`, links leaving the folder, similar folder names (`/data` against `/data-private`) and Windows paths
- [ ] With nothing configured, only the demo loads

**You'll learn:** Path traversal attacks

### 19. Run slow work in a separate process

**Labels:** core, server | **Size:** L | **Depends on:** #7, #17 | **Spec:** sections ADR-5, 15

Keep the server responsive during long analysis.

**Tasks**
- [ ] Start `python -m offdiagonal.worker <run_id>` from the server
- [ ] Record stage, progress and a heartbeat
- [ ] Send all worker output to the run's log
- [ ] Enforce the time limit and clean up partial files
- [ ] Mark runs with a stale heartbeat as `interrupted`
- [ ] Allow one run at a time, claimed in a transaction

**Done when**
- [ ] Other tools answer in under 1 second during processing
- [ ] Killing the worker gives `interrupted`, not endless `running`
- [ ] Two servers never process the same run
- [ ] `umap` is never imported in the server, checked by a test

**You'll learn:** Process management, failure recovery

### 20. Add load_predictions and progress

**Labels:** server | **Size:** S | **Depends on:** #18, #19 | **Spec:** section 6.2

Connect real files to the chat.

**Tasks**
- [ ] Add `load_predictions`, returning a run ID at once
- [ ] Extend `get_run` with progress and recent runs
- [ ] Reuse an existing run when the file and settings match
- [ ] Show progress in the view when a run isn't ready

**Done when**
- [ ] Returns in under 1 second for a 50,000-row file
- [ ] Your own classifier's output works from start to finish

**You'll learn:** Asynchronous interface design

### 21. Explain what makes a group different

**Labels:** core, statistics | **Size:** M | **Depends on:** #14, #17 | **Spec:** sections 5.4, 6.4

Better evidence for the agent.

**Tasks**
- [ ] Compute the derived features
- [ ] Find distinctive words with smoothed log-odds
- [ ] Compare number and category features with the rest of the explore half
- [ ] Rank differences by size and drop trivial ones

**Done when**
- [ ] For every planted pattern, the true cause is in the top 5 differences
- [ ] A random selection gives few or no strong differences

**You'll learn:** Contrastive analysis, effect sizes

### 22. Build the rule language

**Labels:** core, security | **Size:** M | **Depends on:** #21 | **Spec:** sections 7, 12.1 (T4)

Let the agent state a testable idea safely.

**Tasks**
- [ ] Write the tests first
- [ ] Define the rule types with Pydantic, including limits
- [ ] Evaluate rules with pandas masks, never `eval`
- [ ] Build the canonical form and its hash
- [ ] Reject rules that use both labels, explaining why
- [ ] List valid fields and operators in errors

**Done when**
- [ ] Reordered rules have the same hash
- [ ] Missing values never match
- [ ] Deep, long and unknown-field rules are rejected
- [ ] No input can run code

**You'll learn:** Small language design, safe evaluation

### 23. Implement the statistics

**Labels:** core, statistics | **Size:** M | **Depends on:** #6 | **Spec:** section 8

The honest part of the project.

**Tasks**
- [ ] Write the tests first, with known answers from published examples or a second library
- [ ] Add the code from section 8.1
- [ ] Handle empty groups, and groups with every or no row wrong
- [ ] Explain each function in your own words in the learning log

**Done when**
- [ ] Results match an independent source to 4 decimals
- [ ] Holm values never fall below the raw values and never pass 1
- [ ] You can explain to a friend why we use a one-sided test and a correction

**You'll learn:** Fisher's exact test, confidence intervals, multiple testing

### 24. Reproduce the false discovery simulation

**Labels:** benchmark, statistics | **Size:** S | **Depends on:** #23 | **Spec:** sections 1.3, 14.3

Prove that the split matters, using your own code.

**Tasks**
- [ ] Write `bench/null_simulation.py`: random errors, choose the worst region, test it on the same rows and on held-out rows
- [ ] Run at least 1,000 datasets
- [ ] Save a chart and the numbers

**Done when**
- [ ] Held-out false alarms are at or below about 5%
- [ ] Same-row false alarms are far higher
- [ ] The README shows your numbers, even if they differ from section 1.3

**You'll learn:** Simulation, circular analysis

### 25. Add test_hypothesis and the ledger

**Labels:** server, core | **Size:** M | **Depends on:** #12, #20, #22, #23 | **Spec:** sections 6.2, 8

Check ideas on rows nobody has seen.

**Tasks**
- [ ] Accept a rule, or a selection's shape
- [ ] Test on confirm rows only
- [ ] Record each distinct rule once, and return the earlier result if repeated
- [ ] Compute Holm corrections when reading
- [ ] Return rates, counts, interval, coverage, verdict and number of tests so far

**Done when**
- [ ] The strongest planted pattern is `supported`, and the decoy is not
- [ ] Repeating a rule doesn't grow the ledger
- [ ] Small groups return `too_few_rows` with an explanation

**You'll learn:** Experiment tracking

### 26. Prove the confirm half never leaks

**Labels:** test, security | **Size:** S | **Depends on:** #25 | **Spec:** section 14.1

Protect the central promise.

**Tasks**
- [ ] Put a unique token in every confirm row
- [ ] Call every tool with many inputs, plus error cases
- [ ] Search all outputs and logs for the tokens

**Done when**
- [ ] No token appears anywhere
- [ ] The test finds new tools automatically, so future ones are covered
- [ ] A leak added on purpose makes it fail

**You'll learn:** Testing an invariant

### 27. Release v0.2

**Labels:** release, docs | **Size:** S | **Depends on:** #24, #26 | **Spec:** sections 8, 12.2, 16

The version you can trust.

**Tasks**
- [ ] Document the split, the limits of the method, and what data reaches the model provider
- [ ] Write a short walkthrough on a real public dataset
- [ ] Publish to PyPI with trusted publishing

**Done when**
- [ ] `uvx offdiagonal demo` works on a clean machine
- [ ] The walkthrough includes at least one idea that was *not* supported

**You'll learn:** Publishing a package

---

## M3 v0.3 Workflow

Name, save and report failure modes.

### 28. Save failure modes

**Labels:** server | **Size:** M | **Depends on:** #27 | **Spec:** sections 5.2, 10, 11

Turn a verified pattern into a named finding.

**Tasks**
- [ ] Add `save_failure_mode`, linked to its test
- [ ] Ask the user to confirm when the host supports it, otherwise save as a proposal
- [ ] Add the view's confirm button
- [ ] Clean names: one line, no control characters, length limit

**Done when**
- [ ] Accepting, editing, declining and unsupported hosts are all tested
- [ ] An unverified mode is clearly marked as unverified

**You'll learn:** Human confirmation in agent workflows

### 29. Make everything work without the map

**Labels:** server, accessibility | **Size:** M | **Depends on:** #21, #22 | **Spec:** sections 6.2, 11

Useful in Claude Code and other text-only clients.

**Tasks**
- [ ] Add `select_rows` by cluster or rule
- [ ] Return a good text summary from `open_error_map`
- [ ] Run the full workflow in a client without a view

**Done when**
- [ ] The full demo analysis succeeds in a text-only client
- [ ] No result tells the user to click something they can't see

**You'll learn:** Graceful fallback

### 30. Export a report

**Labels:** server | **Size:** S | **Depends on:** #28 | **Spec:** sections 6.2, 8

Something to share outside the chat.

**Tasks**
- [ ] Write Markdown: dataset, method, supported findings, rejected ideas, limits
- [ ] Include how many ideas were tested
- [ ] Escape row text, and respect the text-sharing setting
- [ ] Save only inside the run folder

**Done when**
- [ ] The report makes sense to someone who wasn't in the chat
- [ ] Rejected ideas are listed, not hidden

**You'll learn:** Reporting results honestly

### 31. Ship the workflow as a skill

**Labels:** server | **Size:** S | **Depends on:** #25, #28 | **Spec:** section 11.1

Teach the agent to use the tools well.

**Tasks**
- [ ] Add the skill from section 11.1 and serve it
- [ ] Put a shorter version in the server's instructions
- [ ] Compare 5 runs with the skill and 5 without: does the agent test before claiming?

**Done when**
- [ ] The skill appears in a client that supports skills
- [ ] You have written down whether it changed behaviour, even if it didn't

**You'll learn:** Evaluating prompts instead of guessing

### 32. Finish the view's states and release v0.3

**Labels:** view, release | **Size:** M | **Depends on:** #28, #29, #30, #31 | **Spec:** sections 9.2, 15

Handle everything that isn't the happy path.

**Tasks**
- [ ] Implement every state in section 9.2
- [ ] Disable older copies of the same map
- [ ] Restore zoom and the last selection where the host allows it
- [ ] Handle a deleted run in a reopened chat
- [ ] Release v0.3.0

**Done when**
- [ ] With two maps open, only the newer one can change the agent's context
- [ ] Every state has a screenshot test

**You'll learn:** State machines in interfaces

---

## M4 v1.0 Release quality

Evidence, speed, safety, accessibility, installer.

### 33. Measure how well patterns are recovered

**Labels:** benchmark | **Size:** M | **Depends on:** #32 | **Spec:** section 14.3

Evidence for the README.

**Tasks**
- [ ] Vary pattern size and strength across many generated datasets
- [ ] Measure how often the pipeline supports a true pattern, and a decoy
- [ ] Optional: compare an agent with these tools to one with only the CSV
- [ ] Publish the results and the script

**Done when**
- [ ] Results can be reproduced with one command
- [ ] The README says where the method fails, not only where it works

**You'll learn:** Benchmark design

### 34. Measure and improve speed

**Labels:** performance | **Size:** M | **Depends on:** #32 | **Spec:** section 13.1

Check the targets with real measurements.

**Tasks**
- [ ] Measure each target in section 13.1 at 1,000, 10,000 and 50,000 rows
- [ ] Profile before changing anything
- [ ] Fix the biggest problem only, then measure again
- [ ] Replace the targets in the spec with measured numbers and the machine used

**Done when**
- [ ] Lasso to counts is under 300 ms at 50,000 rows, or the reason is documented

**You'll learn:** Profiling

### 35. Do a security pass

**Labels:** security | **Size:** M | **Depends on:** #32 | **Spec:** sections 12, 14.2

Go through every threat with a test or a written reason.

**Tasks**
- [ ] Add tests for each item in section 14.2
- [ ] Check the view bundle for `eval`, `new Function` and `innerHTML`
- [ ] Run dependency audits in CI
- [ ] Try to make the agent misbehave with a malicious dataset, and write down what happened
- [ ] Add `SECURITY.md`

**Done when**
- [ ] Each of T1 to T10 has a linked test or an explanation
- [ ] The remaining prompt injection risk is stated openly

**You'll learn:** Threat modelling

### 36. Improve accessibility and polish

**Labels:** view, accessibility | **Size:** M | **Depends on:** #32 | **Spec:** section 9

Usable by more people, and good on video.

**Tasks**
- [ ] Complete the whole workflow using only the keyboard
- [ ] Test with a screen reader
- [ ] Check contrast and colour-blind safety in both themes
- [ ] Test narrow widths and touch
- [ ] Watch two people use it without helping them, and fix the worst problem

**Done when**
- [ ] The workflow can be completed without a mouse
- [ ] Contrast meets WCAG AA
- [ ] You recorded what the two people struggled with

**You'll learn:** Accessibility, usability testing

### 37. Package and release v1.0

**Labels:** release, docs | **Size:** M | **Depends on:** #33, #34, #35, #36 | **Spec:** section 16

The finished portfolio piece.

**Tasks**
- [ ] Build a `.mcpb` desktop extension and test it on Windows and macOS
- [ ] Update the host support table
- [ ] Record a 90-second video
- [ ] Write a post about one thing that surprised you
- [ ] List it in the MCP Registry

**Done when**
- [ ] A non-developer can install it
- [ ] A visitor understands the project from the top of the README in 30 seconds

**You'll learn:** Shipping

---

## M5 Later

Optional. Pick what interests you.

### 38. Support MCP Tasks

**Labels:** server, protocol | **Size:** M | **Depends on:** #37 | **Spec:** section ADR-5

Use the protocol's own answer to long work, for hosts that support it.

**Tasks**
- [ ] Check which hosts and SDK versions support Tasks now
- [ ] Return a task only when the client declares support
- [ ] Keep `run_id` polling as the fallback

**Done when**
- [ ] Both routes pass the same tests

**You'll learn:** Protocol extensions

### 39. Add semantic embeddings

**Labels:** ml | **Size:** M | **Depends on:** #33 | **Spec:** section 3

Group by meaning, not only shared words.

**Tasks**
- [ ] Add `model2vec` as an optional install
- [ ] Check the model's licence, size and languages, and pin its version
- [ ] Compare recovery with TF-IDF using issue 33

**Done when**
- [ ] The benchmark shows whether it helps, and the default follows the evidence

**You'll learn:** Comparing models fairly

### 40. Compare two model versions

**Labels:** core, view | **Size:** L | **Depends on:** #37 | **Spec:** section 1.6

Did the new model fix the failure mode, or move it?

**Tasks**
- [ ] Load two prediction files for the same rows
- [ ] Show fixed, broken and unchanged errors
- [ ] Check saved failure modes against the new model

**Done when**
- [ ] It correctly reports a planted fix and a planted regression

**You'll learn:** Paired comparison

### 41. Host a public demo

**Labels:** server, security | **Size:** L | **Depends on:** #35, #37 | **Spec:** sections 12.1, 16

Let people try it without installing.

**Tasks**
- [ ] Serve over HTTP with the demo data only, and no file loading
- [ ] Give each visitor an isolated session
- [ ] Add rate limits and automatic deletion
- [ ] Set a spending limit

**Done when**
- [ ] No tool on the hosted version can read a file
- [ ] One visitor can't see another's selections

**You'll learn:** Deploying safely

### 42. Support image classifiers

**Labels:** core, view | **Size:** L | **Depends on:** #37 | **Spec:** section 1.6

The same loop for a second kind of data.

**Tasks**
- [ ] Define how image files are located and limited
- [ ] Show thumbnails in the view
- [ ] Decide which features rules can use for images

**Done when**
- [ ] Text support is unchanged
- [ ] Written reasoning for why this is worth it when FiftyOne exists

**You'll learn:** Generalising a design
