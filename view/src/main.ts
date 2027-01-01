import {
  confirmMode,
  connect,
  fetchClusters,
  fetchPage,
  fetchState,
  fetchThumbnails,
  hostSupport,
  isLarge,
  openFullscreen,
  postMessage,
  savedMemory,
  saveMemory,
  saveSelection,
  type MapState,
  updateContext,
} from "./bridge";
import { clustersFrom, markCluster, showClusters } from "./clusters";
import { addMapControls, addMapKeys, type Tool } from "./controls";
import { groupLabels, type ColourBy } from "./groups";
import type { Gesture } from "./lasso";
import { recall, remember } from "./memory";
import { showMessage } from "./message";
import { showModes, type Mode } from "./modes";
import { watchForNewer } from "./newest";
import {
  describeChange,
  describeCorrect,
  describeNumbers,
  loadPoints,
  nearestCluster,
  type Points,
} from "./points";
import { whenReady } from "./progress";
import { paint, type Look, type Marks } from "./render";
import {
  contextFor,
  describeSaved,
  newestOnly,
  QUESTION_TO_TYPE,
  questionFor,
  type Region,
  type Saved,
} from "./selection";
import { explainFailure, stateOf } from "./state";
import "./style.css";
import { showThumbnails } from "./thumbnails";
import { wholeMap, zoomAt, type View } from "./transform";

const PATIENCE_MS = 15_000;
const BUTTON_ZOOM = 1.6;
const NEWS_MS = 5_000;
const MEMORY_MS = 500; // how long to wait for more zooming before the place is kept

function find<T extends HTMLElement>(selector: string): T {
  const element = document.querySelector<T>(selector);
  if (!element) throw new Error(`map.html has no ${selector} element`);
  return element;
}

const main = find("main");
const canvas = find<HTMLCanvasElement>("#map canvas");
const numbers = find("#numbers");
const outcome = find("#outcome");
const counts = find("#counts");
const clearButton = find<HTMLButtonElement>("#clear");
const askButton = find<HTMLButtonElement>("#ask");
const fullscreenButton = find<HTMLButtonElement>("#fullscreen");
const colourBy = find<HTMLSelectElement>("#colour-by");
const changeOption = new Option("change", "change"); // only there if there is an older model
const retryButton = find<HTMLButtonElement>("#retry");
const legend = find("#legend");
const modesSection = find("#modes");
const clustersSection = find("#clusters");
const thumbnails = find("#thumbnails");
const map = find("#map");

let runId: string | undefined;
let points: Points | undefined;
let saved: Saved | undefined;
let look: Look | undefined;
let tool: Tool = "lasso";
let drawing: Marks | undefined;
let selected: Marks | undefined;
let view: View = wholeMap(0, 0);
let frame = 0;
let failed = false;
let processing = false;
let counting = false;
let superseded = false;

/** To be called after anything that the state depends on has changed. */
function updateState(): void {
  main.dataset.state = stateOf({
    superseded,
    failed,
    processing,
    loaded: points !== undefined,
    drawing: drawing !== undefined,
    saving: counting,
    selected: saved !== undefined,
  });
}

/** Switches this map off for good, because the user opened a newer one in the same chat. */
function supersede(): void {
  if (superseded) return;
  superseded = true;
  for (const child of main.children) if (child.id !== "superseded") child.toggleAttribute("inert", true);
  showMessage(find("#superseded"), "A newer map is open in this chat, so this one is switched off.");
  updateState();
}

/** Draws before the next frame. Moving the mouse can ask for this many times per frame. */
function draw(): void {
  cancelAnimationFrame(frame);
  frame = requestAnimationFrame(() => {
    if (points && look && view.width && view.height) {
      paint(canvas, view, points, look, drawing ?? selected);
    }
  });
}

let memoryTimer: ReturnType<typeof setTimeout> | undefined;

/** Lets the chat app keep the place, if it can. Losing it does no harm. */
function keepMemory(): void {
  clearTimeout(memoryTimer);
  memoryTimer = setTimeout(() => {
    if (!runId || !points || superseded) return;
    saveMemory(remember(runId, view, colourBy.value as ColourBy)).catch(() => undefined);
  }, MEMORY_MS);
}

function changeView(update: (view: View) => View): void {
  view = update(view);
  draw();
}

function moveView(update: (view: View) => View): void {
  changeView(update);
  keepMemory();
}

/** Keeps the zoom and the place when the canvas changes size. */
function resize(): void {
  changeView((old) => ({ ...old, width: canvas.clientWidth, height: canvas.clientHeight }));
}

function setLarge(large: boolean): void {
  main.dataset.large = String(large);
  // The small preview has nothing to do on the map, so the keyboard skips it there.
  if (large) map.tabIndex = 0;
  else map.removeAttribute("tabindex");
  draw();
  void lookForNews();
}

function applyColours(): void {
  if (!points) return;
  const by = colourBy.value as ColourBy;
  look = { colourBy: by, grouping: groupLabels(points, by), highlighted: look?.highlighted };
  showLegend(look);
  draw();
}

function showLegend(current: Look): void {
  const kind = current.colourBy === "change" ? "Changes since the older model" : "Errors by label";
  legend.setAttribute("aria-label", `${kind}. Press one to highlight it.`);
  legend.replaceChildren(
    ...current.grouping.groups.map(({ name, errors, colour, isRing }, group) => {
      const swatch = document.createElement("i");
      swatch.className = isRing ? "thick ring" : "disc";
      if (colour !== null) swatch.style.setProperty("--mark", `var(--group-${colour + 1})`);
      const button = document.createElement("button");
      button.type = "button";
      button.setAttribute("aria-pressed", String(current.highlighted === group));
      button.append(swatch, ` ${name} (${errors.toLocaleString("en")})`);
      button.addEventListener("click", () => {
        current.highlighted = current.highlighted === group ? undefined : group;
        legend.querySelectorAll("button").forEach((other, n) => {
          other.setAttribute("aria-pressed", String(current.highlighted === n));
        });
        draw();
      });
      const item = document.createElement("li");
      item.append(button);
      return item;
    }),
  );
}

function fail(error: unknown): void {
  const { text, canRetry } = explainFailure(error);
  failed = true;
  showMessage(numbers, text);
  retryButton.hidden = !canRetry || runId === undefined;
  updateState();
}

function open(run: string): void {
  if (run === runId) return; // the tool's input and its result both name the run
  runId = run;
  void load(run);
}

async function load(run: string): Promise<void> {
  failed = false;
  retryButton.hidden = true;
  updateState();
  try {
    points = await whenReady(() => loadPoints((cursor) => fetchPage(run, cursor)), showProgress);
  } catch (error) {
    fail(error);
    return;
  } finally {
    processing = false;
  }
  showMessage(numbers, describeNumbers(points), ...describeChange(points));
  const compared = points.change.length > 0;
  if (compared) {
    colourBy.append(changeOption);
    colourBy.value = "change"; // that is what the user opened this map for
  }
  find("#correct-label").textContent = describeCorrect(points);
  if (points.kind === "image") {
    canvas.setAttribute("aria-label", "Map of the rows. Images that look alike sit close together.");
  }
  find("#key").hidden = false;
  const memory = recall(savedMemory(), run);
  if (memory) {
    if (memory.by !== "change" || compared) colourBy.value = memory.by;
    changeView((old) => ({ ...old, zoom: memory.zoom, x: memory.x, y: memory.y }));
  }
  applyColours();
  updateState();
  await Promise.all([restoreSelection(run, points), listClusters(run, points)]);
}

/** Lists the clusters, which is how to select one without a mouse. */
async function listClusters(run: string, all: Points): Promise<void> {
  const list = await fetchClusters(run).catch(() => clustersFrom(all));
  showClusters(clustersSection, list, (cluster) => report(selectCluster(cluster)));
  markSelected();
}

function markSelected(): void {
  markCluster(clustersSection, selected?.kind === "cluster" ? selected.cluster : undefined);
}

/**
 * Shows the newest selection again, after a reload or in a reopened chat. The agent isn't told:
 * nothing changed, and describe_selection finds the same one.
 */
async function restoreSelection(run: string, all: Points): Promise<void> {
  const state = await fetchState(run).catch(() => undefined);
  if (!state) return;
  updateModes(state.failure_modes);
  if (!state.selection || selected || drawing || superseded) return;
  const { region } = state.selection;
  if (region.kind === "polygon") {
    selected = { kind: "shape", corners: region.points.map(([x, y]) => ({ x, y })) };
  } else if (region.kind === "cluster") {
    selected = { kind: "cluster", cluster: region.cluster_id };
  }
  markSelected();
  showSaved(state.selection, all);
  clearButton.disabled = false;
  showMessage(
    outcome,
    region.kind === "rule"
      ? "Your newest selection. It was made with a rule, so the map can't outline it."
      : "Your newest selection, from before.",
  );
  draw();
}

let shownModes = "[]";

/**
 * The agent saves failure modes in the chat, and nothing tells the view about it. So it asks,
 * while the user can see the list. If that fails, the next time comes soon.
 */
async function lookForNews(): Promise<void> {
  if (!runId || !points || failed || superseded || !large() || document.hidden) return;
  let state: MapState;
  try {
    state = await fetchState(runId);
  } catch (error) {
    if (!explainFailure(error).canRetry) fail(error); // the run was deleted
    return;
  }
  updateModes(state.failure_modes);
}

function updateModes(modes: Mode[]): void {
  // Only when something changed, or a button would lose the focus every few seconds.
  if (shownModes === (shownModes = JSON.stringify(modes))) return;
  showModes(modesSection, modes, (mode) =>
    report(
      confirmMode(mode.mode_id).then((confirmed) => {
        updateModes(modes.map((other) => (other === mode ? confirmed : other)));
        return `Confirmed: ${confirmed.name}`;
      }).finally(() => {
        shownModes = ""; // the next look draws the list again, so a failed button works again
      }),
    ),
  );
}

function showProgress(text: string): void {
  processing = true;
  updateState();
  // Only when it changes, because a screen reader reads it out each time.
  if (numbers.textContent !== text) showMessage(numbers, text);
}

/** Runs an action and shows its outcome, so a feature the host refuses is visible, not silent. */
function report(action: Promise<string | undefined>): void {
  showMessage(outcome, "");
  action.then(
    (text) => text !== undefined && showMessage(outcome, text),
    (error: unknown) => showMessage(outcome, `Failed: ${String(error)}`),
  );
}

function onClick(button: HTMLButtonElement, action: () => Promise<string>): void {
  button.addEventListener("click", () => report(action()));
}

function chooseTool(next: Tool): void {
  tool = next;
  main.dataset.tool = tool;
  find("#lasso").setAttribute("aria-pressed", String(tool === "lasso"));
  find("#pan").setAttribute("aria-pressed", String(tool === "pan"));
}

function select(marks: Marks | undefined): void {
  selected = marks;
  markSelected();
  saved = undefined;
  counting = marks !== undefined;
  saving.forget();
  thumbnails.hidden = true;
  showMessage(counts, marks ? "Counting…" : HINT);
  clearButton.disabled = !marks;
  askButton.hidden = true;
  updateState();
  draw();
}

function showSaved(answer: Saved, all: Points): void {
  saved = answer;
  counting = false;
  showMessage(counts, ...describeSaved(saved, all));
  askButton.hidden = !hostSupport().messages;
  updateState();
  if (all.kind === "image" && runId) void listThumbnails(runId, answer);
}

/** They only help, so without them everything else goes on. */
async function listThumbnails(run: string, answer: Saved): Promise<void> {
  const images = await fetchThumbnails(run, answer.selection_id).catch(() => undefined);
  if (images) await showThumbnails(thumbnails, images, () => saved === answer);
}

const HINT = "Draw around some points, click one to select its cluster, or choose a cluster in the list.";
const saving = newestOnly(({ run, region }: { run: string; region: Region }) =>
  saveSelection(run, region),
);

/** Returns what to tell the user, or nothing if a newer selection took over. */
async function finishGesture(gesture: Gesture): Promise<string | undefined> {
  if (!runId || !points || superseded) return "The map can't be used now.";
  if (gesture.kind === "nothing") return "That shape was too thin. Draw around some points.";
  if (gesture.kind === "shape") {
    select({ kind: "shape", corners: gesture.points.map(([x, y]) => ({ x, y })) });
    return save(runId, points, { kind: "polygon", points: gesture.points });
  }
  const cluster = nearestCluster(points, gesture.at);
  if (cluster === undefined) return "There are no clusters here. Draw around some points.";
  return selectCluster(cluster);
}

async function selectCluster(cluster: number): Promise<string | undefined> {
  if (!runId || !points || superseded) return "The map can't be used now.";
  select({ kind: "cluster", cluster });
  return save(runId, points, { kind: "cluster", cluster_id: cluster });
}

async function save(run: string, all: Points, region: Region): Promise<string | undefined> {
  let answer: Saved | undefined;
  try {
    answer = await saving.request({ run, region });
  } catch (error) {
    if (!explainFailure(error).canRetry) {
      fail(error); // the run was deleted
      return undefined;
    }
    select(undefined); // nothing was saved, so nothing may look selected
    throw error;
  }
  if (!answer) return undefined;
  showSaved(answer, all);
  const told = await tellAgent(run, answer);
  if (saved !== answer) return undefined; // cleared or replaced while the chat app was busy
  if (!hostSupport().messages) return `To ask about them, type: "${QUESTION_TO_TYPE}"`;
  return told ? "The agent will see this with your next message." : "";
}

/**
 * Returns whether the agent was told. If not, nothing is lost: the selection is on the server,
 * and describe_selection finds the newest one by itself.
 */
async function tellAgent(run: string, selection: Saved | undefined): Promise<boolean> {
  if (superseded || !hostSupport().contextUpdates) return false;
  try {
    await updateContext(contextFor(run, selection));
    return true;
  } catch {
    return false;
  }
}

onClick(askButton, async () => {
  if (!saved || !runId || superseded) return "Select something first.";
  try {
    await postMessage(questionFor(runId, saved));
    return "Asked. The answer appears in the chat.";
  } catch {
    return `The chat app didn't post the question. You can type: "${QUESTION_TO_TYPE}"`;
  }
});

onClick(fullscreenButton, async () => {
  if (!(await openFullscreen())) return "The chat app kept the map in the chat.";
  setLarge(true);
  map.focus({ preventScroll: true }); // the button that had it is gone
  return "";
});

const zoomFromMiddle = (factor: number) =>
  moveView((old) => zoomAt(old, { x: old.width / 2, y: old.height / 2 }, factor));
find("#zoom-in").addEventListener("click", () => zoomFromMiddle(BUTTON_ZOOM));
find("#zoom-out").addEventListener("click", () => zoomFromMiddle(1 / BUTTON_ZOOM));
const showWholeMap = () => moveView(({ width, height }) => wholeMap(width, height));
find("#reset").addEventListener("click", showWholeMap);
addMapKeys(map, { change: moveView, reset: showWholeMap });
colourBy.addEventListener("change", () => {
  applyColours();
  keepMemory();
});
retryButton.addEventListener("click", () => {
  if (!runId) return;
  numbers.focus(); // the button goes away, and this says how it went
  void load(runId);
});
find("#lasso").addEventListener("click", () => chooseTool("lasso"));
find("#pan").addEventListener("click", () => chooseTool("pan"));
clearButton.addEventListener("click", () => {
  if (saved && runId) void tellAgent(runId, undefined);
  select(undefined);
  showMessage(outcome, "Selection cleared.");
  map.focus({ preventScroll: true }); // the button can't be used now, so it can't keep it
});

const large = () => main.dataset.large === "true";
addMapControls(canvas, {
  view: () => view,
  change: moveView,
  // The small preview has no lasso: a shape drawn there would be too rough to be useful.
  tool: () => (large() && points ? tool : "pan"),
  wheelZooms: large,
  onPath: (path) => {
    drawing = path && { kind: "path", corners: path };
    updateState();
    draw();
  },
  onGesture: (gesture) => report(finishGesture(gesture)),
});
chooseTool("lasso");
select(undefined);

new ResizeObserver(resize).observe(canvas);
window.addEventListener("resize", draw); // also fires when the browser zooms
window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change", draw);

setInterval(() => void lookForNews(), NEWS_MS);

setTimeout(() => {
  if (!runId && !failed) {
    fail("The chat app has not said which run to show. Ask to open the error map again.");
  }
}, PATIENCE_MS);

connect({
  onRun: open,
  onStamp: (stamp) => watchForNewer(stamp, supersede),
  onFailure: fail,
  onContext: () => setLarge(isLarge()),
}).catch((error: unknown) => fail(error));
