import {
  askAbout,
  connect,
  fetchPage,
  isLarge,
  openFullscreen,
  saveSelection,
  shareSelection,
  type Saved,
} from "./bridge";
import { addMapControls, type Tool } from "./controls";
import { groupLabels, type ColourBy } from "./groups";
import type { Gesture, Shape } from "./lasso";
import { showMessage } from "./message";
import {
  describeCorrect,
  describeNumbers,
  loadPoints,
  nearestCluster,
  type Points,
} from "./points";
import { paint, type Look, type Marks } from "./render";
import "./style.css";
import { wholeMap, zoomAt, type View } from "./transform";

const PATIENCE_MS = 15_000;
const BUTTON_ZOOM = 1.6;

function find<T extends HTMLElement>(selector: string): T {
  const element = document.querySelector<T>(selector);
  if (!element) throw new Error(`map.html has no ${selector} element`);
  return element;
}

const main = find("main");
const canvas = find<HTMLCanvasElement>("canvas");
const numbers = find("#numbers");
const outcome = find("#outcome");
const clearButton = find<HTMLButtonElement>("#clear");
const askButton = find<HTMLButtonElement>("#ask");
const fullscreenButton = find<HTMLButtonElement>("#fullscreen");
const colourBy = find<HTMLSelectElement>("#colour-by");
const legend = find("#legend");

let runId: string | undefined;
let points: Points | undefined;
let saved: Saved | undefined;
let look: Look | undefined;
let tool: Tool = "lasso";
let drawing: Marks | undefined;
let selected: Marks | undefined;
let view: View = wholeMap(0, 0);
let frame = 0;

/** Draws before the next frame. Moving the mouse can ask for this many times per frame. */
function draw(): void {
  cancelAnimationFrame(frame);
  frame = requestAnimationFrame(() => {
    if (points && look && view.width && view.height) {
      paint(canvas, view, points, look, drawing ?? selected);
    }
  });
}

function changeView(update: (view: View) => View): void {
  view = update(view);
  draw();
}

/** Keeps the zoom and the place when the canvas changes size. */
function resize(): void {
  changeView((old) => ({ ...old, width: canvas.clientWidth, height: canvas.clientHeight }));
}

function setLarge(large: boolean): void {
  main.dataset.large = String(large);
  draw();
}

function applyColours(): void {
  if (!points) return;
  const by = colourBy.value as ColourBy;
  look = { colourBy: by, grouping: groupLabels(points, by), highlighted: look?.highlighted };
  showLegend(look);
  draw();
}

function showLegend(current: Look): void {
  legend.replaceChildren(
    ...current.grouping.groups.map(({ name, errors, colour }, group) => {
      const swatch = document.createElement("i");
      swatch.className = "disc";
      if (colour !== null) swatch.style.background = `var(--group-${colour + 1})`;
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

function fail(reason: string): void {
  main.dataset.state = "error";
  showMessage(numbers, reason);
}

async function open(run: string): Promise<void> {
  if (run === runId) return; // the tool's input and its result both name the run
  runId = run;
  try {
    points = await loadPoints((cursor) => fetchPage(run, cursor));
  } catch (error) {
    fail(`The map could not be loaded. ${error instanceof Error ? error.message : ""}`);
    return;
  }
  main.dataset.state = "ready";
  showMessage(numbers, describeNumbers(points));
  find("#correct-label").textContent = describeCorrect(points);
  find("#key").hidden = false;
  applyColours();
}

/** Runs an action and shows its outcome, so a feature the host refuses is visible, not silent. */
function report(action: Promise<string>): void {
  showMessage(outcome, "Working…");
  action.then(
    (text) => showMessage(outcome, text),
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
  saved = undefined;
  clearButton.disabled = !marks;
  askButton.disabled = true;
  draw();
}

async function finishGesture(gesture: Gesture): Promise<string> {
  if (!runId || !points) return "The map has not loaded yet.";
  if (gesture.kind === "nothing") return "That shape was too thin. Draw around some points.";
  if (gesture.kind === "click") {
    const cluster = nearestCluster(points, gesture.at);
    if (cluster === undefined) return "There are no clusters here. Draw around some points.";
    select({ kind: "cluster", cluster });
    return "This is the nearest cluster. It isn't saved yet: draw around it to select it."; // issue 12
  }
  select({ kind: "shape", corners: gesture.points.map(([x, y]) => ({ x, y })) });
  return save(runId, gesture.points);
}

async function save(run: string, shape: Shape): Promise<string> {
  saved = await saveSelection(run, shape);
  askButton.disabled = false;
  const counts = `Saved ${saved.selection_id}: ${saved.n_rows} rows, ${saved.n_errors} errors.`;
  try {
    await shareSelection(saved);
    return `${counts} The agent's context was updated.`;
  } catch (error) {
    // The selection is on disk, so the agent can still find it with "latest".
    return `${counts} The agent's context was not updated: ${String(error)}`;
  }
}

onClick(askButton, async () => {
  if (!saved) return "Select something first.";
  await askAbout(saved);
  return "Message posted.";
});

onClick(fullscreenButton, async () => {
  if (!(await openFullscreen())) return "The chat app kept the map in the chat.";
  setLarge(true);
  return "";
});

const zoomFromMiddle = (factor: number) =>
  changeView((old) => zoomAt(old, { x: old.width / 2, y: old.height / 2 }, factor));
find("#zoom-in").addEventListener("click", () => zoomFromMiddle(BUTTON_ZOOM));
find("#zoom-out").addEventListener("click", () => zoomFromMiddle(1 / BUTTON_ZOOM));
find("#reset").addEventListener("click", () =>
  changeView(({ width, height }) => wholeMap(width, height)),
);
colourBy.addEventListener("change", applyColours);
find("#lasso").addEventListener("click", () => chooseTool("lasso"));
find("#pan").addEventListener("click", () => chooseTool("pan"));
clearButton.addEventListener("click", () => {
  select(undefined);
  showMessage(outcome, "");
});

const large = () => main.dataset.large === "true";
addMapControls(canvas, {
  view: () => view,
  change: changeView,
  // The small preview has no lasso: a shape drawn there would be too rough to be useful.
  tool: () => (large() && points ? tool : "pan"),
  wheelZooms: large,
  onPath: (path) => {
    drawing = path && { kind: "path", corners: path };
    draw();
  },
  onGesture: (gesture) => report(finishGesture(gesture)),
});
chooseTool("lasso");

new ResizeObserver(resize).observe(canvas);
window.addEventListener("resize", draw); // also fires when the browser zooms
window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change", draw);

setTimeout(() => {
  if (!runId && main.dataset.state === "loading") {
    fail("The chat app has not said which run to show. Ask to open the error map again.");
  }
}, PATIENCE_MS);

connect({
  onRun: (run) => void open(run),
  onFailure: fail,
  onContext: () => setLarge(isLarge()),
}).catch((error: unknown) => fail(`Could not connect to the chat app: ${String(error)}`));
