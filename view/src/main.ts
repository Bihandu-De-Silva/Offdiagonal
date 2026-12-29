import {
  askAbout,
  connect,
  fetchPage,
  isLarge,
  openFullscreen,
  selectMiddleSquare,
  shareSelection,
  type Saved,
} from "./bridge";
import { addMapControls } from "./controls";
import { groupLabels, type ColourBy } from "./groups";
import { showMessage } from "./message";
import { describeCorrect, describeNumbers, loadPoints, type Points } from "./points";
import { paint, type Look } from "./render";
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
const selectButton = find<HTMLButtonElement>("#select");
const askButton = find<HTMLButtonElement>("#ask");
const fullscreenButton = find<HTMLButtonElement>("#fullscreen");
const colourBy = find<HTMLSelectElement>("#colour-by");
const legend = find("#legend");

let runId: string | undefined;
let points: Points | undefined;
let saved: Saved | undefined;
let look: Look | undefined;
let view: View = wholeMap(0, 0);
let frame = 0;

/** Draws before the next frame. Moving the mouse can ask for this many times per frame. */
function draw(): void {
  cancelAnimationFrame(frame);
  frame = requestAnimationFrame(() => {
    if (points && look && view.width && view.height) paint(canvas, view, points, look);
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
  selectButton.disabled = false;
  applyColours();
}

/** Runs an action and shows its outcome, so a feature the host refuses is visible, not silent. */
function onClick(button: HTMLButtonElement, action: () => Promise<string>): void {
  button.addEventListener("click", () => {
    showMessage(outcome, "Working…");
    action().then(
      (text) => showMessage(outcome, text),
      (error: unknown) => showMessage(outcome, `Failed: ${String(error)}`),
    );
  });
}

onClick(selectButton, async () => {
  if (!runId) return "The map has not loaded yet.";
  saved = await selectMiddleSquare(runId);
  askButton.disabled = false;
  const counts = `Saved ${saved.selection_id}: ${saved.n_rows} rows, ${saved.n_errors} errors.`;
  try {
    await shareSelection(saved);
    return `${counts} The agent's context was updated.`;
  } catch (error) {
    // The selection is on disk, so the agent can still find it with "latest".
    return `${counts} The agent's context was not updated: ${String(error)}`;
  }
});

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
addMapControls(canvas, changeView, () => main.dataset.large === "true");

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
