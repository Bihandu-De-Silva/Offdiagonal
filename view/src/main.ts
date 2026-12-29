import {
  askAbout,
  connect,
  fetchPage,
  openFullscreen,
  selectMiddleSquare,
  shareSelection,
  type Saved,
} from "./bridge";
import { showMessage } from "./message";
import { describeCorrect, describeNumbers, loadPoints, type Points } from "./points";
import { paint } from "./render";
import "./style.css";

const PATIENCE_MS = 15_000;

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

let runId: string | undefined;
let points: Points | undefined;
let saved: Saved | undefined;

function draw(): void {
  if (points) paint(canvas, points);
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
  draw();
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

onClick(fullscreenButton, async () => `The host is now showing this view ${await openFullscreen()}.`);

new ResizeObserver(draw).observe(canvas);
window.addEventListener("resize", draw); // also fires when the browser zooms
window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change", draw);

setTimeout(() => {
  if (!runId && main.dataset.state === "loading") {
    fail("The chat app has not said which run to show. Ask to open the error map again.");
  }
}, PATIENCE_MS);

connect({ onRun: (run) => void open(run), onFailure: fail, onContext: draw }).then(
  () => (fullscreenButton.disabled = false),
  (error: unknown) => fail(`Could not connect to the chat app: ${String(error)}`),
);
