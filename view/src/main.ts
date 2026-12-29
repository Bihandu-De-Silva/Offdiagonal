import {
  askAbout,
  connect,
  features,
  hostName,
  openFullscreen,
  selectMiddleSquare,
  shareSelection,
  type Saved,
} from "./bridge";
import { showMessage } from "./message";
import "./style.css";

function find<T extends HTMLElement>(selector: string): T {
  const element = document.querySelector<T>(selector);
  if (!element) throw new Error(`map.html has no ${selector} element`);
  return element;
}

const status = find("#status");
const outcome = find("#outcome");
const selectButton = find<HTMLButtonElement>("#select");
const askButton = find<HTMLButtonElement>("#ask");
const fullscreenButton = find<HTMLButtonElement>("#fullscreen");

let saved: Saved | undefined;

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
  saved = await selectMiddleSquare();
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

showMessage(status, "connecting…");
connect(() => (selectButton.disabled = false)).then(
  () => {
    showMessage(status, `connected to ${hostName()}`);
    fullscreenButton.disabled = false;
    find("#features").replaceChildren(
      ...features().map(({ name, supported }) => {
        const item = document.createElement("li");
        item.textContent = `${name}: ${supported ? "yes" : "no"}`;
        return item;
      }),
    );
  },
  (error: unknown) => showMessage(status, `could not connect: ${String(error)}`),
);
