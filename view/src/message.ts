/** Replaces the content of `root` with plain text. Markup in `text` is shown, never run. */
export function showMessage(root: HTMLElement, text: string): void {
  const line = document.createElement("p");
  line.textContent = text;
  root.replaceChildren(line);
}
