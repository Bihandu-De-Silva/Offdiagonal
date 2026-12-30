/** Replaces the content of `root` with plain lines. Markup in them is shown, never run. */
export function showMessage(root: HTMLElement, ...lines: string[]): void {
  root.replaceChildren(
    ...lines.map((text) => {
      const line = document.createElement("p");
      line.textContent = text;
      return line;
    }),
  );
}
