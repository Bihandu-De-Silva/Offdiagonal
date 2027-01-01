/** A failure mode as the server reports it. The view shows it and never judges it. */
export type Mode = {
  mode_id: string;
  name: string;
  notes: string;
  severity: "low" | "medium" | "high";
  status: "proposed" | "confirmed";
  evidence: "supported" | "not_supported" | "too_few_rows" | "not_tested";
};

const EVIDENCE: Record<Mode["evidence"], string> = {
  supported: "Verified on held-out rows",
  not_supported: "Not verified: the held-out rows don't support it",
  too_few_rows: "Not verified: too few held-out rows match",
  not_tested: "Not verified: never tested on held-out rows",
};

/** Lists the newest first. Only a proposal has a button, and only the user can press it. */
export function showModes(
  section: HTMLElement,
  modes: Mode[],
  onConfirm: (mode: Mode) => void,
): void {
  section.hidden = modes.length === 0;
  const focused = document.activeElement?.closest<HTMLElement>("li");
  const heldId = focused && section.contains(focused) ? focused.dataset.mode : undefined;
  section.querySelector("ul")?.replaceChildren(
    ...modes.toReversed().map((mode) => {
      const item = document.createElement("li");
      item.dataset.mode = mode.mode_id;
      item.tabIndex = -1; // so that the focus can go here when the button is gone
      const lines = [mode.name, `${EVIDENCE[mode.evidence]}. Severity: ${mode.severity}.`];
      if (mode.notes) lines.push(mode.notes);
      if (mode.status === "confirmed") lines.push("Confirmed by you");
      for (const text of lines) {
        const line = document.createElement("p");
        line.dir = "auto";
        line.textContent = text;
        item.append(line);
      }
      if (mode.status === "proposed") {
        const button = document.createElement("button");
        button.type = "button";
        button.textContent = "Confirm";
        button.setAttribute("aria-label", `Confirm ${mode.name}`);
        button.addEventListener("click", () => {
          // Not `disabled`, which would drop the focus while the server answers.
          if (button.getAttribute("aria-disabled") === "true") return;
          button.setAttribute("aria-disabled", "true");
          onConfirm(mode);
        });
        item.append(button);
      }
      return item;
    }),
  );
  if (heldId === undefined) return;
  // Someone who uses the keyboard was in this list, and would otherwise start at the top again.
  const items = [...section.querySelectorAll("li")];
  const item = items.find((other) => other.dataset.mode === heldId);
  (item?.querySelector("button") ?? item)?.focus({ preventScroll: true });
}
