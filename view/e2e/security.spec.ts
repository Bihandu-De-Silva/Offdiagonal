import { readFileSync } from "node:fs";
import { expect, test } from "@playwright/test";
import { view } from "./actions";
import contract from "./contract.json" with { type: "json" };
import { openInHost, toolError, toolResult } from "./host";

const BUNDLE = readFileSync(
  new URL("../../src/offdiagonal/static/map.html", import.meta.url),
  "utf-8",
);

/** Ways to turn a text into code or into elements. */
const DANGEROUS =
  /\beval\(|\bFunction\(|\bFunction`|innerHTML|outerHTML|insertAdjacentHTML|document\.write|createContextualFragment|setHTMLUnsafe|parseFromString|srcdoc|javascript:/g;

test("the built view has no way to turn data into code or markup", () => {
  // zod, inside the MCP library, has one of these to find out whether it may make code. It never
  // sees any data: the text it tries to run is empty.
  const probe = "try{return Function(``),!0}catch{return!1}";
  expect(BUNDLE.split(probe)).toHaveLength(2);
  expect(BUNDLE.replace(probe, "").match(DANGEROUS)).toBeNull();
});

test("the built view loads nothing from elsewhere", () => {
  const tags = BUNDLE.replace(/<(script|style)\b([^>]*)>[\s\S]*?<\/\1>/g, "<$1$2>");
  expect(tags).toContain("<script");
  expect(tags).not.toMatch(/\b(src|href|action)=|@import|url\(/i);
  const styles = [...BUNDLE.matchAll(/<style\b[^>]*>([\s\S]*?)<\/style>/g)].map((match) => match[1]);
  expect(styles.join()).not.toMatch(/@import|url\(/i);
});

const attack = (place: string) =>
  `${place}<img src=x onerror="document.body.id='hacked'"><script>document.body.id='hacked'</script><a href="https://evil.example">x</a>`;
const OWN = "img, a, iframe, object, embed, form, svg, link, base, body script, #hacked";

test("markup in every text from the server is shown as text", async ({ page }) => {
  const [mode] = contract.get_map_state.failure_modes;
  const count = (selector: string) => view(page).locator(selector).count();
  await openInHost(page, {
    points: () => toolResult({ ...contract.get_map_points, labels: [attack("L0"), attack("L1")] }),
    state: () =>
      toolResult({
        ...contract.get_map_state,
        failure_modes: [{ ...mode, name: attack("Name"), notes: attack("Notes") }],
      }),
    save: () => Promise.resolve(toolError(attack("Broken"))),
  });
  for (const text of ["L0<img", "L1<img", "Name<img", "Notes<img"]) {
    await expect(view(page).getByText(text).first()).toBeVisible();
  }
  await view(page).locator("canvas").click();
  await expect(view(page).getByText("Broken<img")).toBeVisible();
  expect(await count(OWN)).toBe(0);
});

test("markup in an error that stops the map is shown as text", async ({ page }) => {
  await openInHost(page, {
    points: () => toolError(`Error executing tool get_map_points: RUN_FAILED: ${attack("Why")}`),
    started: "could not be loaded",
  });
  await expect(view(page).getByText("Why<img")).toBeVisible();
  expect(await view(page).locator(OWN).count()).toBe(0);
});
