import { expect, test } from "vitest";
import { listFeatures } from "./bridge";

function supported(...args: Parameters<typeof listFeatures>): string[] {
  return listFeatures(...args)
    .filter((feature) => feature.supported)
    .map((feature) => feature.name);
}

test("a host that declares nothing supports nothing", () => {
  expect(supported(undefined, undefined)).toEqual([]);
});

test("an empty capability object counts as support", () => {
  expect(supported({ serverTools: {}, message: {} }, {})).toEqual([
    "Calling server tools",
    "Posting a message",
  ]);
});

test("fullscreen comes from the display modes the host offers", () => {
  expect(supported({}, { availableDisplayModes: ["inline"] })).toEqual([]);
  expect(supported({}, { availableDisplayModes: ["inline", "fullscreen"] })).toEqual(["Fullscreen"]);
});
