import { readFileSync } from "node:fs";
import { expect, test } from "vitest";
import { CORRECT_ALPHA } from "./render";

/** Reads the palette from the stylesheet, so a colour can't be changed without these checks. */
const CSS = readFileSync("src/style.css", "utf-8");

type Colour = [number, number, number];

/** The light palette comes first, and then the dark one twice. */
function read(name: string): string[] {
  return [...CSS.matchAll(new RegExp(`--${name}: (#[0-9a-f]{6});`, "g"))].map((match) => match[1] ?? "");
}
const palette = (theme: number) => [1, 2, 3, 4, 5, 6, 7, 8].map((n) => read(`group-${n}`)[theme] ?? "");

const linear = (hex: string): Colour =>
  [1, 3, 5].map((at) => {
    const value = parseInt(hex.slice(at, at + 2), 16) / 255;
    return value <= 0.04045 ? value / 12.92 : ((value + 0.055) / 1.055) ** 2.4;
  }) as Colour;

/** WCAG 2.2, "contrast ratio". */
function contrast(one: string, other: string): number {
  const [low = 0, high = 0] = [one, other]
    .map((hex) => {
      const [r, g, b] = linear(hex);
      return 0.2126 * r + 0.7152 * g + 0.0722 * b;
    })
    .sort((a, b) => a - b);
  return (high + 0.05) / (low + 0.05);
}

/** What is seen where a colour is drawn on a surface without covering it fully. */
function blend(colour: string, surface: string, alpha: number): string {
  const parts = (hex: string) => [1, 3, 5].map((at) => parseInt(hex.slice(at, at + 2), 16));
  const under = parts(surface);
  const mixed = parts(colour).map((value, n) => value * alpha + (under[n] ?? 0) * (1 - alpha));
  return `#${mixed.map((value) => Math.round(value).toString(16).padStart(2, "0")).join("")}`;
}

/** A chat app may set its own background. These are a warm white and a lighter black. */
const TINTED = ["#f5f4ef", "#30302e"];

const times = (matrix: Colour[], [r, g, b]: Colour): Colour =>
  matrix.map(([x, y, z]) => x * r + y * g + z * b) as Colour;

/** What people who can't see red, or green, see instead (Machado and others, 2009). */
const PROTANOPIA: Colour[] = [
  [0.152286, 1.052583, -0.204868],
  [0.114503, 0.786281, 0.099216],
  [-0.003882, -0.048116, 1.051998],
];
const DEUTERANOPIA: Colour[] = [
  [0.367322, 0.860646, -0.227968],
  [0.280085, 0.672501, 0.047413],
  [-0.01182, 0.04294, 0.968881],
];

/** OKLab, in which equal distances look about equally different. */
function lab(colour: Colour): Colour {
  const cones = times(
    [
      [0.4122214708, 0.5363325363, 0.0514459929],
      [0.2119034982, 0.6806995451, 0.1073969566],
      [0.0883024619, 0.2817188376, 0.6299787005],
    ],
    colour,
  ).map(Math.cbrt) as Colour;
  return times(
    [
      [0.2104542553, 0.793617785, -0.0040720468],
      [1.9779984951, -2.428592205, 0.4505937099],
      [0.0259040371, 0.7827717662, -0.808675766],
    ],
    cones,
  );
}

/** The distance between the two colours that look most alike, from 0 to 100. */
function closest(colours: string[], sight?: Colour[]): number {
  const places = colours.map((hex) => {
    const seen = sight ? times(sight, linear(hex)) : linear(hex);
    return lab(seen.map((value) => Math.min(Math.max(value, 0), 1)) as Colour);
  });
  return Math.min(
    ...places.flatMap((a, n) =>
      places.slice(n + 1).map((b) => 100 * Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2])),
    ),
  );
}

for (const [theme, name] of ["light", "dark"].entries()) {
  test(`${name}: text and points stand out from the background (WCAG AA)`, () => {
    const surface = read("surface")[theme] ?? "";
    expect(contrast(read("ink")[theme] ?? "", surface)).toBeGreaterThan(4.5);
    expect(contrast(read("ink-soft")[theme] ?? "", surface)).toBeGreaterThan(4.5);
    const correct = blend(read("ink-soft")[theme] ?? "", surface, CORRECT_ALPHA);
    expect(contrast(correct, surface)).toBeGreaterThan(3);
    for (const background of [surface, TINTED[theme] ?? ""]) {
      for (const colour of palette(theme)) {
        expect(contrast(colour, background), `${colour} on ${background}`).toBeGreaterThan(3);
      }
    }
  });

  // Any two colours can lie side by side on the map, so every pair counts.
  test(`${name}: no two colours look alike, also to people who are colour-blind`, () => {
    expect(closest(palette(theme))).toBeGreaterThan(15);
    expect(closest(palette(theme), PROTANOPIA)).toBeGreaterThan(8);
    expect(closest(palette(theme), DEUTERANOPIA)).toBeGreaterThan(8);
  });
}

test("the dark palette is the same in both places", () => {
  for (const n of [1, 2, 3, 4, 5, 6, 7, 8]) {
    const [, system, chosen] = read(`group-${n}`);
    expect(chosen).toBe(system);
  }
});
