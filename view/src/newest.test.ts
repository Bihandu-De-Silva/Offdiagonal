import { expect, test, vi } from "vitest";
import { isNewer, watchForNewer, type Channel, type Stamp } from "./newest";

/** Channels that reach each other at once, like BroadcastChannel but without the waiting. */
function connect(count: number): Channel[] {
  const channels: Channel[] = Array.from({ length: count }, () => ({
    onmessage: null,
    postMessage(data) {
      for (const other of channels) {
        if (other !== this) other.onmessage?.(new MessageEvent("message", { data }));
      }
    },
  }));
  return channels;
}

function openMaps(stamps: Stamp[]): boolean[] {
  const channels = connect(stamps.length);
  const calls = stamps.map(() => vi.fn());
  stamps.forEach((stamp, n) => watchForNewer(stamp, calls[n] ?? vi.fn(), channels[n]));
  return calls.map(({ mock }) => mock.calls.length > 0);
}

const first = { created_at: 1, seq: 5 };
const second = { created_at: 2, seq: 0 };
const third = { created_at: 2, seq: 1 };

test("time decides, and the number settles a tie", () => {
  expect(isNewer(second, first)).toBe(true);
  expect(isNewer(third, second)).toBe(true);
  expect(isNewer(second, third)).toBe(false);
  expect(isNewer(first, first)).toBe(false);
});

test("only the newest map stays on, in whatever order they start", () => {
  expect(openMaps([first, second, third])).toEqual([true, true, false]);
  expect(openMaps([third, first, second])).toEqual([false, true, true]);
});

test("one map in two places stays on in both", () => {
  expect(openMaps([first, { ...first }])).toEqual([false, false]);
});

test("a message that makes no sense is ignored", () => {
  const [channel, other] = connect(2);
  const onNewer = vi.fn();
  watchForNewer(first, onNewer, channel);
  for (const message of [null, "x", { created_at: "9", seq: 1 }]) other?.postMessage(message);
  expect(onNewer).not.toHaveBeenCalled();
});
