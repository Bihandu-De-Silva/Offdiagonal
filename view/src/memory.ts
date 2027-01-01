import type { ColourBy } from "./groups";
import { MAP_MAX, MAX_ZOOM, type View } from "./transform";

/** What the chat app keeps for this map, if it can. The selection is on the server instead. */
export type Memory = { version: 1; run_id: string; zoom: number; x: number; y: number; by: ColourBy };

export function remember(run: string, { zoom, x, y }: View, by: ColourBy): Memory {
  return { version: 1, run_id: run, zoom, x, y, by };
}

const within = (value: unknown, low: number, high: number) =>
  typeof value === "number" && value >= low && value <= high;

/** Checks what came back, which another version may have written. */
export function recall(saved: unknown, run: string): Memory | undefined {
  const memory = saved as Partial<Memory> | null | undefined;
  if (memory?.version !== 1 || memory.run_id !== run) return undefined;
  const fits =
    within(memory.zoom, 1, MAX_ZOOM) &&
    within(memory.x, 0, MAP_MAX) &&
    within(memory.y, 0, MAP_MAX) &&
    (memory.by === "y_true" || memory.by === "y_pred" || memory.by === "change");
  return fits ? (memory as Memory) : undefined;
}
