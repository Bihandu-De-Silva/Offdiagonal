/** When the server opened a map. It is in the chat's history, so a reopened chat has it too. */
export type Stamp = { created_at: number; seq: number };

/** The part of a BroadcastChannel that is used here. */
export type Channel = {
  postMessage: (message: unknown) => void;
  onmessage: ((event: MessageEvent) => void) | null;
};

const CHANNEL = "offdiagonal-map";

export function isNewer(one: Stamp, other: Stamp): boolean {
  if (one.created_at !== other.created_at) return one.created_at > other.created_at;
  return one.seq > other.seq;
}

function readStamp(data: unknown): Stamp | undefined {
  const { created_at, seq } = (data ?? {}) as Partial<Record<keyof Stamp, unknown>>;
  if (typeof created_at !== "number" || typeof seq !== "number") return undefined;
  return { created_at, seq };
}

/**
 * Finds out whether a newer map is open in the same chat, and calls `onNewer` if so.
 *
 * Every map tells the others when it was opened, and answers one that is older than itself. Two
 * maps with the same stamp are one map shown in two places, such as the chat and the side panel,
 * so both keep working. In a chat app that keeps its views fully apart, they can't hear each
 * other, and every map stays on.
 */
export function watchForNewer(mine: Stamp, onNewer: () => void, channel = open()): void {
  if (!channel) return;
  channel.onmessage = ({ data }) => {
    const theirs = readStamp(data);
    if (!theirs) return;
    if (isNewer(theirs, mine)) onNewer();
    else if (isNewer(mine, theirs)) channel.postMessage(mine);
  };
  channel.postMessage(mine);
}

function open(): Channel | undefined {
  try {
    return new BroadcastChannel(CHANNEL);
  } catch {
    return undefined;
  }
}
