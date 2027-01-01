import {
  App,
  applyDocumentTheme,
  applyHostStyleVariables,
  type McpUiHostContext,
} from "@modelcontextprotocol/ext-apps";
import type { ClusterList } from "./clusters";
import type { Mode } from "./modes";
import type { Page } from "./points";
import type { Stamp } from "./newest";
import type { Region, Saved } from "./selection";
import type { Thumbnails } from "./thumbnails";

const app = new App(
  { name: "offdiagonal-map", version: "1.0.0" },
  { availableDisplayModes: ["inline", "fullscreen"] },
);

type CallResult = Awaited<ReturnType<typeof app.callServerTool>>;

export type Handlers = {
  onRun: (runId: string) => void;
  onStamp: (stamp: Stamp) => void;
  onFailure: (reason: string) => void;
  /** The theme, colours or display mode may have changed. */
  onContext: () => void;
};

function applyContext(context: McpUiHostContext | undefined): void {
  if (context?.theme) applyDocumentTheme(context.theme);
  if (context?.styles?.variables) applyHostStyleVariables(context.styles.variables);
}

function textOf(result: Pick<CallResult, "content">): string {
  return result.content.map((block) => (block.type === "text" ? block.text : "")).join(" ");
}

/**
 * Resolves once the host has answered. `onRun` may fire twice for one run.
 *
 * Claude Desktop loads the view again when it moves to the side panel, so nothing may depend on
 * having seen an earlier message. The run ID is in both the tool's input and its result, and
 * either one is enough to load the map.
 */
export async function connect({ onRun, onStamp, onFailure, onContext }: Handlers): Promise<void> {
  // Handlers go first, or a message that arrives during connect() is missed.
  app.ontoolinput = ({ arguments: input }) => {
    if (typeof input?.run_id === "string") onRun(input.run_id);
  };
  app.ontoolresult = (result) => {
    const stamp = result.structuredContent as
      (Partial<Stamp> & { run_id?: string }) | undefined;
    if (result.isError) onFailure(textOf(result));
    else if (stamp?.run_id) onRun(stamp.run_id);
    // Maps opened before version 0.3 have no seq.
    if (stamp?.created_at) onStamp({ created_at: stamp.created_at, seq: stamp.seq ?? 0 });
  };
  app.onhostcontextchanged = (context) => {
    applyContext(context);
    onContext();
  };
  await app.connect();
  applyContext(app.getHostContext());
  onContext();
}

/**
 * Whether to show the full set of controls: in fullscreen, and in a chat app that has none.
 *
 * Otherwise the view is a small preview in the chat, with one button to open it.
 */
export function isLarge(): boolean {
  const context = app.getHostContext();
  const canGrow = context?.availableDisplayModes?.includes("fullscreen") ?? false;
  return context?.displayMode === "fullscreen" || !canGrow;
}

async function callTool(name: string, input: Record<string, unknown>): Promise<unknown> {
  const result = await app.callServerTool({ name, arguments: input });
  if (result.isError) throw new Error(textOf(result));
  if (!result.structuredContent) throw new Error(`The host passed on no data from ${name}.`);
  return result.structuredContent;
}

export async function fetchPage(runId: string, cursor: number): Promise<Page> {
  return (await callTool("get_map_points", { run_id: runId, cursor })) as Page;
}

export async function saveSelection(runId: string, region: Region): Promise<Saved> {
  return (await callTool("save_selection", { run_id: runId, region })) as Saved;
}

/** Small copies of some images in a selection. Only for a run of images. */
export async function fetchThumbnails(runId: string, selectionId: string): Promise<Thumbnails> {
  const input = { run_id: runId, selection_id: selectionId };
  return (await callTool("get_thumbnails", input)) as Thumbnails;
}

/** What is stored about the run now. The selection is the newest one, or null. */
export type MapState = {
  failure_modes: Mode[];
  selection: (Saved & { region: Region | { kind: "rule" } }) | null;
};

export async function fetchState(runId: string): Promise<MapState> {
  return (await callTool("get_map_state", { run_id: runId })) as MapState;
}

/** The names and numbers of the clusters. The agent's tool has them, and a view may call it too. */
export async function fetchClusters(runId: string): Promise<ClusterList> {
  const { explore } = (await callTool("get_run", { run_id: runId })) as { explore: ClusterList };
  return { clusters: explore.clusters, n_clusters: explore.n_clusters };
}

export async function confirmMode(modeId: string): Promise<Mode> {
  return (await callTool("confirm_failure_mode", { mode_id: modeId })) as Mode;
}

/** What this chat app says it can do. Not every one can do either. */
export function hostSupport(): { contextUpdates: boolean; messages: boolean } {
  const capabilities = app.getHostCapabilities();
  return {
    contextUpdates: capabilities?.updateModelContext !== undefined,
    messages: capabilities?.message !== undefined,
  };
}

/** What the chat app kept from the last time this map was open. Claude Desktop keeps nothing. */
export function savedMemory(): unknown {
  return app.getHostContext()?.viewState;
}

export async function saveMemory(memory: Record<string, unknown>): Promise<void> {
  const support = app.getHostCapabilities()?.viewState;
  if (support && !support.readOnly) await app.setViewState(memory);
}

/** Gives the agent a text to read with the user's next message. It replaces the previous one. */
export async function updateContext(text: string): Promise<void> {
  await app.updateModelContext({ content: [{ type: "text", text }] });
}

/** Posts a message as the user, which makes the agent answer. */
export async function postMessage(text: string): Promise<void> {
  const result = await app.sendMessage({ role: "user", content: [{ type: "text", text }] });
  if (result.isError) throw new Error("the chat app did not post the message.");
}

/** Returns whether the host did it. It may refuse. */
export async function openFullscreen(): Promise<boolean> {
  return (await app.requestDisplayMode({ mode: "fullscreen" })).mode === "fullscreen";
}
