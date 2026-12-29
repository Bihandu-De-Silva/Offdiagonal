import {
  App,
  applyDocumentTheme,
  applyHostStyleVariables,
  type McpUiHostContext,
} from "@modelcontextprotocol/ext-apps";
import type { Page } from "./points";

export type Saved = { selection_id: string; n_rows: number; n_errors: number };

/** The middle quarter of the map. Issue 11 replaces it with a real lasso. */
const MIDDLE_SQUARE = [
  [1024, 1024],
  [3072, 1024],
  [3072, 3072],
  [1024, 3072],
];

const app = new App(
  { name: "offdiagonal-map", version: "0.0.1" },
  { availableDisplayModes: ["inline", "fullscreen"] },
);

type CallResult = Awaited<ReturnType<typeof app.callServerTool>>;

export type Handlers = {
  onRun: (runId: string) => void;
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
export async function connect({ onRun, onFailure, onContext }: Handlers): Promise<void> {
  // Handlers go first, or a message that arrives during connect() is missed.
  app.ontoolinput = ({ arguments: input }) => {
    if (typeof input?.run_id === "string") onRun(input.run_id);
  };
  app.ontoolresult = (result) => {
    const stamp = result.structuredContent as { run_id?: string } | undefined;
    if (result.isError) onFailure(textOf(result));
    else if (stamp?.run_id) onRun(stamp.run_id);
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

export async function selectMiddleSquare(runId: string): Promise<Saved> {
  const region = { kind: "polygon", points: MIDDLE_SQUARE };
  return (await callTool("save_selection", { run_id: runId, region })) as Saved;
}

/** Tells the agent what is selected. It reads this with the user's next message. */
export async function shareSelection(saved: Saved): Promise<void> {
  await app.updateModelContext({
    content: [
      {
        type: "text",
        text:
          `User selected ${saved.n_rows} rows (${saved.n_errors} errors) on the error map: ` +
          `${saved.selection_id}. Call describe_selection to see them.`,
      },
    ],
  });
}

export async function askAbout(saved: Saved): Promise<void> {
  const result = await app.sendMessage({
    role: "user",
    content: [{ type: "text", text: `Describe the selection ${saved.selection_id}.` }],
  });
  if (result.isError) throw new Error("The host did not post the message.");
}

/** Returns whether the host did it. It may refuse. */
export async function openFullscreen(): Promise<boolean> {
  return (await app.requestDisplayMode({ mode: "fullscreen" })).mode === "fullscreen";
}
