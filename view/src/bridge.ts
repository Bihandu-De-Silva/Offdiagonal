import {
  App,
  applyDocumentTheme,
  applyHostStyleVariables,
  type McpUiHostCapabilities,
  type McpUiHostContext,
} from "@modelcontextprotocol/ext-apps";

export type Saved = { selection_id: string; n_rows: number; n_errors: number };
export type Feature = { name: string; supported: boolean };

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

let runId: string | undefined;

function applyContext(context: McpUiHostContext | undefined): void {
  if (context?.theme) applyDocumentTheme(context.theme);
  if (context?.styles?.variables) applyHostStyleVariables(context.styles.variables);
}

/** Resolves once the host has answered. `onRun` fires when the tool result arrives. */
export async function connect(onRun: () => void): Promise<void> {
  // Handlers go first, or a result that arrives during connect() is missed.
  app.ontoolresult = (result) => {
    const stamp = result.structuredContent as { run_id?: string } | undefined;
    if (!stamp?.run_id) return;
    runId = stamp.run_id;
    onRun();
  };
  app.onhostcontextchanged = applyContext;
  await app.connect();
  applyContext(app.getHostContext());
}

export function hostName(): string {
  const host = app.getHostVersion();
  return host ? `${host.name} ${host.version}` : "an unnamed host";
}

export function listFeatures(
  capabilities: McpUiHostCapabilities | undefined,
  context: McpUiHostContext | undefined,
): Feature[] {
  return [
    { name: "Calling server tools", supported: capabilities?.serverTools !== undefined },
    { name: "Updating the agent's context", supported: capabilities?.updateModelContext !== undefined },
    { name: "Posting a message", supported: capabilities?.message !== undefined },
    { name: "Fullscreen", supported: context?.availableDisplayModes?.includes("fullscreen") ?? false },
    { name: "Remembering view state", supported: capabilities?.viewState !== undefined },
  ];
}

export function features(): Feature[] {
  return listFeatures(app.getHostCapabilities(), app.getHostContext());
}

export async function selectMiddleSquare(): Promise<Saved> {
  if (!runId) throw new Error("The map has not received its run yet.");
  const result = await app.callServerTool({
    name: "save_selection",
    arguments: { run_id: runId, region: { kind: "polygon", points: MIDDLE_SQUARE } },
  });
  if (result.isError) throw new Error("The server could not save the selection.");
  return result.structuredContent as Saved;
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

/** Returns the mode the host actually switched to, which may not be the one asked for. */
export async function openFullscreen(): Promise<string> {
  return (await app.requestDisplayMode({ mode: "fullscreen" })).mode;
}
