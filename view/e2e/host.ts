import { readFileSync } from "node:fs";
import type { Page } from "@playwright/test";
import contract from "./contract.json" with { type: "json" };

/** The built view, exactly as the Python package ships it. Run `npm run build` first. */
const VIEW_FILE = new URL("../../src/offdiagonal/static/map.html", import.meta.url);

/** What a strict chat app allows: the page's own code, and no address at all to connect to. */
const POLICY = "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'";

export const RUN = "run_0000000000000001";

export type Message = { id?: number; method: string; params: Record<string, unknown> };

export type Options = {
  /** What the chat app says it can do. */
  capabilities?: Record<string, object>;
  displayMode?: "inline" | "fullscreen";
  /** Answers get_map_points. The default answers at once with the points in contract.json. */
  points?: () => object;
  /** A text that shows the view has started. */
  started?: string;
  /** Answers save_selection. The default answers at once with the numbers in contract.json. */
  save?: () => Promise<Record<string, unknown>>;
  /** What get_map_state answers. The view asks again every few seconds. */
  state?: () => object;
};

/** Everything the server sends back has text for the agent and data for the view. */
export const toolResult = (data: object) => ({
  content: [{ type: "text", text: "for the agent" }],
  structuredContent: data,
});

export const toolError = (text: string) => ({ isError: true, content: [{ type: "text", text }] });

/**
 * A small fake chat app: a page that holds the view in a sandbox and speaks the MCP Apps
 * messages with it. It is written by hand and not with the SDK, so that a mistake the SDK makes
 * on both sides would still show.
 *
 * Returns the messages the view has sent, apart from the ones about starting up and its size,
 * and get_map_state, which it repeats all the time.
 */
export async function openInHost(page: Page, options: Options = {}): Promise<Message[]> {
  const {
    capabilities = { serverTools: {}, updateModelContext: { text: {} }, message: { text: {} } },
    displayMode = "fullscreen",
    points = () => toolResult(contract.get_map_points),
    started = "1,000 rows, 140 errors",
    save = () => Promise.resolve(toolResult(contract.save_selection)),
    state = () => toolResult({ failure_modes: [] }),
  } = options;
  const sent: Message[] = [];

  await page.exposeFunction("answer", async (message: Message): Promise<unknown> => {
    if (message.method === "ui/initialize") {
      return {
        protocolVersion: message.params.protocolVersion,
        hostInfo: { name: "fake-host", version: "1.0.0" },
        hostCapabilities: capabilities,
        hostContext: {
          theme: "light",
          displayMode,
          availableDisplayModes: ["inline", "fullscreen"],
        },
      };
    }
    if (message.method === "ui/notifications/size-changed") return undefined;
    if (message.method === "ui/notifications/initialized") return undefined;
    if (message.params.name === "get_map_state") return state();
    sent.push(message);
    if (message.method !== "tools/call") return {};
    if (message.params.name === "get_map_points") return points();
    if (message.params.name === "save_selection") return save();
    if (message.params.name === "confirm_failure_mode") {
      return toolResult({ ...contract.get_map_state.failure_modes[0], status: "confirmed" });
    }
    throw new Error(`The view called an unknown tool: ${String(message.params.name)}`);
  });

  await page.setContent(
    `<style>body { margin: 0 } iframe { border: 0; width: 100vw; height: 100vh }</style>
     <iframe sandbox="allow-scripts"></iframe>`,
  );
  const html = readFileSync(VIEW_FILE, "utf-8").replace(
    "<head>",
    () => `<head><meta http-equiv="Content-Security-Policy" content="${POLICY}">`,
  );
  await page.evaluate(
    ({ html, run }) => {
      const frame = document.querySelector("iframe") as HTMLIFrameElement;
      const answer = (window as unknown as { answer: (message: unknown) => Promise<unknown> })
        .answer;
      const post = (message: object) =>
        frame.contentWindow?.postMessage({ jsonrpc: "2.0", ...message }, "*");
      window.addEventListener("message", (event) => {
        const message = event.data as { id?: number; method?: string };
        if (event.source !== frame.contentWindow || !message.method) return;
        void answer(message).then((result) => {
          if (message.id !== undefined) post({ id: message.id, result });
          if (message.method !== "ui/notifications/initialized") return;
          post({ method: "ui/notifications/tool-input", params: { arguments: { run_id: run } } });
          post({
            method: "ui/notifications/tool-result",
            params: { content: [], structuredContent: { run_id: run, created_at: 1 } },
          });
        });
      });
      frame.srcdoc = html;
    },
    { html, run: RUN },
  );
  await page.frameLocator("iframe").getByText(started).waitFor();
  return sent;
}
