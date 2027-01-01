/** What the whole view is doing (spec section 9.2). The stylesheet and the tests go by this. */
export type State =
  | "loading"
  | "processing"
  | "ready"
  | "drawing"
  | "saving"
  | "selected"
  | "error"
  | "superseded";

export type Facts = {
  /** A newer map is open in this chat. */
  superseded: boolean;
  failed: boolean;
  /** The run is still being prepared. */
  processing: boolean;
  loaded: boolean;
  drawing: boolean;
  saving: boolean;
  selected: boolean;
};

/**
 * Works the state out from what is true now, instead of moving from state to state. So no event,
 * in whatever order it arrives, can leave the view in a state that doesn't fit.
 */
export function stateOf(facts: Facts): State {
  if (facts.superseded) return "superseded";
  if (facts.failed) return "error";
  if (!facts.loaded) return facts.processing ? "processing" : "loading";
  if (facts.drawing) return "drawing";
  if (facts.saving) return "saving";
  return facts.selected ? "selected" : "ready";
}

/** What the user reads when something failed, and whether trying again could help. */
export function explainFailure(error: unknown): { text: string; canRetry: boolean } {
  const reason = error instanceof Error ? error.message : String(error);
  if (/NOT_FOUND: (no such run|there are no runs)/.test(reason)) {
    return { text: "This run no longer exists. Load the file again to make a new one.", canRetry: false };
  }
  // The tool's name and the code in front are for the agent.
  const words = reason.replace(/^(Error executing tool \w+: )?([A-Z_]+: )?/, "");
  return { text: `The map could not be loaded. ${words}`, canRetry: true };
}
