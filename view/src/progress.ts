const POLL_MS = 3_000;

/** What to show while the run is being prepared, or undefined if the error is about anything else. */
export function progressIn(error: unknown): string | undefined {
  if (!(error instanceof Error)) return undefined;
  // The last sentence of the server's message tells the agent what to do, not the user.
  return /RUN_NOT_READY: (.+?)(?: Call get_run .*)?$/s.exec(error.message)?.[1];
}

/** Tries until the run is ready. Any other error ends it, such as a run that failed. */
export async function whenReady<T>(
  attempt: () => Promise<T>,
  onProgress: (text: string) => void,
  pause = () => new Promise<void>((resolve) => setTimeout(resolve, POLL_MS)),
): Promise<T> {
  for (;;) {
    try {
      return await attempt();
    } catch (error) {
      const progress = progressIn(error);
      if (progress === undefined) throw error;
      onProgress(progress);
    }
    await pause();
  }
}
