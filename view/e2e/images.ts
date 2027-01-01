import contract from "./contract.json" with { type: "json" };
import { toolResult, type Options } from "./host";
import jpegs from "./images.json" with { type: "json" };

export { jpegs };

/** Six images: errors and correct ones in turn, as the server sends them. */
export const IMAGES: Options = {
  points: () => toolResult({ ...contract.get_map_points, kind: "image", labels: ["cat", "dog"] }),
  thumbnails: () =>
    toolResult({
      ...contract.get_thumbnails,
      images: Array.from({ length: 6 }, (_, n) => ({
        ...contract.get_thumbnails.images[0],
        jpeg: jpegs[n % jpegs.length],
        y_pred: n % 2 ? "cat" : "dog",
        is_error: n % 2 === 0,
      })),
    }),
};
