/** What get_thumbnails returns. */
export type Thumbnails = {
  images: { jpeg: string; y_true: string; y_pred: string; is_error: boolean }[];
  /** Why there are none, or empty. */
  note: string;
};

/**
 * Shows the images with their labels beside the map.
 *
 * They are decoded in memory and painted. An <img> would need the chat app to allow it, and not
 * every one does. `isCurrent` says whether the selection is still the same after that.
 */
export async function showThumbnails(
  root: HTMLElement,
  { images, note }: Thumbnails,
  isCurrent: () => boolean,
): Promise<void> {
  const pictures = await Promise.all(images.map(({ jpeg }) => decode(jpeg)));
  if (!isCurrent()) return;
  const figures = images.flatMap(({ y_true, y_pred, is_error }, n) => {
    const picture = pictures[n];
    if (!picture) return [];
    const canvas = document.createElement("canvas");
    canvas.width = picture.width;
    canvas.height = picture.height;
    canvas.getContext("2d")?.drawImage(picture, 0, 0);
    const caption = document.createElement("figcaption");
    caption.dir = "auto";
    caption.textContent = is_error ? `${y_true} → ${y_pred}` : y_true;
    // The caption is enough for a screen reader. Nobody knows what the picture shows.
    canvas.setAttribute("aria-hidden", "true");
    const figure = document.createElement("figure");
    figure.dataset.error = String(is_error);
    figure.append(canvas, caption);
    return [figure];
  });
  const heading = document.createElement("p");
  heading.textContent = figures.length ? "Images in the selection. An arrow marks an error." : note;
  root.replaceChildren(heading, ...figures);
  root.hidden = !heading.textContent;
}

async function decode(jpeg: string): Promise<ImageBitmap | undefined> {
  try {
    const bytes = Uint8Array.from(atob(jpeg), (char) => char.charCodeAt(0));
    return await createImageBitmap(new Blob([bytes], { type: "image/jpeg" }));
  } catch {
    return undefined;
  }
}
