import type { Points } from "./points";

/** A cluster as get_run reports it. The numbers are of the explore half. */
export type Cluster = {
  cluster_id: number;
  name: string;
  /** Missing if get_run could not be asked: the map draws only a sample of the correct rows. */
  n_rows?: number;
  n_errors: number;
};

export type ClusterList = { clusters: Cluster[]; n_clusters: number };

/** The server names no more than this either. */
const MAX_LISTED = 20;

/**
 * The list without names, for a chat app that doesn't let the view call get_run. All errors are
 * on the map, so they can be counted here. The rows can't.
 */
export function clustersFrom(points: Points): ClusterList {
  const errors = new Map<number, number>();
  points.cluster.forEach((cluster, n) => {
    if (cluster >= 0) errors.set(cluster, (errors.get(cluster) ?? 0) + (points.error[n] ?? 0));
  });
  const clusters = [...errors]
    .map(([cluster_id, n_errors]) => ({ cluster_id, name: `group ${cluster_id + 1}`, n_errors }))
    .sort((a, b) => b.n_errors - a.n_errors || a.cluster_id - b.cluster_id);
  return { clusters: clusters.slice(0, MAX_LISTED), n_clusters: clusters.length };
}

function describe({ n_rows, n_errors }: Cluster): string {
  const errors = n_errors.toLocaleString("en");
  if (!n_rows) return `${errors} ${n_errors === 1 ? "error" : "errors"}`;
  const rate = ((100 * n_errors) / n_rows).toFixed(1);
  return `${errors} of ${n_rows.toLocaleString("en")} rows wrong (${rate}%)`;
}

/**
 * Lists the clusters as buttons. This is how someone selects without a mouse, so a button makes
 * exactly the same selection as a click on the map.
 */
export function showClusters(
  section: HTMLElement,
  { clusters, n_clusters }: ClusterList,
  onSelect: (cluster: number) => void,
): void {
  section.hidden = clusters.length === 0;
  const note = section.querySelector("p");
  if (note) {
    note.textContent =
      clusters.length < n_clusters
        ? `The ${clusters.length} with the most errors, of ${n_clusters}.`
        : "Most errors first.";
  }
  section.querySelector("ul")?.replaceChildren(
    ...clusters.map((cluster) => {
      const name = document.createElement("span");
      name.dir = "auto";
      name.textContent = cluster.name;
      const numbers = document.createElement("span");
      numbers.textContent = describe(cluster);
      const button = document.createElement("button");
      button.type = "button";
      button.dataset.cluster = String(cluster.cluster_id);
      button.setAttribute("aria-pressed", "false");
      button.append(name, " ", numbers); // the space keeps the two apart when read aloud
      button.addEventListener("click", () => onSelect(cluster.cluster_id));
      const item = document.createElement("li");
      item.append(button);
      return item;
    }),
  );
}

/** Marks the cluster that is selected now, or none. */
export function markCluster(section: HTMLElement, selected: number | undefined): void {
  for (const button of section.querySelectorAll("button")) {
    button.setAttribute("aria-pressed", String(button.dataset.cluster === String(selected)));
  }
}
