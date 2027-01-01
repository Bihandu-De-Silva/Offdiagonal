import { expect, test, vi } from "vitest";
import { clustersFrom, markCluster, showClusters, type ClusterList } from "./clusters";
import type { Points } from "./points";

const LIST: ClusterList = {
  clusters: [
    { cluster_id: 7, name: "<b>refund</b>", n_rows: 40, n_errors: 20 },
    { cluster_id: 0, name: "group 1", n_errors: 1 },
  ],
  n_clusters: 2,
};

function show(list: ClusterList, onSelect: (cluster: number) => void = () => undefined): HTMLElement {
  const section = document.createElement("section");
  section.append(document.createElement("p"), document.createElement("ul"));
  showClusters(section, list, onSelect);
  return section;
}

const texts = (section: HTMLElement) =>
  [...section.querySelectorAll("button")].map((button) => button.textContent);

test("each cluster is a button with its name as text and its numbers", () => {
  expect(texts(show(LIST))).toEqual([
    "<b>refund</b> 20 of 40 rows wrong (50.0%)",
    "group 1 1 error",
  ]);
});

test("a button selects its cluster, and only the selected one is marked", () => {
  const select = vi.fn();
  const section = show(LIST, select);
  section.querySelector("button")?.click();
  expect(select).toHaveBeenCalledExactlyOnceWith(7);
  const pressed = () =>
    [...section.querySelectorAll("button")].map((button) => button.getAttribute("aria-pressed"));
  markCluster(section, 0);
  expect(pressed()).toEqual(["false", "true"]);
  markCluster(section, undefined);
  expect(pressed()).toEqual(["false", "false"]);
});

test("it says when clusters are left out, and hides when there are none", () => {
  expect(show({ ...LIST, n_clusters: 34 }).textContent).toContain("The 2 with the most errors, of 34.");
  expect(show({ clusters: [], n_clusters: 0 }).hidden).toBe(true);
});

test("without names from the server, clusters are listed by their errors", () => {
  const points = { cluster: [0, 7, 7, -1, 3], error: [1, 1, 1, 1, 0] } as Points;
  expect(clustersFrom(points)).toEqual({
    clusters: [
      { cluster_id: 7, name: "group 8", n_errors: 2 },
      { cluster_id: 0, name: "group 1", n_errors: 1 },
      { cluster_id: 3, name: "group 4", n_errors: 0 },
    ],
    n_clusters: 3,
  });
});
