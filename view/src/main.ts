import { showMessage } from "./message";

const root = document.querySelector<HTMLElement>("#app");
if (!root) throw new Error("index.html has no #app element");
showMessage(root, "The error map will appear here.");
