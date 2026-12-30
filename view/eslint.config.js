import js from "@eslint/js";
import { defineConfig, globalIgnores } from "eslint/config";
import tseslint from "typescript-eslint";

const useTextContent = "Dataset text is untrusted. Use textContent.";

export default defineConfig(
  globalIgnores(["dist", "test-results"]),
  js.configs.recommended,
  tseslint.configs.strict,
  {
    rules: {
      "no-eval": "error",
      "no-new-func": "error",
      "no-implied-eval": "error",
      "no-restricted-properties": [
        "error",
        { property: "innerHTML", message: useTextContent },
        { property: "outerHTML", message: useTextContent },
        { property: "insertAdjacentHTML", message: useTextContent },
        { object: "document", property: "write", message: useTextContent },
      ],
    },
  },
);
