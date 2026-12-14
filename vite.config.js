import { defineConfig } from "vite";
import { resolve } from "node:path";
import tailwindcss from "@tailwindcss/vite";
export default defineConfig({
  root: "web",
  plugins: [tailwindcss()],
  server: {
    fs: { allow: [resolve("web"), resolve("node_modules")] },
    proxy: { "/api": "http://127.0.0.1:8000" },
  },
});
