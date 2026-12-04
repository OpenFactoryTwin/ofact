// SPDX-License-Identifier: Apache-2.0
// This file was developed with AI assistance.
import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

export default defineConfig({
  // relative asset URLs so the served bundle works under /fv/react/ (ADR 0015)
  base: "./",
  plugins: [react()],
  server: {
    port: 3000,
    strictPort: true,
    hmr: true,
  },
  build: {
    outDir: "dist",
  },
});
