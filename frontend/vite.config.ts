import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";

export default defineConfig({
  base: "/admin/ui/",
  plugins: [react(), tailwindcss()],
  esbuild: {
    legalComments: "none",
  },
  build: {
    outDir: "../gateway/static/admin",
    emptyOutDir: true,
    sourcemap: false,
    rollupOptions: {
      output: {
        manualChunks: {
          vendor: ["react", "react-dom"],
          charts: ["chart.js"],
        },
      },
    },
  },
  server: {
    port: 5173,
    proxy: {
      "/admin": {
        target: "http://127.0.0.1:8000",
        changeOrigin: false,
      },
      "/ready": {
        target: "http://127.0.0.1:8000",
        changeOrigin: false,
      },
    },
  },
});
