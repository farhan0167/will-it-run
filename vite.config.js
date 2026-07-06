import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// GitHub Pages serves project sites from /<repo>/. The deploy workflow sets
// VITE_BASE to "/<repo>/"; locally it defaults to "/".
export default defineConfig({
  base: process.env.VITE_BASE || "/",
  plugins: [react()],
  server: {
    proxy: {
      // Browser calls same-origin /hf/*; Vite forwards to the Hub server-side,
      // sidestepping CORS and browser-level connection blocks.
      "/hf": {
        target: "https://huggingface.co",
        changeOrigin: true,
        secure: true,
        rewrite: (path) => path.replace(/^\/hf/, ""),
        configure: (proxy) => {
          // Rewrite same-host redirect Locations to stay under /hf.
          proxy.on("proxyRes", (proxyRes) => {
            const loc = proxyRes.headers.location;
            if (loc && loc.startsWith("/")) {
              proxyRes.headers.location = "/hf" + loc;
            }
          });
        },
      },
    },
  },
});
