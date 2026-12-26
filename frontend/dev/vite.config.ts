import { resolve } from "node:path";
import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";
import { defineConfig, type Plugin } from "vite";

/**
 * Serveur de développement sans gateway : `node_modules/.bin/vite --config dev/vite.config.ts`.
 * /dev/gallery.html montre chaque composant ; /index.html ouvre la console
 * complète, servie par les données inventées de `fixtures.ts` (secret : n'importe lequel).
 * `EVA_GATEWAY=http://127.0.0.1:8000` remplace ces données par une vraie gateway.
 * Rien de ce dossier n'entre dans le bundle livré.
 */
function mockGateway(): Plugin {
  return {
    name: "eva-mock-gateway",
    configureServer(server) {
      server.middlewares.use(async (req, res, next) => {
        const url = new URL(req.url ?? "/", "http://localhost");
        if (!/^\/(admin|ready)(\/|$)/.test(url.pathname)) return next();
        const { respond } = (await server.ssrLoadModule("/dev/fixtures.ts")) as typeof import("./fixtures");
        const body = respond(url.pathname, url.searchParams);
        res.statusCode = body === undefined ? 404 : 200;
        res.setHeader("content-type", "application/json");
        res.end(JSON.stringify(body ?? { detail: `Route non simulée : ${url.pathname}` }));
      });
    },
  };
}

const gateway = process.env.EVA_GATEWAY;

export default defineConfig({
  root: resolve(import.meta.dirname, ".."),
  base: "/",
  cacheDir: "node_modules/.vite-dev",
  plugins: [react(), tailwindcss(), ...(gateway ? [] : [mockGateway()])],
  server: {
    port: 5199,
    proxy: gateway ? { "/admin": gateway, "/ready": gateway } : undefined,
  },
});
