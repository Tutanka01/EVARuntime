# Third-party Admin Console assets

The EVARuntime Admin Console is built from `frontend/` into self-contained static
assets under `gateway/static/admin/` so production servers require **zero Node.js**
and **zero outbound Internet access** (`SEC-001`).

All frontend dependencies are pinned in `frontend/pnpm-lock.yaml`:

- **React 19** (MIT) — UI component framework (automatic XSS escaping, no `innerHTML`)
- **Chart.js 4** (MIT) — Canvas charting (zero inline styles required, strict `style-src 'self'`)
- **Lucide React** (ISC) — tree-shaken inline SVG icons
- **Tailwind CSS v4** (MIT) — static compiled CSS utility classes
- **Vite 6** (MIT) — build-time bundler only (not shipped to production)

To rebuild `gateway/static/admin/` after editing `frontend/`:

```bash
cd frontend
pnpm install --frozen-lockfile
pnpm typecheck
pnpm build
```
