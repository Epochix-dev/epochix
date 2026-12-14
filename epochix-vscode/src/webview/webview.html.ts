/**
 * Returns the HTML shell for the Epochix WebView panel.
 *
 * In sidecar mode the webview navigates directly to the server's iframe URL.
 * In standalone mode it loads the vendored frontend bundle from webview-dist/.
 */
import * as vscode from "vscode";
import * as path from "path";
import * as fs from "fs";

export interface WebviewHtmlOptions {
  extensionUri: vscode.Uri;
  webview: vscode.Webview;
  /** If set, embed an iframe pointing at the sidecar server. */
  sidecarUrl?: string;
  theme: "light" | "dark";
  locale: string;
}

export function buildWebviewHtml(opts: WebviewHtmlOptions): string {
  const { extensionUri, webview, sidecarUrl, theme, locale } = opts;

  // Sidecar mode: simple iframe — no CSP issues, server handles everything.
  if (sidecarUrl) {
    return `<!DOCTYPE html>
<html lang="${locale}" data-theme="${theme}">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Epochix</title>
  <style>
    body, html { margin: 0; padding: 0; height: 100vh; overflow: hidden; background: #0f0f10; }
    iframe { width: 100%; height: 100vh; border: none; }
  </style>
</head>
<body>
  <iframe src="${sidecarUrl}" allowfullscreen></iframe>
  <script>
    // Bridge for the dashboard running inside the iframe.
    //
    // A VS Code webview blocks downloads outright, so the dashboard's
    // <a download> click does nothing here — the export menu opened and no
    // file ever appeared. The iframe is cross-origin from this host and has no
    // acquireVsCodeApi of its own, so its only route out is postMessage to its
    // parent. We forward that to the extension, which opens the URL in the
    // real browser where a download can actually land.
    const vscode = acquireVsCodeApi();
    window.addEventListener('message', (e) => {
      const msg = e.data;
      if (msg && msg.type === 'export' && typeof msg.format === 'string') {
        vscode.postMessage({ type: 'export', format: msg.format, runId: msg.runId, metric: msg.metric });
      } else if (msg && msg.type === 'openExternal' && typeof msg.url === 'string') {
        // Report-a-problem opens github.com; the iframe cannot navigate the
        // host, so the extension does it.
        vscode.postMessage({ type: 'openExternal', url: msg.url });
      }
    });
  </script>
</body>
</html>`;
  }

  // Standalone mode: read the vendored, built index.html (which carries the
  // FULL app markup the frontend mounts into) and adapt it for the webview —
  // rewrite asset URLs to `asWebviewUri`, inject the CSP + nonce, and expose
  // the VS Code API bridge before the bundle runs.
  const distUri = vscode.Uri.joinPath(extensionUri, "webview-dist");
  const nonce = getNonce();
  const indexPath = path.join(distUri.fsPath, "index.html");

  let html: string;
  try {
    html = fs.readFileSync(indexPath, "utf-8");
  } catch {
    return buildMissingBundleHtml(theme, locale);
  }

  // Point the document at the resolved theme/locale.
  html = html.replace(
    /<html[^>]*>/,
    `<html lang="${locale}" data-theme="${theme}">`,
  );

  // Rewrite the built asset refs to webview-resource URIs, dropping the
  // `crossorigin` attribute (not meaningful for vscode-resource URIs).
  //
  // What ships is the output of `build:webview` (frontend/vite.webview.config.js):
  // one nonce'd `./main.js` and one `./main.css`, because the webview CSP admits
  // exactly one script and a lazy chunk would be blocked. Match any relative
  // form — `./x`, `/x`, bare `x`, optionally under `assets/` — rather than a
  // fixed name.
  //
  // 0.7.5 replaced a working `(?:\.\/)?main\.js` rewrite with a pattern that
  // could not match a leading `./`, on the false premise that this build never
  // emits main.js; that premise came from testing the SERVER bundle, which
  // `vsce package` overwrites via `vscode:prepublish`. 0.7.5 through 0.7.10
  // shipped an unrewritten `src="./main.js"`, which resolves against the
  // webview origin and 404s: a blank panel for everyone without the Python
  // sidecar. The tests now run against the bundle that ships.
  html = html
    .replace(/\s*crossorigin/g, "")
    .replace(
      /(src|href)="(?:\.\/|\/)?((?:assets\/)?[A-Za-z0-9._-]+\.(?:js|css))"/g,
      (_m, attr: string, rel: string) =>
        `${attr}="${webview
          .asWebviewUri(vscode.Uri.joinPath(distUri, ...rel.split("/")))
          .toString()}"`,
    );

  // The dashboard's home links are root-relative. A webview has no server at
  // `/`, and VS Code blocks the top-level navigation they attempt, so they are
  // dead controls here rather than a route back to an overview.
  html = html.replace(/href="\/"/g, 'href="#"');

  // Add the nonce to the module entry script so the CSP admits it.
  html = html.replace(
    /<script type="module"/,
    `<script type="module" nonce="${nonce}"`,
  );

  // Strict CSP + the VS Code API bridge, injected into <head>. `connect-src
  // 'none'` because standalone mode is fed entirely via postMessage. Inline
  // styles (the @property block + Google Fonts) need 'unsafe-inline'.
  const csp = `<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src ${webview.cspSource} https: data:; style-src ${webview.cspSource} 'unsafe-inline'; font-src data:; script-src 'nonce-${nonce}'; connect-src 'none';">`;
  const bridge = `<script nonce="${nonce}">
    const vscode = acquireVsCodeApi();
    window.__EPOCHIX_VSCODE__ = vscode;
    window.__EPOCHIX_THEME__ = ${JSON.stringify(theme)};
    window.__EPOCHIX_LOCALE__ = ${JSON.stringify(locale)};
    window.__EPOCHIX_EXT_VERSION__ = ${JSON.stringify(extensionVersion(extensionUri))};
  </script>`;
  html = html.replace(/<\/head>/, `${csp}\n${bridge}\n</head>`);

  return html;
}

/**
 * The commands that build the webview bundle, from the repository's root.
 *
 * One per line and no `&&`: Windows PowerShell 5.1 rejects `&&`, and the page
 * said `cd frontend && npm run build:webview`, which also skipped installing
 * the frontend's packages a fresh checkout does not have.
 */
export const BUILD_WEBVIEW_COMMANDS = [
  "npm --prefix frontend ci",
  "npm --prefix frontend run build:webview",
] as const;

/** Fallback shown when the webview bundle hasn't been built/vendored yet. */
export function buildMissingBundleHtml(
  theme: "light" | "dark",
  locale: string,
): string {
  const commands = BUILD_WEBVIEW_COMMANDS.map((c) => `<p><code>${c}</code></p>`).join("\n  ");
  return `<!DOCTYPE html>
<html lang="${locale}" data-theme="${theme}">
<head><meta charset="UTF-8"><title>Epochix</title>
<style>body{font-family:system-ui,sans-serif;padding:2rem;color:#cbd5e1;background:#0f1424}
code{background:#1e293b;padding:2px 6px;border-radius:4px}</style></head>
<body>
  <h2>Dashboard bundle not found</h2>
  <p>The webview assets are missing. Build them from the repository's root:</p>
  ${commands}
</body>
</html>`;
}

/** This extension's version, read once from its own package.json.
 *
 * Standalone mode has no sidecar, so the dashboard's "report a problem" button
 * cannot answer `/api/version` and every report from a webview arrived saying
 * "epochix (unavailable)" — leaving no way to tell whether the bug was already
 * fixed. Issue #35 is exactly that: a report with no version on it.
 */
let _cachedVersion: string | undefined;

function extensionVersion(extensionUri: vscode.Uri): string {
  if (_cachedVersion !== undefined) return _cachedVersion;
  try {
    const raw = fs.readFileSync(
      path.join(extensionUri.fsPath, "package.json"),
      "utf-8",
    );
    const manifest = JSON.parse(raw) as { version?: unknown };
    _cachedVersion =
      typeof manifest.version === "string" ? manifest.version : "unknown";
  } catch {
    _cachedVersion = "unknown";
  }
  return _cachedVersion;
}

function getNonce(): string {
  let text = "";
  const possible =
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789";
  for (let i = 0; i < 32; i++) {
    text += possible.charAt(Math.floor(Math.random() * possible.length));
  }
  return text;
}
