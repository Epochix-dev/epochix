/**
 * Closing the dashboard takes its run's grade out of the status bar.
 *
 * The pill shows the open run's grade and story line while it streams, and
 * `StatusBar.clear()` was documented, from 0.3.0, as "called when dashboard
 * closes". Nothing called it: a closed dashboard's run stayed in the status
 * bar, a grade for a run no longer on screen. The extension's coverage found
 * `clear` never entered.
 */
import * as assert from "assert";

import * as vscode from "vscode";

import { StatusBar } from "../../statusBar";
import { DashboardPanel } from "../../webview/DashboardPanel";
import type { ExtToWeb, WebToExt } from "../../webview/messages";

const EXT_ID = "epochix.epochix";

const LOG =
  [0.58, 0.66, 0.74, 0.82, 0.9]
    .map((v, i) => `Epoch ${i + 1}/5 train_loss=${(1 / (i + 1)).toFixed(3)} val_accuracy=${v}`)
    .join("\n") + "\n";

interface Inner {
  _handleWebMessage(msg: WebToExt): void;
  _post(msg: ExtToWeb): void;
}

suite("The status bar after the dashboard closes", () => {
  // The panel under test is this suite's build of the extension (out/), and
  // so is the pill it updates: started here as the extension starts its own.
  const context = { subscriptions: [] as vscode.Disposable[] };

  suiteSetup(async () => {
    const ext = vscode.extensions.getExtension(EXT_ID);
    assert.ok(ext);
    await ext.activate();
    StatusBar.init(context as unknown as vscode.ExtensionContext);
  });

  suiteTeardown(() => {
    DashboardPanel.current?.dispose();
    for (const d of context.subscriptions.splice(0)) d.dispose();
    assert.strictEqual(StatusBar.shown, undefined, "the pill outlived its extension");
  });

  test("the pill goes back to its idle self", () => {
    const idle = StatusBar.shown;
    assert.deepStrictEqual(idle, { text: "$(zap) Epochix", tooltip: "Epochix — click to open the dashboard" });

    const ext = vscode.extensions.getExtension(EXT_ID);
    assert.ok(ext);
    DashboardPanel.current?.dispose();
    const panel = DashboardPanel.createOrShow(ext.extensionUri, null, "en");
    const inner = panel as unknown as Inner;
    inner._post = () => undefined;
    inner._handleWebMessage({ type: "ready" });
    panel.feedLines(LOG);
    panel.endOfStream();

    const running = StatusBar.shown;
    assert.ok(running);
    assert.match(running.text, /^\$\(zap\) \S+ A$/, "the run's grade is not on the pill");
    assert.ok(running.tooltip?.startsWith("Epochix · "), running.tooltip);

    panel.dispose();
    assert.deepStrictEqual(StatusBar.shown, idle, "the closed run's grade stayed in the status bar");
  });
});
